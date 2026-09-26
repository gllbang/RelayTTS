from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
)
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import rms_norm as vllm_rms_norm
from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

_SILU_AND_MUL = SiluAndMul()


@dataclass(frozen=True)
class RelayExecutionMetrics:
    h2d_bytes: int
    wall_us: int
    resident_layers: int
    streamed_layers: int
    executed_tokens: int
    full_tokens: int = 0
    shared_prefix_tokens: int = 0


@dataclass
class _ParentGroupContext:
    prefix_tensor: torch.Tensor
    suffix_tensor: torch.Tensor
    prefix_score_mask: torch.Tensor
    suffix_score_mask: torch.Tensor
    prefix_hidden: torch.Tensor
    suffix_hidden: torch.Tensor
    prefix_cos: torch.Tensor
    prefix_sin: torch.Tensor
    suffix_cos: torch.Tensor
    suffix_sin: torch.Tensor
    prefix_lengths: list[int]
    suffix_lengths: list[int]
    group_for_candidate: list[int]
    prefix_offsets: list[int]
    suffix_offsets: list[int]
    prefix_cu: torch.Tensor
    suffix_cu: torch.Tensor
    max_prefix: int
    max_suffix: int
    full_tokens: int
    effective_tokens: int


class RelayedLlamaVerifier:
    """BF16 Llama/Qwen2 verifier with parent-prefix execution."""

    MLP_CHUNK_TOKENS = 1024

    def __init__(
        self,
        model_path: str,
        *,
        resident_prefix_layers: int,
        device: str = "cuda",
        pin_host_layers: bool = True,
        mlp_chunk_tokens: int = MLP_CHUNK_TOKENS,
        copy_compute_overlap: bool = True,
    ) -> None:
        if mlp_chunk_tokens <= 0:
            raise ValueError("MLP chunk size must be positive")
        self.mlp_chunk_tokens = int(mlp_chunk_tokens)
        self.copy_compute_overlap = bool(copy_compute_overlap)
        self.device = torch.device(device)
        self.score_mode = (
            "value_head"
            if "Skywork-o1-Open-PRM-Qwen-2.5" in model_path
            else "two_token_lm_head"
        )
        if self.score_mode == "value_head":
            config = Qwen2Config.from_pretrained(
                model_path, local_files_only=True
            )
            self.model = Qwen2ForCausalLM.from_pretrained(
                model_path,
                config=config,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                local_files_only=True,
            ).eval()
            with safe_open(
                f"{model_path}/model.safetensors",
                framework="pt",
                device="cpu",
            ) as checkpoint:
                self.head_weight = checkpoint.get_tensor(
                    "v_head.summary.weight"
                ).to(self.device, dtype=torch.bfloat16)
                self.head_bias = checkpoint.get_tensor(
                    "v_head.summary.bias"
                ).to(self.device, dtype=torch.bfloat16)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                local_files_only=True,
            ).eval()
        self.config = self.model.config
        if self.config.hidden_act not in {"silu", "swish"}:
            raise ValueError(
                f"unsupported relayed MLP activation: {self.config.hidden_act}"
            )
        self.num_layers = len(self.model.model.layers)
        if not 0 <= resident_prefix_layers <= self.num_layers:
            raise ValueError("invalid resident prefix")
        self.resident_prefix_layers = resident_prefix_layers

        self.embedding = self.model.model.embed_tokens.to(self.device)
        self.final_norm = self.model.model.norm.to(self.device)
        self.rotary = self.model.model.rotary_emb.to(self.device)
        if self.score_mode == "two_token_lm_head":
            candidate_ids = torch.tensor([648, 387], dtype=torch.long)
            self.head_weight = (
                self.model.lm_head.weight.detach()[candidate_ids]
                .to(self.device)
                .contiguous()
            )
            self.head_bias = None
        self.model.lm_head = None
        self.decoder_layer_cls = (
            Qwen2DecoderLayer
            if self.config.model_type == "qwen2"
            else LlamaDecoderLayer
        )

        # The checkpoint layers remain the permanent CPU truth. Resident GPU
        # layers are independent copies, so shrinking residency only releases
        # device allocations and never requires a D2H weight transfer.
        self.layers: Sequence[nn.Module] = self.model.model.layers
        # Pin high layers first because they are the layers most likely to be
        # streamed. If the process memlock budget is exhausted, resident low
        # layers can safely fall back to pageable CPU truth.
        for layer in reversed(self.layers):
            self._flatten_layer(layer, pin_memory=pin_host_layers)

        self.resident_layers = nn.ModuleList()
        with torch.no_grad():
            for index in range(resident_prefix_layers):
                resident = self._new_decoder_layer(index)
                resident.to(device=self.device, dtype=torch.bfloat16).eval()
                self._flatten_layer(resident)
                self._copy_layer(self.layers[index], resident)
                self.resident_layers.append(resident)
        torch.cuda.synchronize(self.device)

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.buffers = nn.ModuleList()
        # Buffers are part of the offline layout even when all layers start
        # resident. This keeps the online shrink transition allocation-free.
        self._ensure_stream_buffers()

    def _ensure_stream_buffers(self) -> None:
        while len(self.buffers) < 2:
            slot = len(self.buffers)
            buffer = self._new_decoder_layer(slot)
            buffer.to(device=self.device, dtype=torch.bfloat16).eval()
            self._flatten_layer(buffer)
            self.buffers.append(buffer)

    def _new_decoder_layer(self, layer_index: int) -> nn.Module:
        return self.decoder_layer_cls(self.config, layer_idx=layer_index)

    def set_resident_prefix_layers(
        self,
        layers: int,
        *,
        revision: int,
    ) -> dict[str, int | str]:
        if not 0 <= layers <= self.num_layers:
            raise ValueError("invalid resident prefix")
        previous = self.resident_prefix_layers
        if layers == previous:
            return {
                "status": "applied",
                "revision": revision,
                "resident_prefix_layers": layers,
                "freed_bytes": 0,
            }

        freed_bytes = 0
        h2d_bytes = 0
        if layers < previous:
            freed_bytes = sum(
                self._layer_bytes(layer)
                for layer in self.resident_layers[layers:]
            )
            self.resident_layers = nn.ModuleList(
                self.resident_layers[:layers]
            )
        else:
            for index in range(previous, layers):
                resident = self._new_decoder_layer(index)
                resident.to(
                    device=self.device, dtype=torch.bfloat16
                ).eval()
                self._flatten_layer(resident)
                self._copy_layer(self.layers[index], resident)
                h2d_bytes += self._layer_bytes(resident)
                self.resident_layers.append(resident)
        self.resident_prefix_layers = layers
        if layers < previous:
            torch.cuda.empty_cache()
        self._ensure_stream_buffers()
        torch.cuda.synchronize(self.device)
        return {
            "status": "applied",
            "revision": revision,
                "resident_prefix_layers": layers,
                "freed_bytes": freed_bytes,
                "h2d_bytes": h2d_bytes,
            }

    @staticmethod
    def _flatten_layer(layer: nn.Module, *, pin_memory: bool = False) -> None:
        """Place a layer in one stable allocation and expose fused views."""
        named_parameters = list(layer.named_parameters())
        if not named_parameters:
            raise RuntimeError("decoder layer has no parameters")
        first = named_parameters[0][1]
        if pin_memory and first.device.type != "cpu":
            raise ValueError("only CPU layer storage can be pinned")
        flat_size = sum(
            parameter.numel() for _, parameter in named_parameters
        )
        try:
            flat = torch.empty(
                flat_size,
                dtype=first.dtype,
                device=first.device,
                pin_memory=pin_memory,
            )
            pin_fallback = False
        except RuntimeError:
            if not pin_memory:
                raise
            flat = torch.empty(
                flat_size,
                dtype=first.dtype,
                device=first.device,
            )
            pin_fallback = True
        offsets: dict[str, tuple[int, int]] = {}
        offset = 0
        with torch.no_grad():
            for name, parameter in named_parameters:
                end = offset + parameter.numel()
                view = flat[offset:end].view_as(parameter)
                view.copy_(parameter)
                parameter.data = view
                offsets[name] = (offset, end)
                offset = end

        def fused_view(names: Sequence[str]) -> torch.Tensor | None:
            spans = [offsets[name] for name in names]
            if any(left[1] != right[0] for left, right in zip(spans, spans[1:])):
                return None
            parameters = dict(layer.named_parameters())
            input_features = parameters[names[0]].shape[1]
            output_features = sum(parameters[name].shape[0] for name in names)
            return flat[spans[0][0]:spans[-1][1]].view(
                output_features, input_features
            )

        layer._relay_flat_parameters = flat
        layer._relay_pin_fallback = pin_fallback
        layer._relay_qkv_weight = fused_view((
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ))
        layer._relay_gate_up_weight = fused_view((
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        ))

    @staticmethod
    def _layer_bytes(layer: nn.Module) -> int:
        flat = getattr(layer, "_relay_flat_parameters", None)
        if flat is not None:
            return flat.numel() * flat.element_size()
        return sum(
            parameter.numel() * parameter.element_size()
            for parameter in layer.parameters()
        )

    @staticmethod
    def _copy_layer(source: nn.Module, destination: nn.Module) -> None:
        source_flat = getattr(source, "_relay_flat_parameters", None)
        destination_flat = getattr(destination, "_relay_flat_parameters", None)
        if source_flat is not None and destination_flat is not None:
            if source_flat.shape != destination_flat.shape:
                raise RuntimeError("decoder layer flat storage mismatch")
            destination_flat.copy_(source_flat, non_blocking=True)
            return
        source_parameters = dict(source.named_parameters())
        destination_parameters = dict(destination.named_parameters())
        if source_parameters.keys() != destination_parameters.keys():
            raise RuntimeError("decoder layer parameter layout mismatch")
        for name, destination_parameter in destination_parameters.items():
            source_parameter = source_parameters[name]
            if source_parameter.shape != destination_parameter.shape:
                raise RuntimeError(f"decoder layer shape mismatch: {name}")
            destination_parameter.copy_(source_parameter, non_blocking=True)

    @staticmethod
    def _normalize(norm: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.device.type == "cuda"
            and hasattr(norm, "variance_epsilon")
            and getattr(norm, "weight", None) is not None
        ):
            return vllm_rms_norm(
                hidden_states,
                norm.weight,
                norm.variance_epsilon,
            )
        return norm(hidden_states)

    @staticmethod
    def _packed_layer(
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_sequence_length: int,
    ) -> torch.Tensor:
        residual = hidden_states
        normalized = RelayedLlamaVerifier._normalize(
            layer.input_layernorm, hidden_states
        )
        attention = layer.self_attn
        total_tokens = normalized.shape[0]
        head_dim = attention.head_dim
        query, key, value = RelayedLlamaVerifier._linear_qkv(
            layer, normalized
        )
        query = query.view(
            total_tokens, attention.config.num_attention_heads, head_dim
        )
        key = key.view(
            total_tokens, attention.config.num_key_value_heads, head_dim
        )
        value = value.view(
            total_tokens, attention.config.num_key_value_heads, head_dim
        )
        rotary_cos = cos.unsqueeze(1)
        rotary_sin = sin.unsqueeze(1)
        RelayedLlamaVerifier._apply_rotary_in_place(
            query, rotary_cos, rotary_sin
        )
        RelayedLlamaVerifier._apply_rotary_in_place(
            key, rotary_cos, rotary_sin
        )
        attention_output = flash_attn_varlen_func(
            query,
            key,
            value,
            max_sequence_length,
            cu_seqlens,
            max_sequence_length,
            cu_seqlens_k=cu_seqlens,
            dropout_p=0.0,
            softmax_scale=attention.scaling,
            causal=True,
            fa_version=2,
        )
        attention_output = attention_output.reshape(total_tokens, -1)
        hidden_states = residual + attention.o_proj(attention_output)
        residual = hidden_states
        hidden_states = RelayedLlamaVerifier._normalize(
            layer.post_attention_layernorm, hidden_states
        )
        hidden_states = layer.mlp(hidden_states)
        return residual + hidden_states

    @staticmethod
    def _common_prefix_length(sequences: Sequence[Sequence[int]]) -> int:
        if not sequences:
            return 0
        limit = min(map(len, sequences))
        for offset in range(limit):
            value = sequences[0][offset]
            if any(sequence[offset] != value for sequence in sequences[1:]):
                return offset
        return limit

    @staticmethod
    def _cu_seqlens(lengths: Sequence[int], device: torch.device) -> torch.Tensor:
        cumulative = [0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        return torch.tensor(cumulative, device=device, dtype=torch.int32)

    @staticmethod
    def _project_qkv(
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        normalized = RelayedLlamaVerifier._normalize(
            layer.input_layernorm, hidden_states
        )
        attention = layer.self_attn
        total_tokens = normalized.shape[0]
        head_dim = attention.head_dim
        query, key, value = RelayedLlamaVerifier._linear_qkv(
            layer, normalized
        )
        query = query.view(
            total_tokens, attention.config.num_attention_heads, head_dim
        )
        key = key.view(
            total_tokens, attention.config.num_key_value_heads, head_dim
        )
        value = value.view(
            total_tokens, attention.config.num_key_value_heads, head_dim
        )
        rotary_cos = cos.unsqueeze(1)
        rotary_sin = sin.unsqueeze(1)
        RelayedLlamaVerifier._apply_rotary_in_place(
            query, rotary_cos, rotary_sin
        )
        RelayedLlamaVerifier._apply_rotary_in_place(
            key, rotary_cos, rotary_sin
        )
        return residual, query, key, value

    @staticmethod
    def _linear_qkv(
        layer: nn.Module,
        normalized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention = layer.self_attn
        fused_weight = getattr(layer, "_relay_qkv_weight", None)
        if fused_weight is None:
            return (
                attention.q_proj(normalized),
                attention.k_proj(normalized),
                attention.v_proj(normalized),
            )
        qkv = F.linear(normalized, fused_weight)
        head_dim = attention.head_dim
        return qkv.split((
            attention.config.num_attention_heads * head_dim,
            attention.config.num_key_value_heads * head_dim,
            attention.config.num_key_value_heads * head_dim,
        ), dim=-1)

    @staticmethod
    def _apply_rotary_in_place(
        states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        """Apply rotate-half RoPE with half-width scratch storage."""
        half = states.shape[-1] // 2
        first = states[..., :half]
        second = states[..., half:]
        original_first = first.clone()
        rotated_first = original_first.mul(cos[..., :half])
        rotated_first.addcmul_(second, sin[..., :half], value=-1.0)
        first.copy_(rotated_first)
        second.mul_(cos[..., half:])
        second.addcmul_(original_first, sin[..., half:])

    def _finish_layer(
        self,
        layer: nn.Module,
        residual: torch.Tensor,
        attention_output: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = residual
        flat_attention = attention_output.reshape(attention_output.shape[0], -1)
        # Output projection, norm, and MLP are token-independent. Chunk all of
        # them and update the residual in place so a large parent pack never
        # materializes another full-sequence hidden-state tensor.
        chunk_tokens = self.mlp_chunk_tokens
        for start in range(0, hidden_states.shape[0], chunk_tokens):
            end = start + chunk_tokens
            chunk = hidden_states[start:end]
            chunk.add_(layer.self_attn.o_proj(flat_attention[start:end]))
            normalized = self._normalize(
                layer.post_attention_layernorm, chunk
            )
            gate_up_weight = getattr(layer, "_relay_gate_up_weight", None)
            if gate_up_weight is None:
                chunk.add_(layer.mlp(normalized))
            else:
                gate_up = F.linear(normalized, gate_up_weight)
                activated = _SILU_AND_MUL(gate_up)
                chunk.add_(F.linear(activated, layer.mlp.down_proj.weight))
        return hidden_states

    def _prepare_parent_group_context(
        self,
        token_ids: Sequence[Sequence[int]],
        parent_ids: Sequence[Any],
        score_masks: Sequence[Sequence[bool]] | None = None,
    ) -> _ParentGroupContext:
        if len(token_ids) != len(parent_ids):
            raise ValueError("parent ID count does not match candidate count")
        if not token_ids or any(not values for values in token_ids):
            raise ValueError("each verifier sequence must contain tokens")
        if score_masks is None:
            score_masks = [
                [token == 12902 for token in values]
                for values in token_ids
            ]
        if len(score_masks) != len(token_ids) or any(
            len(mask) != len(values)
            for mask, values in zip(score_masks, token_ids, strict=True)
        ):
            raise ValueError("score mask shape does not match verifier tokens")

        groups: OrderedDict[Any, list[int]] = OrderedDict()
        for index, parent_id in enumerate(parent_ids):
            groups.setdefault(parent_id, []).append(index)

        prefix_ids = []
        prefix_score_flags = []
        prefix_lengths = []
        group_for_candidate = [0] * len(token_ids)
        prefix_length_by_group = []
        for group_index, indices in enumerate(groups.values()):
            sequences = [token_ids[index] for index in indices]
            prefix_length = self._common_prefix_length(sequences)
            # A fully identical group needs no suffix execution. Keep one token
            # in each suffix so score reconstruction follows one uniform path.
            prefix_length = min(prefix_length, min(map(len, sequences)) - 1)
            prefix_lengths.append(prefix_length)
            prefix_length_by_group.append(prefix_length)
            prefix_ids.extend(sequences[0][:prefix_length])
            prefix_score_flags.extend(
                score_masks[indices[0]][:prefix_length]
            )
            for index in indices:
                group_for_candidate[index] = group_index
        suffix_sequences = [
            sequence[prefix_length_by_group[group_for_candidate[index]]:]
            for index, sequence in enumerate(token_ids)
        ]
        suffix_score_masks = [
            mask[prefix_length_by_group[group_for_candidate[index]]:]
            for index, mask in enumerate(score_masks)
        ]
        suffix_ids = [token for sequence in suffix_sequences for token in sequence]
        suffix_score_flags = [
            flag for mask in suffix_score_masks for flag in mask
        ]
        suffix_lengths = list(map(len, suffix_sequences))
        prefix_offsets = [0]
        for length in prefix_lengths:
            prefix_offsets.append(prefix_offsets[-1] + length)
        suffix_offsets = [0]
        for length in suffix_lengths:
            suffix_offsets.append(suffix_offsets[-1] + length)

        full_tokens = sum(map(len, token_ids))
        effective_tokens = len(prefix_ids) + len(suffix_ids)
        prefix_tensor = torch.tensor(
            prefix_ids, dtype=torch.long, device=self.device
        )
        suffix_tensor = torch.tensor(
            suffix_ids, dtype=torch.long, device=self.device
        )
        prefix_score_mask = torch.tensor(
            prefix_score_flags, dtype=torch.bool, device=self.device
        )
        suffix_score_mask = torch.tensor(
            suffix_score_flags, dtype=torch.bool, device=self.device
        )
        prefix_hidden = self.embedding(prefix_tensor)
        suffix_hidden = self.embedding(suffix_tensor)

        prefix_positions = torch.cat([
            torch.arange(length, device=self.device)
            for length in prefix_lengths
            if length
        ]) if prefix_ids else torch.empty(0, dtype=torch.long, device=self.device)
        suffix_positions = torch.cat([
            torch.arange(
                prefix_lengths[group_for_candidate[index]],
                prefix_lengths[group_for_candidate[index]] + length,
                device=self.device,
            )
            for index, length in enumerate(suffix_lengths)
        ])
        if prefix_ids:
            prefix_cos, prefix_sin = self.rotary(
                prefix_hidden, prefix_positions.unsqueeze(0)
            )
            prefix_cos = prefix_cos.squeeze(0)
            prefix_sin = prefix_sin.squeeze(0)
        else:
            prefix_cos = prefix_hidden
            prefix_sin = prefix_hidden
        suffix_cos, suffix_sin = self.rotary(
            suffix_hidden, suffix_positions.unsqueeze(0)
        )
        suffix_cos = suffix_cos.squeeze(0)
        suffix_sin = suffix_sin.squeeze(0)

        prefix_cu = self._cu_seqlens(prefix_lengths, self.device)
        suffix_cu = self._cu_seqlens(suffix_lengths, self.device)
        return _ParentGroupContext(
            prefix_tensor=prefix_tensor,
            suffix_tensor=suffix_tensor,
            prefix_score_mask=prefix_score_mask,
            suffix_score_mask=suffix_score_mask,
            prefix_hidden=prefix_hidden,
            suffix_hidden=suffix_hidden,
            prefix_cos=prefix_cos,
            prefix_sin=prefix_sin,
            suffix_cos=suffix_cos,
            suffix_sin=suffix_sin,
            prefix_lengths=prefix_lengths,
            suffix_lengths=suffix_lengths,
            group_for_candidate=group_for_candidate,
            prefix_offsets=prefix_offsets,
            suffix_offsets=suffix_offsets,
            prefix_cu=prefix_cu,
            suffix_cu=suffix_cu,
            max_prefix=max(prefix_lengths, default=0),
            max_suffix=max(suffix_lengths),
            full_tokens=full_tokens,
            effective_tokens=effective_tokens,
        )

    def _execute_parent_group_layer(
        self,
        layer: nn.Module,
        context: _ParentGroupContext,
    ) -> None:
        prefix_keys = prefix_values = None
        if context.prefix_tensor.numel():
            prefix_residual, prefix_queries, prefix_keys, prefix_values = (
                self._project_qkv(
                    layer,
                    context.prefix_hidden,
                    context.prefix_cos,
                    context.prefix_sin,
                )
            )
            prefix_attention = flash_attn_varlen_func(
                prefix_queries,
                prefix_keys,
                prefix_values,
                context.max_prefix,
                context.prefix_cu,
                context.max_prefix,
                cu_seqlens_k=context.prefix_cu,
                dropout_p=0.0,
                softmax_scale=layer.self_attn.scaling,
                causal=True,
                fa_version=2,
            )
            context.prefix_hidden = self._finish_layer(
                layer, prefix_residual, prefix_attention
            )

        suffix_residual, suffix_queries, suffix_keys, suffix_values = (
            self._project_qkv(
                layer,
                context.suffix_hidden,
                context.suffix_cos,
                context.suffix_sin,
            )
        )
        packed_keys = []
        packed_values = []
        full_lengths = []
        for candidate_index, suffix_length in enumerate(context.suffix_lengths):
            group_index = context.group_for_candidate[candidate_index]
            prefix_start = context.prefix_offsets[group_index]
            prefix_end = context.prefix_offsets[group_index + 1]
            suffix_start = context.suffix_offsets[candidate_index]
            suffix_end = context.suffix_offsets[candidate_index + 1]
            if prefix_end > prefix_start:
                packed_keys.append(prefix_keys[prefix_start:prefix_end])
                packed_values.append(prefix_values[prefix_start:prefix_end])
            packed_keys.append(suffix_keys[suffix_start:suffix_end])
            packed_values.append(suffix_values[suffix_start:suffix_end])
            full_lengths.append(prefix_end - prefix_start + suffix_length)
        full_keys = torch.cat(packed_keys)
        full_values = torch.cat(packed_values)
        full_cu = self._cu_seqlens(full_lengths, self.device)
        suffix_attention = flash_attn_varlen_func(
            suffix_queries,
            full_keys,
            full_values,
            context.max_suffix,
            context.suffix_cu,
            max(full_lengths),
            cu_seqlens_k=full_cu,
            dropout_p=0.0,
            softmax_scale=layer.self_attn.scaling,
            causal=True,
            fa_version=2,
        )
        context.suffix_hidden = self._finish_layer(
            layer, suffix_residual, suffix_attention
        )

    def _finish_parent_group_context(
        self,
        context: _ParentGroupContext,
    ) -> list[torch.Tensor]:
        empty = torch.empty(0, device=self.device, dtype=torch.float32)
        prefix_hidden = context.prefix_hidden[context.prefix_score_mask]
        if prefix_hidden.numel():
            prefix_probabilities = self._score_hidden(
                self._normalize(self.final_norm, prefix_hidden)
            )
        else:
            prefix_probabilities = empty
        suffix_hidden = context.suffix_hidden[context.suffix_score_mask]
        if suffix_hidden.numel():
            suffix_probabilities = self._score_hidden(
                self._normalize(self.final_norm, suffix_hidden)
            )
        else:
            suffix_probabilities = empty

        prefix_score_counts = torch.stack([
            context.prefix_score_mask[
                context.prefix_offsets[index]:context.prefix_offsets[index + 1]
            ].sum()
            for index in range(len(context.prefix_lengths))
        ]).cpu().tolist()
        group_prefix_scores = list(prefix_probabilities.split(
            prefix_score_counts
        ))

        suffix_score_counts = torch.stack([
            context.suffix_score_mask[
                context.suffix_offsets[index]:context.suffix_offsets[index + 1]
            ].sum()
            for index in range(len(context.suffix_lengths))
        ]).cpu().tolist()
        candidate_suffix_scores = list(suffix_probabilities.split(
            suffix_score_counts
        ))
        device_scores = [
            torch.cat((
                group_prefix_scores[context.group_for_candidate[index]],
                candidate_suffix_scores[index],
            ))
            for index in range(len(context.suffix_lengths))
        ]
        score_counts = [value.numel() for value in device_scores]
        if not device_scores or not sum(score_counts):
            return [torch.empty(0, dtype=torch.float32) for _ in device_scores]
        # A single device-to-host transfer avoids one synchronization per
        # candidate while retaining the list-of-tensors scoring contract.
        host_scores = torch.cat(device_scores).cpu()
        return list(host_scores.split(score_counts))

    def _score_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states, self.head_weight, self.head_bias).float()
        if self.score_mode == "value_head":
            return logits.squeeze(-1).sigmoid()
        return logits.softmax(dim=-1)[..., 0]

    @torch.inference_mode()
    def score_parent_group_batches(
        self,
        batches: Sequence[
            tuple[
                Sequence[Sequence[int]],
                Sequence[Any],
                Sequence[Sequence[bool]],
            ]
            | tuple[Sequence[Sequence[int]], Sequence[Any]]
        ],
    ) -> list[tuple[list[torch.Tensor], RelayExecutionMetrics]]:
        """Score packs layer-major so each streamed layer is copied once."""
        if not batches:
            return []
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        contexts = []
        for batch in batches:
            token_ids, parent_ids = batch[:2]
            score_masks = batch[2] if len(batch) == 3 else None
            contexts.append(self._prepare_parent_group_context(
                token_ids, parent_ids, score_masks
            ))

        for layer in self.resident_layers:
            for context in contexts:
                self._execute_parent_group_layer(layer, context)

        h2d_bytes = 0
        streamed = self.layers[self.resident_prefix_layers:]
        if streamed and not self.copy_compute_overlap:
            for source_layer in streamed:
                self._copy_layer(source_layer, self.buffers[0])
                h2d_bytes += self._layer_bytes(source_layer)
                for context in contexts:
                    self._execute_parent_group_layer(
                        self.buffers[0], context
                    )
        elif streamed:
            ready = [torch.cuda.Event(), torch.cuda.Event()]
            reusable = [None, None]
            with torch.cuda.stream(self.copy_stream):
                self._copy_layer(streamed[0], self.buffers[0])
                ready[0].record(self.copy_stream)
            h2d_bytes += self._layer_bytes(streamed[0])
            compute_stream = torch.cuda.current_stream(self.device)
            for offset, source_layer in enumerate(streamed):
                slot = offset % 2
                compute_stream.wait_event(ready[slot])
                next_offset = offset + 1
                if next_offset < len(streamed):
                    next_slot = next_offset % 2
                    with torch.cuda.stream(self.copy_stream):
                        if reusable[next_slot] is not None:
                            self.copy_stream.wait_event(reusable[next_slot])
                        self._copy_layer(
                            streamed[next_offset], self.buffers[next_slot]
                        )
                        ready[next_slot].record(self.copy_stream)
                    h2d_bytes += self._layer_bytes(streamed[next_offset])
                for context in contexts:
                    self._execute_parent_group_layer(
                        self.buffers[slot], context
                    )
                reusable[slot] = torch.cuda.Event()
                reusable[slot].record(compute_stream)

        scores_by_context = [
            self._finish_parent_group_context(context)
            for context in contexts
        ]

        finished.record()
        finished.synchronize()
        group_wall_us = round(started.elapsed_time(finished) * 1_000)
        results = []
        for index, (scores, context) in enumerate(zip(
            scores_by_context, contexts, strict=True
        )):
            results.append((scores, RelayExecutionMetrics(
                h2d_bytes=h2d_bytes if index == 0 else 0,
                wall_us=group_wall_us if index == 0 else 0,
                resident_layers=self.resident_prefix_layers,
                streamed_layers=len(streamed),
                executed_tokens=context.effective_tokens,
                full_tokens=context.full_tokens,
                shared_prefix_tokens=(
                    context.full_tokens - context.effective_tokens
                ),
            )))
        return results

    @torch.inference_mode()
    def score_parent_groups(
        self,
        token_ids: Sequence[Sequence[int]],
        parent_ids: Sequence[Any],
        score_masks: Sequence[Sequence[bool]] | None = None,
    ) -> tuple[list[torch.Tensor], RelayExecutionMetrics]:
        """Score siblings while computing each common parent prefix once."""
        batch = (
            (token_ids, parent_ids)
            if score_masks is None
            else (token_ids, parent_ids, score_masks)
        )
        return self.score_parent_group_batches([batch])[0]

    @torch.inference_mode()
    def score(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], RelayExecutionMetrics]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention mask shape mismatch")
            lengths = attention_mask.sum(dim=1, dtype=torch.int32).tolist()
        else:
            lengths = [input_ids.shape[1]] * input_ids.shape[0]
        if any(length <= 0 for length in lengths):
            raise ValueError("each verifier sequence must contain tokens")
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()

        flat_input_ids = torch.cat([
            input_ids[index, :length]
            for index, length in enumerate(lengths)
        ])
        hidden_states = self.embedding(flat_input_ids)
        position_ids = torch.cat([
            torch.arange(length, device=self.device)
            for length in lengths
        ]).unsqueeze(0)
        cos, sin = self.rotary(hidden_states, position_ids)
        cos = cos.squeeze(0)
        sin = sin.squeeze(0)
        cumulative = [0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        cu_seqlens = torch.tensor(
            cumulative,
            device=self.device,
            dtype=torch.int32,
        )
        max_sequence_length = max(lengths)

        for layer in self.resident_layers:
            hidden_states = self._packed_layer(
                layer,
                hidden_states,
                cos,
                sin,
                cu_seqlens,
                max_sequence_length,
            )

        h2d_bytes = 0
        streamed = self.layers[self.resident_prefix_layers :]
        if streamed and not self.copy_compute_overlap:
            for source_layer in streamed:
                self._copy_layer(source_layer, self.buffers[0])
                h2d_bytes += self._layer_bytes(source_layer)
                hidden_states = self._packed_layer(
                    self.buffers[0],
                    hidden_states,
                    cos,
                    sin,
                    cu_seqlens,
                    max_sequence_length,
                )
        elif streamed:
            ready = [torch.cuda.Event(), torch.cuda.Event()]
            reusable = [None, None]
            with torch.cuda.stream(self.copy_stream):
                self._copy_layer(streamed[0], self.buffers[0])
                ready[0].record(self.copy_stream)
            h2d_bytes += self._layer_bytes(streamed[0])

            compute_stream = torch.cuda.current_stream(self.device)
            for offset, source_layer in enumerate(streamed):
                slot = offset % 2
                compute_stream.wait_event(ready[slot])
                next_offset = offset + 1
                if next_offset < len(streamed):
                    next_slot = next_offset % 2
                    with torch.cuda.stream(self.copy_stream):
                        if reusable[next_slot] is not None:
                            self.copy_stream.wait_event(reusable[next_slot])
                        self._copy_layer(
                            streamed[next_offset], self.buffers[next_slot]
                        )
                        ready[next_slot].record(self.copy_stream)
                    h2d_bytes += self._layer_bytes(streamed[next_offset])

                hidden_states = self._packed_layer(
                    self.buffers[slot],
                    hidden_states,
                    cos,
                    sin,
                    cu_seqlens,
                    max_sequence_length,
                )
                reusable[slot] = torch.cuda.Event()
                reusable[slot].record(compute_stream)

        hidden_states = self._normalize(self.final_norm, hidden_states)
        logits = hidden_states @ self.head_rows.T
        probabilities = logits.float().softmax(dim=-1)[..., 0]
        scores = []
        for index in range(len(lengths)):
            start, end = cumulative[index], cumulative[index + 1]
            scores.append(
                probabilities[start:end][
                    flat_input_ids[start:end] == 12902
                ].cpu()
            )
        finished.record()
        finished.synchronize()
        return scores, RelayExecutionMetrics(
            h2d_bytes=h2d_bytes,
            wall_us=round(started.elapsed_time(finished) * 1_000),
            resident_layers=self.resident_prefix_layers,
            streamed_layers=len(streamed),
            executed_tokens=len(flat_input_ids),
        )
