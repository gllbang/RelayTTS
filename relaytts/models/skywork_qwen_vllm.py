"""vLLM-native Skywork Qwen2 reward model with optional weight relay."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any, Optional, Union

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.pooler import Pooler, PoolingType, SimplePooler
from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsPP
from vllm.model_executor.models.qwen2 import Qwen2Model
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix
from vllm.model_executor.pooling_metadata import PoolingMetadata
from vllm.sequence import IntermediateTensors, PoolerOutput

from .math_shepherd_vllm import RelayLlamaModel


class RelayQwen2Model(Qwen2Model):
    """The baseline vLLM Qwen2 model with opt-in decoder weight relay."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._relay_enabled = False
        self._relay_revision = -1
        self._relay_resident_prefix = len(self.layers)
        self._relay_telemetry_enabled = os.getenv(
            "RELAYTTS_ENABLE_CUDA_TELEMETRY", "0"
        ).lower() in {"1", "true", "yes"}
        self._relay_copy_samples = []
        self._relay_wait_samples = []
        self._relay_h2d_bytes = 0

    enable_weight_relay = RelayLlamaModel.enable_weight_relay
    set_resident_prefix_layers = RelayLlamaModel.set_resident_prefix_layers
    _bind = RelayLlamaModel._bind
    _schedule_layer_copy = RelayLlamaModel._schedule_layer_copy
    _wait_for_layer_copy = RelayLlamaModel._wait_for_layer_copy
    reset_relay_telemetry = RelayLlamaModel.reset_relay_telemetry
    relay_telemetry_snapshot = RelayLlamaModel.relay_telemetry_snapshot

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        if not self._relay_enabled:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )

        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.get_input_embeddings(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        current_stream = torch.cuda.current_stream()
        first_streamed = max(self.start_layer, self._relay_resident_prefix)
        if first_streamed < self.end_layer:
            self._schedule_layer_copy(first_streamed, 0)

        for layer_index in range(self.start_layer, self.end_layer):
            layer = self.layers[layer_index]
            if layer_index >= self._relay_resident_prefix:
                slot_index = (layer_index - first_streamed) % 2
                self._wait_for_layer_copy(current_stream, slot_index)
                next_index = layer_index + 1
                if next_index < self.end_layer:
                    self._schedule_layer_copy(next_index, 1 - slot_index)
                hidden_states, residual = layer(
                    positions, hidden_states, residual
                )
                self._relay_slot_ready[slot_index].record(current_stream)
            else:
                hidden_states, residual = layer(
                    positions, hidden_states, residual
                )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({
                "hidden_states": hidden_states,
                "residual": residual,
            })
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class SkyworkQwen2ForRewardModel(nn.Module, SupportsLoRA, SupportsPP):
    """Skywork PRM's one-logit value head on vLLM's native Qwen2 model."""

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str = ""
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.lora_config = vllm_config.lora_config
        self.quant_config = vllm_config.quant_config
        self.model = RelayQwen2Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        # Keep the checkpoint name so AutoWeightsLoader maps
        # v_head.summary.{weight,bias} without a compatibility shim.
        self.v_head = nn.Module()
        self.v_head.summary = RowParallelLinear(
            config.hidden_size,
            1,
            bias=True,
            input_is_parallel=False,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "v_head.summary"),
            return_bias=False,
        )
        pooler_config = vllm_config.model_config.pooler_config
        self._pooler: SimplePooler = Pooler.from_config_with_defaults(
            pooler_config,
            pooling_type=PoolingType.ALL,
            normalize=False,
            softmax=False,
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        if isinstance(hidden_states, IntermediateTensors):
            return hidden_states
        return self.v_head.summary(hidden_states)

    def pooler(
        self,
        hidden_states: torch.Tensor,
        pooling_metadata: PoolingMetadata,
    ) -> Optional[PoolerOutput]:
        return self._pooler(hidden_states, pooling_metadata)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        return AutoWeightsLoader(
            self, ignore_unexpected_prefixes=["lm_head."]
        ).load_weights(weights)

    def enable_weight_relay(self, resident_prefix_layers: int):
        return self.model.enable_weight_relay(resident_prefix_layers)

    def set_resident_prefix_layers(self, layers: int, *, revision: int):
        return self.model.set_resident_prefix_layers(
            layers, revision=revision
        )

    def reset_relay_telemetry(self):
        self.model.reset_relay_telemetry()

    def relay_telemetry_snapshot(self):
        return self.model.relay_telemetry_snapshot()
