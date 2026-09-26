"""vLLM-native pooling and weight relay for Math-Shepherd."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import torch

from vllm.distributed import get_pp_group
from vllm.model_executor.models.adapters import as_seq_cls_model
from vllm.model_executor.models.llama import LlamaForCausalLM, LlamaModel
from vllm.sequence import IntermediateTensors


class RelayLlamaModel(LlamaModel):
    """The baseline vLLM Llama model with an opt-in weight relay."""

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

    def enable_weight_relay(self, resident_prefix_layers: int) -> dict[str, Any]:
        if self._relay_enabled:
            return self.set_resident_prefix_layers(
                resident_prefix_layers, revision=self._relay_revision + 1
            )
        if self.start_layer != 0 or self.end_layer != len(self.layers):
            raise RuntimeError("weight relay requires pipeline_parallel_size=1")
        if self.quant_config is not None:
            raise RuntimeError("weight relay currently requires unquantized weights")

        num_layers = len(self.layers)
        if not 0 <= resident_prefix_layers <= num_layers:
            raise ValueError(
                f"resident prefix must be in [0, {num_layers}], got "
                f"{resident_prefix_layers}"
            )
        torch.cuda.synchronize()
        started = time.perf_counter()
        self._relay_param_names = [
            tuple(name for name, _ in layer.named_parameters())
            for layer in self.layers
        ]
        if any(names != self._relay_param_names[0]
               for names in self._relay_param_names[1:]):
            raise RuntimeError("vLLM decoder layers have different parameters")

        self._relay_cpu_truth: list[dict[str, torch.Tensor]] = []
        self._relay_resident_data: list[dict[str, torch.Tensor]] = []
        pin_host_layers = os.getenv("RELAYTTS_PIN_HOST_LAYERS", "0").lower() in {
            "1", "true", "yes"
        }
        cpu_bytes = 0
        for layer in self.layers:
            truth: dict[str, torch.Tensor] = {}
            resident: dict[str, torch.Tensor] = {}
            for name, parameter in layer.named_parameters():
                cpu_tensor = torch.empty_like(
                    parameter, device="cpu", pin_memory=pin_host_layers
                )
                cpu_tensor.copy_(parameter.detach(), non_blocking=False)
                truth[name] = cpu_tensor
                resident[name] = parameter.data
                cpu_bytes += cpu_tensor.numel() * cpu_tensor.element_size()
            self._relay_cpu_truth.append(truth)
            self._relay_resident_data.append(resident)

        device = next(self.layers[0].parameters()).device
        first_truth = self._relay_cpu_truth[0]
        self._relay_slots = [
            {
                name: torch.empty_like(tensor, device=device)
                for name, tensor in first_truth.items()
            }
            for _ in range(2)
        ]
        self._relay_placeholders = {
            name: torch.empty(0, dtype=tensor.dtype, device=device)
            for name, tensor in first_truth.items()
        }
        self._relay_copy_stream = torch.cuda.Stream(device=device)
        self._relay_copy_done = [torch.cuda.Event() for _ in range(2)]
        self._relay_slot_ready = [torch.cuda.Event() for _ in range(2)]
        current_stream = torch.cuda.current_stream(device)
        for event in self._relay_slot_ready:
            event.record(current_stream)

        self._relay_enabled = True
        self._relay_resident_prefix = num_layers
        transition = self.set_resident_prefix_layers(
            resident_prefix_layers, revision=0
        )
        transition.update({
            "backend": "vllm",
            "cpu_truth_bytes": cpu_bytes,
            "slot_bytes": 2 * sum(
                tensor.numel() * tensor.element_size()
                for tensor in first_truth.values()
            ),
            "initialization_seconds": time.perf_counter() - started,
        })
        return transition

    def _bind(self, layer_index: int, tensors: dict[str, torch.Tensor]) -> None:
        parameters = dict(self.layers[layer_index].named_parameters())
        for name in self._relay_param_names[layer_index]:
            parameters[name].data = tensors[name]

    def set_resident_prefix_layers(
        self, layers: int, *, revision: int
    ) -> dict[str, Any]:
        if not self._relay_enabled:
            raise RuntimeError("vLLM weight relay is not enabled")
        if revision <= self._relay_revision:
            return {
                "applied": False,
                "revision": self._relay_revision,
                "resident_prefix_layers": self._relay_resident_prefix,
            }
        if not 0 <= layers <= len(self.layers):
            raise ValueError(f"invalid resident prefix: {layers}")

        torch.cuda.synchronize()
        started = time.perf_counter()
        previous = self._relay_resident_prefix
        h2d_bytes = 0
        if layers < previous:
            for index in range(layers, previous):
                self._bind(index, self._relay_placeholders)
                self._relay_resident_data[index].clear()
        elif layers > previous:
            for index in range(previous, layers):
                resident = {
                    name: tensor.to(device="cuda", non_blocking=True)
                    for name, tensor in self._relay_cpu_truth[index].items()
                }
                h2d_bytes += sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in resident.values()
                )
                self._relay_resident_data[index] = resident
                self._bind(index, resident)
            torch.cuda.synchronize()

        self._relay_resident_prefix = layers
        self._relay_revision = revision
        if layers < previous:
            torch.cuda.empty_cache()
        return {
            "applied": True,
            "backend": "vllm",
            "revision": revision,
            "previous_resident_prefix_layers": previous,
            "resident_prefix_layers": layers,
            "h2d_bytes": h2d_bytes,
            "transition_seconds": time.perf_counter() - started,
        }

    def _schedule_layer_copy(self, layer_index: int, slot_index: int) -> None:
        self._bind(layer_index, self._relay_slots[slot_index])
        if self._relay_telemetry_enabled:
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self._relay_copy_stream):
            self._relay_copy_stream.wait_event(
                self._relay_slot_ready[slot_index]
            )
            if self._relay_telemetry_enabled:
                started.record(self._relay_copy_stream)
            for name in self._relay_param_names[layer_index]:
                self._relay_slots[slot_index][name].copy_(
                    self._relay_cpu_truth[layer_index][name],
                    non_blocking=True,
                )
            if self._relay_telemetry_enabled:
                finished.record(self._relay_copy_stream)
            self._relay_copy_done[slot_index].record(self._relay_copy_stream)
        if self._relay_telemetry_enabled:
            self._relay_copy_samples.append((started, finished))
            self._relay_h2d_bytes += sum(
                tensor.numel() * tensor.element_size()
                for tensor in self._relay_cpu_truth[layer_index].values()
            )

    def _wait_for_layer_copy(
        self, current_stream: torch.cuda.Stream, slot_index: int
    ) -> None:
        if self._relay_telemetry_enabled:
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record(current_stream)
        current_stream.wait_event(self._relay_copy_done[slot_index])
        if self._relay_telemetry_enabled:
            finished.record(current_stream)
            self._relay_wait_samples.append((started, finished))

    def reset_relay_telemetry(self) -> None:
        self._relay_copy_samples = []
        self._relay_wait_samples = []
        self._relay_h2d_bytes = 0

    def relay_telemetry_snapshot(self) -> dict[str, Any]:
        if not self._relay_enabled:
            return {
                "enabled": False,
                "h2d_bytes": 0,
                "h2d_total_us": 0,
                "h2d_exposed_us": 0,
                "copy_compute_overlap_ratio": 0.0,
                "streamed_layer_copies": 0,
            }
        if not self._relay_telemetry_enabled:
            return {
                "enabled": True,
                "measurement_enabled": False,
                "resident_prefix_layers": self._relay_resident_prefix,
            }
        for _, finished in self._relay_copy_samples:
            finished.synchronize()
        for _, finished in self._relay_wait_samples:
            finished.synchronize()
        total_us = round(sum(
            started.elapsed_time(finished) * 1000.0
            for started, finished in self._relay_copy_samples
        ))
        exposed_us = round(sum(
            started.elapsed_time(finished) * 1000.0
            for started, finished in self._relay_wait_samples
        ))
        return {
            "enabled": True,
            "measurement_enabled": True,
            "resident_prefix_layers": self._relay_resident_prefix,
            "h2d_bytes": self._relay_h2d_bytes,
            "h2d_total_us": total_us,
            "h2d_exposed_us": exposed_us,
            "copy_compute_overlap_ratio": (
                max(0.0, 1.0 - exposed_us / total_us)
                if total_us
                else 1.0
            ),
            "streamed_layer_copies": len(self._relay_copy_samples),
        }

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors],
        inputs_embeds: Optional[torch.Tensor] = None,
    ):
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

        aux_hidden_states = []
        current_stream = torch.cuda.current_stream()
        first_streamed = max(self.start_layer, self._relay_resident_prefix)
        if first_streamed < self.end_layer:
            self._schedule_layer_copy(first_streamed, 0)

        for local_index, layer_index in enumerate(
            range(self.start_layer, self.end_layer)
        ):
            if local_index in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states + residual)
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
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


_LlamaForSequenceClassification = as_seq_cls_model(LlamaForCausalLM)


class MathShepherdForSequenceClassification(_LlamaForSequenceClassification):
    def __init__(
        self,
        *,
        vllm_config,
        prefix: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, **kwargs)
        self.quant_config = vllm_config.quant_config

    def _init_model(self, vllm_config, prefix="", layer_type=None):
        model_kwargs = {"vllm_config": vllm_config, "prefix": prefix}
        if layer_type is not None:
            model_kwargs["layer_type"] = layer_type
        return RelayLlamaModel(**model_kwargs)

    def enable_weight_relay(self, resident_prefix_layers: int):
        return self.model.enable_weight_relay(resident_prefix_layers)

    def set_resident_prefix_layers(self, layers: int, *, revision: int):
        return self.model.set_resident_prefix_layers(layers, revision=revision)

    def reset_relay_telemetry(self):
        self.model.reset_relay_telemetry()

    def relay_telemetry_snapshot(self):
        return self.model.relay_telemetry_snapshot()
