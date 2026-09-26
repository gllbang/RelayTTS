from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import os
import time
from typing import Any
from uuid import uuid4

import torch
from transformers import AutoTokenizer

from .relay_executor import RelayedLlamaVerifier


class RelayedVerifierAdapter:
    """FastTTS-compatible adapter for the relayed Math-Shepherd verifier."""

    def __init__(
        self,
        *,
        model: str,
        resident_prefix_layers: int = 0,
        max_num_batched_tokens: int = 8192,
        relay_pack_group_size: int = 1,
        relay_mlp_chunk_tokens: int = RelayedLlamaVerifier.MLP_CHUNK_TOKENS,
        relaytts_monotonic_residency: bool = False,
        relaytts_parent_group_packing: bool = True,
        relaytts_copy_compute_overlap: bool = True,
        relaytts_pin_host_layers: bool | None = None,
        **_: Any,
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, local_files_only=True
        )
        if relaytts_pin_host_layers is None:
            relaytts_pin_host_layers = os.getenv(
                "RELAYTTS_PIN_HOST_LAYERS", "0"
            ).lower() in {"1", "true", "yes"}
        self.pin_host_layers_requested = bool(relaytts_pin_host_layers)
        self.executor = RelayedLlamaVerifier(
            model,
            resident_prefix_layers=resident_prefix_layers,
            pin_host_layers=bool(relaytts_pin_host_layers),
            mlp_chunk_tokens=relay_mlp_chunk_tokens,
            copy_compute_overlap=relaytts_copy_compute_overlap,
        )
        self.pack_token_limit = int(max_num_batched_tokens)
        if relay_pack_group_size <= 0:
            raise ValueError("relay pack group size must be positive")
        self.pack_group_size = int(relay_pack_group_size)
        self.monotonic_residency = bool(relaytts_monotonic_residency)
        self.parent_group_packing = bool(relaytts_parent_group_packing)
        self.last_score_metrics: dict[str, Any] = {}
        self._prepared_score_batches: dict[str, tuple] = {}
        self._skywork_prompt_cache: dict[str, list[int]] = {}
        self._skywork_step_cache: dict[str, list[int]] = {}

    def get_tokenizer(self):
        return self.tokenizer

    def runtime_info(self) -> dict[str, Any]:
        """Expose the verifier implementation used by a benchmark result.

        The parent-KV executor does not construct a vLLM ``LLM`` object, so
        the generic wrapper cannot infer its backend from an engine class.
        Keep the contract explicit and include the live memory/residency
        state needed to audit a formal run.
        """
        return {
            "backend": "relaytts_parent_kv",
            "engine_class": type(self).__name__,
            "relaytts_executor": "parent_kv",
            "score_mode": self.executor.score_mode,
            "num_layers": int(self.executor.num_layers),
            "resident_prefix_layers": int(self.executor.resident_prefix_layers),
            "pack_token_limit": int(self.pack_token_limit),
            "pack_group_size": int(self.pack_group_size),
            "parent_group_packing": bool(self.parent_group_packing),
            "copy_compute_overlap": bool(self.executor.copy_compute_overlap),
            "pin_host_layers": bool(
                self.pin_host_layers_requested
                and all(
                    not getattr(layer, "_relay_pin_fallback", False)
                    for layer in self.executor.layers
                )
            ),
            "pin_host_layers_requested": self.pin_host_layers_requested,
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated()),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved()),
        }

    @property
    def resident_prefix_layers(self) -> int:
        return self.executor.resident_prefix_layers

    def set_resident_prefix_layers(
        self,
        layers: int,
        *,
        revision: int,
    ) -> dict[str, Any]:
        current = self.executor.resident_prefix_layers
        if self.monotonic_residency and layers > current:
            return {
                "status": "growth_suppressed",
                "revision": revision,
                "requested_resident_prefix_layers": layers,
                "resident_prefix_layers": current,
                "freed_bytes": 0,
                "h2d_bytes": 0,
            }
        return self.executor.set_resident_prefix_layers(
            layers,
            revision=revision,
        )

    def set_pack_token_limit(
        self,
        token_limit: int,
        *,
        revision: int,
    ) -> dict[str, int | str]:
        if token_limit <= 0:
            raise ValueError("pack token limit must be positive")
        self.pack_token_limit = int(token_limit)
        return {
            "status": "applied",
            "revision": revision,
            "pack_token_limit": self.pack_token_limit,
        }

    def reset_benchmark_state(
        self,
        *,
        resident_prefix_layers: int,
        pack_token_limit: int,
        revision: int,
    ) -> dict[str, Any]:
        """Restore the pre-warmup execution state without rebuilding weights."""
        monotonic = self.monotonic_residency
        self.monotonic_residency = False
        try:
            residency = self.executor.set_resident_prefix_layers(
                int(resident_prefix_layers), revision=int(revision)
            )
        finally:
            self.monotonic_residency = monotonic
        self.pack_token_limit = int(pack_token_limit)
        self.last_score_metrics = {}
        self._prepared_score_batches.clear()
        self._skywork_prompt_cache.clear()
        self._skywork_step_cache.clear()
        return {
            "status": "reset",
            "residency": residency,
            "pack_token_limit": self.pack_token_limit,
        }

    def _encode_with_score_mask(
        self, question: str, output: str, system_prompt: str
    ) -> tuple[list[int], list[bool]]:
        if self.executor.score_mode == "value_head":
            return self._encode_skywork(question, output)

        prompt = system_prompt + "\n" + question + "\n"
        special_output = output.replace("\n\n", " ки\n\n")
        if not special_output.endswith("\n\n"):
            special_output += " ки"
        token_ids = self.tokenizer.encode(
            f"{prompt} {special_output}",
            truncation=True,
            max_length=4096,
        )
        return token_ids, [token == 12902 for token in token_ids]

    def _encode_skywork(
        self, question: str, output: str
    ) -> tuple[list[int], list[bool]]:
        prompt_ids = self._skywork_prompt_ids(question)
        self.tokenizer.truncation_side = "left"
        response_ids = self.tokenizer.encode(
            output,
            truncation=True,
            max_length=3072 - len(prompt_ids) - 1,
        )
        return self._assemble_skywork(
            prompt_ids, self.tokenizer.decode(response_ids)
        )

    def _skywork_prompt_ids(self, question: str) -> list[int]:
        prompt_cache = getattr(self, "_skywork_prompt_cache", None)
        if prompt_cache is None:
            prompt_cache = self._skywork_prompt_cache = {}
        prompt_ids = prompt_cache.get(question)
        if prompt_ids is None:
            prompt_ids = self.tokenizer.encode(
                self.tokenizer.bos_token + question + "\n"
            )
            prompt_cache[question] = prompt_ids
        return prompt_ids

    def _encode_skywork_batch(
        self, question: str, outputs: list[str]
    ) -> list[tuple[list[int], list[bool]]]:
        if not outputs:
            return []
        prompt_ids = self._skywork_prompt_ids(question)
        self.tokenizer.truncation_side = "left"
        response_batch = self.tokenizer(
            outputs,
            truncation=True,
            max_length=3072 - len(prompt_ids) - 1,
        )["input_ids"]
        return [
            self._assemble_skywork(prompt_ids, decoded_output)
            for decoded_output in self.tokenizer.batch_decode(response_batch)
        ]

    def _assemble_skywork(
        self, prompt_ids: list[int], decoded_output: str
    ) -> tuple[list[int], list[bool]]:
        step_cache = getattr(self, "_skywork_step_cache", None)
        if step_cache is None:
            step_cache = self._skywork_step_cache = {}
        flat_response_ids: list[int] = []
        reward_flags: list[bool] = [False] * len(prompt_ids)
        step_token = "\n\n"
        char_index = 0
        have_step = False
        for step in decoded_output.split(step_token):
            if not step and not have_step:
                continue
            step_text = step
            if char_index + len(step) < len(decoded_output):
                step_text += step_token
            step_ids = step_cache.get(step_text)
            if step_ids is None:
                step_ids = self.tokenizer.encode(step_text)
                step_cache[step_text] = step_ids
            flat_response_ids.extend(step_ids)
            step_flags = [False] * len(step_ids)
            if step_flags:
                step_flags[-1] = True
            reward_flags.extend(step_flags)
            have_step = True
            char_index += len(step) + len(step_token)
        return [*prompt_ids, *flat_response_ids], reward_flags

    def _encode(self, question: str, output: str, system_prompt: str) -> list[int]:
        token_ids, _ = self._encode_with_score_mask(
            question, output, system_prompt
        )
        return token_ids

    def _packs(
        self,
        token_ids: list[list[int]],
        parent_ids: list[Any] | None = None,
    ) -> list[list[int]]:
        if not getattr(self, "parent_group_packing", True):
            return self._flat_token_packs(token_ids)
        if parent_ids is None:
            parent_ids = list(range(len(token_ids)))
        if len(parent_ids) != len(token_ids):
            raise ValueError("parent ID count does not match candidate count")

        groups: OrderedDict[Any, list[int]] = OrderedDict()
        for index, parent_id in enumerate(parent_ids):
            groups.setdefault(parent_id, []).append(index)

        units: list[list[int]] = []
        for group in groups.values():
            if self._parent_group_cost(token_ids, group) <= self.pack_token_limit:
                units.append(group)
            else:
                current = []
                for index in group:
                    proposed = [*current, index]
                    if current and self._parent_group_cost(
                        token_ids, proposed
                    ) > self.pack_token_limit:
                        units.append(current)
                        current = []
                    current.append(index)
                if current:
                    units.append(current)

        packs = []
        current = []
        current_cost = 0
        for unit in units:
            unit_cost = self._parent_group_cost(token_ids, unit)
            if current and current_cost + unit_cost > self.pack_token_limit:
                packs.append(current)
                current = []
                current_cost = 0
            current.extend(unit)
            current_cost += unit_cost
        if current:
            packs.append(current)
        return packs

    def _flat_token_packs(self, token_ids: list[list[int]]) -> list[list[int]]:
        """Greedily pack candidates by full token count, ignoring parents."""
        packs: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for index, values in enumerate(token_ids):
            tokens = len(values)
            if current and current_tokens + tokens > self.pack_token_limit:
                packs.append(current)
                current = []
                current_tokens = 0
            current.append(index)
            current_tokens += tokens
        if current:
            packs.append(current)
        return packs

    @staticmethod
    def _parent_group_cost(
        token_ids: list[list[int]], group: list[int]
    ) -> int:
        if not group:
            return 0
        sequences = [token_ids[index] for index in group]
        prefix = RelayedLlamaVerifier._common_prefix_length(sequences)
        prefix = min(prefix, min(map(len, sequences)) - 1)
        return prefix + sum(len(values) - prefix for values in sequences)

    @classmethod
    def _pack_cost(
        cls, token_ids: list[list[int]], pack: list[int]
    ) -> int:
        # Retained for diagnostics where every candidate is an independent group.
        return sum(len(token_ids[index]) for index in pack)

    def _sequential_packs(self, token_ids, indices) -> list[list[int]]:
        packs: list[list[int]] = []
        current: list[int] = []
        current_max = 0
        for index in indices:
            values = token_ids[index]
            next_max = max(current_max, len(values))
            if current and next_max * (len(current) + 1) > self.pack_token_limit:
                packs.append(current)
                current = []
                current_max = 0
            current.append(index)
            current_max = max(current_max, len(values))
        if current:
            packs.append(current)
        return packs

    def score_outputs(self, questions, outputs, system_prompt, **kwargs):
        prepared = self.prepare_score_outputs(
            questions, outputs, system_prompt, **kwargs
        )
        return self.score_prepared_outputs(prepared["handle"])

    def prepare_score_outputs(
        self, questions, outputs, system_prompt, **kwargs
    ) -> dict[str, Any]:
        started = time.perf_counter()
        parent_ids = kwargs.pop("parent_ids", None)
        del kwargs
        if self.executor.score_mode == "value_head":
            encoded = [
                item
                for question, candidates in zip(questions, outputs)
                for item in self._encode_skywork_batch(question, candidates)
            ]
        else:
            encoded = [
                self._encode_with_score_mask(question, output, system_prompt)
                for question, candidates in zip(questions, outputs)
                for output in candidates
            ]
        flat_ids = [token_ids for token_ids, _ in encoded]
        flat_score_masks = [score_mask for _, score_mask in encoded]
        if parent_ids is None:
            flat_parent_ids = list(range(len(flat_ids)))
        else:
            flat_parent_ids = [
                parent_id
                for parent_id, candidates in zip(
                    parent_ids, outputs, strict=True
                )
                for _ in candidates
            ]
        new_tokens_by_parent = self._new_tokens_by_parent(
            flat_ids, flat_parent_ids
        )
        full_tokens = sum(map(len, flat_ids))
        metrics = {
            "num_candidates": len(flat_ids),
            "full_tokens": full_tokens,
            "input_token_counts": list(map(len, flat_ids)),
            "prefix_hit_tokens": full_tokens - sum(new_tokens_by_parent),
            "new_tokens_by_parent": new_tokens_by_parent,
            "num_parent_groups": len(set(flat_parent_ids)),
            "preparation_s": time.perf_counter() - started,
        }
        handle = uuid4().hex
        self._prepared_score_batches[handle] = (
            flat_ids,
            flat_parent_ids,
            flat_score_masks,
            metrics,
        )
        return {"handle": handle, "metrics": dict(metrics)}

    @classmethod
    def _new_tokens_by_parent(cls, token_ids, parent_ids) -> list[int]:
        groups: OrderedDict[Any, list[list[int]]] = OrderedDict()
        for values, parent_id in zip(token_ids, parent_ids, strict=True):
            groups.setdefault(parent_id, []).append(values)
        costs = []
        for sequences in groups.values():
            prefix = RelayedLlamaVerifier._common_prefix_length(sequences)
            costs.append(prefix + sum(len(values) - prefix for values in sequences))
        return costs

    def score_prepared_outputs(self, handle: str):
        try:
            flat_ids, parent_ids, score_masks, preparation_metrics = (
                self._prepared_score_batches.pop(handle)
            )
        except KeyError as exc:
            raise KeyError(f"unknown or consumed score handle: {handle}") from exc
        scores: list[list[float] | None] = [None] * len(flat_ids)
        pack_metrics = []
        packs = self._packs(flat_ids, parent_ids=parent_ids)
        oom_fallback_splits = 0

        def score_with_fallback(batch_group):
            nonlocal oom_fallback_splits
            try:
                return self.executor.score_parent_group_batches(batch_group)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch_group) > 1:
                    midpoint = len(batch_group) // 2
                    oom_fallback_splits += 1
                    return (
                        score_with_fallback(batch_group[:midpoint])
                        + score_with_fallback(batch_group[midpoint:])
                    )
                token_ids, batch_parent_ids, score_masks = batch_group[0]
                if len(token_ids) <= 1:
                    raise
                midpoint = len(token_ids) // 2
                oom_fallback_splits += 1
                left = (
                    token_ids[:midpoint],
                    batch_parent_ids[:midpoint],
                    score_masks[:midpoint],
                )
                right = (
                    token_ids[midpoint:],
                    batch_parent_ids[midpoint:],
                    score_masks[midpoint:],
                )
                left_result = score_with_fallback([left])[0]
                right_result = score_with_fallback([right])[0]
                left_scores, left_metrics = left_result
                right_scores, right_metrics = right_result
                # Keep one result entry for the original pack so the caller's
                # index mapping remains unchanged after an internal split.
                merged_metrics = asdict(left_metrics)
                for key, value in asdict(right_metrics).items():
                    if key in {"resident_layers", "streamed_layers"}:
                        continue
                    if isinstance(value, (int, float)):
                        merged_metrics[key] = merged_metrics.get(key, 0) + value
                merged_metrics = type(left_metrics)(**merged_metrics)
                return [(
                    left_scores + right_scores,
                    merged_metrics,
                )]

        for start in range(0, len(packs), self.pack_group_size):
            pack_group = packs[start:start + self.pack_group_size]
            batches = [(
                [flat_ids[index] for index in pack],
                [parent_ids[index] for index in pack],
                [score_masks[index] for index in pack],
            ) for pack in pack_group]
            group_results = score_with_fallback(batches)
            for pack, (pack_scores, metrics) in zip(
                pack_group, group_results, strict=True
            ):
                for index, value in zip(pack, pack_scores, strict=True):
                    scores[index] = value.tolist()
                pack_metrics.append({
                    **asdict(metrics),
                    "candidates": len(pack),
                    "full_tokens": sum(
                        len(flat_ids[index]) for index in pack
                    ),
                })

        if any(value is None for value in scores):
            raise RuntimeError("missing relayed verifier score")
        self.last_score_metrics = {
            **preparation_metrics,
            "parent_group_packing": getattr(
                self, "parent_group_packing", True
            ),
            "copy_compute_overlap": getattr(
                self.executor, "copy_compute_overlap", True
            ),
            "pack_token_limit": self.pack_token_limit,
            "pack_group_size": self.pack_group_size,
            "oom_fallback_splits": oom_fallback_splits,
            "pack_groups": (
                len(packs) + self.pack_group_size - 1
            ) // self.pack_group_size,
            "executed_tokens": sum(
                metrics["executed_tokens"] for metrics in pack_metrics
            ),
            "shared_prefix_tokens": sum(
                metrics["shared_prefix_tokens"] for metrics in pack_metrics
            ),
            "packs": pack_metrics,
        }
        return [[value] for value in scores]
