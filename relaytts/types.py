from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


def _non_negative(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class RoundState:
    request_id: str
    round_id: int
    search_method: str
    num_parents: int
    num_candidates: int
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int
    generator_live_kv_bytes: int
    generator_cached_kv_bytes: int
    generator_free_pages: int
    verifier_parent_miss_tokens: tuple[int, ...]
    committed_suffix_tokens: int
    verifier_new_tokens_by_parent: tuple[int, ...] | None = None
    verifier_prefix_hit_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "round_id",
            "num_parents",
            "num_candidates",
            "max_new_tokens",
            "generator_live_kv_bytes",
            "generator_cached_kv_bytes",
            "generator_free_pages",
            "committed_suffix_tokens",
            "verifier_prefix_hit_tokens",
        ):
            _non_negative(name, getattr(self, name))
        if len(self.verifier_parent_miss_tokens) != self.num_parents:
            raise ValueError("parent miss counts must match num_parents")
        if self.verifier_new_tokens_by_parent is not None:
            if len(self.verifier_new_tokens_by_parent) != self.num_parents:
                raise ValueError("verifier token counts must match num_parents")
            if any(value < 0 for value in self.verifier_new_tokens_by_parent):
                raise ValueError("verifier token counts must be non-negative")

    @property
    def verifier_token_lower_bound(self) -> int:
        return sum(self.verifier_parent_miss_tokens) + self.committed_suffix_tokens

    @property
    def actual_verifier_tokens(self) -> int | None:
        if self.verifier_new_tokens_by_parent is None:
            return None
        return sum(self.verifier_new_tokens_by_parent)


@dataclass(frozen=True)
class LayerProfile:
    layer_id: int
    weight_bytes: int
    h2d_us: int
    compute_us_by_token_tier: Mapping[int, int]
    overlapped_us_by_token_tier: Mapping[int, int]
    activation_bytes_by_token_tier: Mapping[int, int]

    def __post_init__(self) -> None:
        if not self.compute_us_by_token_tier:
            raise ValueError("each layer requires at least one token tier")
        tiers = set(self.compute_us_by_token_tier)
        if tiers != set(self.overlapped_us_by_token_tier):
            raise ValueError("compute and overlap token tiers must match")
        if tiers != set(self.activation_bytes_by_token_tier):
            raise ValueError("compute and activation token tiers must match")
        if min(tiers) <= 0:
            raise ValueError("token tiers must be positive")


@dataclass(frozen=True)
class GeneratorCapacityPoint:
    kv_limit_bytes: int
    num_sequences: int
    context_token_tier: int
    step_token_tier: int
    waves: int
    latency_us: int
    num_parent_groups: int = 1
    preemptions: int = 0
    recomputed_tokens: int = 0
    execution_steps: int = 0
    max_resident_prefix_layers: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "kv_limit_bytes",
            "num_sequences",
            "context_token_tier",
            "step_token_tier",
            "waves",
            "latency_us",
            "num_parent_groups",
            "preemptions",
            "recomputed_tokens",
            "execution_steps",
        ):
            _non_negative(name, getattr(self, name))
        if self.waves == 0:
            raise ValueError("waves must be positive")
        if self.num_parent_groups == 0:
            raise ValueError("num_parent_groups must be positive")
        if (
            self.max_resident_prefix_layers is not None
            and self.max_resident_prefix_layers < 0
        ):
            raise ValueError("max resident prefix must be non-negative")


@dataclass(frozen=True)
class MemoryBudget:
    gpu_bytes: int
    generator_weight_bytes: int
    verifier_fixed_bytes: int
    verifier_kv_bytes: int
    runtime_bytes: int
    guard_bytes: int
    staging_bytes: int

    @property
    def usable_bytes(self) -> int:
        return self.gpu_bytes - self.guard_bytes

    @property
    def fixed_bytes(self) -> int:
        return (
            self.generator_weight_bytes
            + self.verifier_fixed_bytes
            + self.verifier_kv_bytes
            + self.runtime_bytes
            + self.staging_bytes
        )


@dataclass(frozen=True)
class ResidencyPlan:
    resident_prefix_layers: int
    generator_kv_limit_bytes: int
    verifier_kv_limit_bytes: int
    verifier_pack_token_limit: int
    predicted_generator_waves: int
    predicted_generator_us: int
    predicted_verifier_us: int
    predicted_switch_us: int
    predicted_exposed_h2d_us: int = 0
    reason: str = ""

    @property
    def predicted_total_us(self) -> int:
        return (
            self.predicted_generator_us
            + self.predicted_verifier_us
            + self.predicted_switch_us
        )


@dataclass(frozen=True)
class PlannerConfig:
    memory: MemoryBudget
    layer_profiles: tuple[LayerProfile, ...]
    pack_token_tiers: tuple[int, ...]
    max_exposed_h2d_ratio: float = 0.10
    switch_us_per_loaded_byte: float = 0.0
    fixed_verifier_us_per_pack: int = 0
    profile_error_limit: float = 0.20
    allow_conservative_shape_fallback: bool = False

    def __post_init__(self) -> None:
        if not self.layer_profiles:
            raise ValueError("layer profiles cannot be empty")
        ids = tuple(layer.layer_id for layer in self.layer_profiles)
        if ids != tuple(range(len(ids))):
            raise ValueError("layer profiles must be ordered and zero-based")
        if not self.pack_token_tiers or min(self.pack_token_tiers) <= 0:
            raise ValueError("pack token tiers must be positive")
        if tuple(sorted(set(self.pack_token_tiers))) != self.pack_token_tiers:
            raise ValueError("pack token tiers must be sorted and unique")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parent_id: str
    prompt_token_ids: tuple[int, ...]
    original_index: int
    new_token_count: int


@dataclass(frozen=True)
class VerificationPack:
    candidates: tuple[Candidate, ...]
    token_count: int

    @property
    def original_indices(self) -> tuple[int, ...]:
        return tuple(candidate.original_index for candidate in self.candidates)
