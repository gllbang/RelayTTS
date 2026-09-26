from __future__ import annotations

from collections.abc import Iterable, Sequence

from .cost_model import conservative_tier, verifier_cost_us, wave_cliff_points
from .types import (
    GeneratorCapacityPoint,
    PlannerConfig,
    ResidencyPlan,
    RoundState,
)


class ResidencyPlanner:
    """Select plans only at measured generator wave cliffs."""

    PLAN_HYSTERESIS_RATIO = 0.01

    def __init__(self, config: PlannerConfig) -> None:
        self.config = config
        self._layer_prefix_bytes = [0]
        for layer in config.layer_profiles:
            self._layer_prefix_bytes.append(
                self._layer_prefix_bytes[-1] + layer.weight_bytes
            )

    @property
    def num_layers(self) -> int:
        return len(self.config.layer_profiles)

    def plan(
        self,
        state: RoundState,
        capacity_points: Iterable[GeneratorCapacityPoint],
        previous_resident_prefix_layers: int | None = None,
        *,
        allow_conservative_relay: bool = False,
        minimum_resident_prefix_layers: int = 0,
    ) -> ResidencyPlan:
        points = self._shape_points(state, capacity_points)
        if not points:
            raise LookupError("generator profile has no conservative point for shape")
        exact_step_tier = points[0].step_token_tier == state.max_new_tokens

        upper_resident = (
            self.num_layers
            if previous_resident_prefix_layers is None
            else previous_resident_prefix_layers
        )
        if not 0 <= upper_resident <= self.num_layers:
            raise ValueError("invalid previous resident prefix")
        if not 0 <= minimum_resident_prefix_layers <= upper_resident:
            raise ValueError("invalid minimum resident prefix")

        candidates: list[ResidencyPlan] = []
        for pack_limit, pack_tokens, activation_bytes in self._pack_shapes(state):
            reference_waves = self._resident_reference_waves(
                points, upper_resident, activation_bytes
            )
            reference_steps = self._resident_reference_execution_steps(
                points, upper_resident, activation_bytes
            )
            for point in wave_cliff_points(points):
                max_resident = min(
                    upper_resident,
                    self._max_resident_layers(
                        point.kv_limit_bytes, activation_bytes
                    ),
                    (
                        point.max_resident_prefix_layers
                        if point.max_resident_prefix_layers is not None
                        else self.num_layers
                    ),
                )
                if max_resident < 0:
                    continue
                if max_resident < minimum_resident_prefix_layers:
                    continue
                for resident_layers in {
                    minimum_resident_prefix_layers,
                    max_resident,
                }:
                    if resident_layers > upper_resident:
                        continue
                    if not self._fits(
                        point.kv_limit_bytes,
                        resident_layers,
                        activation_bytes,
                    ):
                        continue
                    verifier_us, exposed_us = verifier_cost_us(
                        self.config.layer_profiles,
                        resident_layers,
                        pack_tokens,
                        self.config.fixed_verifier_us_per_pack,
                    )
                    is_relay = resident_layers < self.num_layers
                    shrinks_residency = resident_layers < upper_resident
                    if is_relay:
                        # Residency can only shrink within a request. A larger
                        # step tier is safe for latency estimation, but its KV
                        # cliff is not evidence that this shorter round needs
                        # an irreversible residency transition.
                        if (
                            shrinks_residency
                            and not exact_step_tier
                            and not allow_conservative_relay
                        ):
                            continue
                        exposed_ratio = exposed_us / max(verifier_us, 1)
                        if (
                            shrinks_residency
                            and exposed_ratio
                            > self.config.max_exposed_h2d_ratio
                        ):
                            continue
                        wave_improvement = (
                            reference_waves is not None
                            and point.waves < reference_waves
                        )
                        step_improvement = (
                            reference_steps is not None
                            and point.execution_steps > 0
                            and point.execution_steps < reference_steps
                        )
                        has_resident_reference = (
                            reference_waves is not None
                            or reference_steps is not None
                        )
                        if (
                            shrinks_residency
                            and has_resident_reference
                            and not wave_improvement
                            and not step_improvement
                        ):
                            continue
                    switch_us = self._switch_cost_us(
                        previous_resident_prefix_layers, resident_layers
                    )
                    reason = (
                        "measured scheduler cliff "
                        f"waves={reference_waves}->{point.waves}, "
                        f"steps={reference_steps}->{point.execution_steps}"
                        if shrinks_residency
                        else (
                            "committed partial-residency endpoint"
                            if is_relay
                            else "full-resident feasible endpoint"
                        )
                    )
                    candidates.append(
                        ResidencyPlan(
                            resident_prefix_layers=resident_layers,
                            generator_kv_limit_bytes=point.kv_limit_bytes,
                            verifier_kv_limit_bytes=(
                                self.config.memory.verifier_kv_bytes
                            ),
                            verifier_pack_token_limit=pack_limit,
                            predicted_generator_waves=point.waves,
                            predicted_generator_us=point.latency_us,
                            predicted_verifier_us=verifier_us,
                            predicted_switch_us=switch_us,
                            predicted_exposed_h2d_us=exposed_us,
                            reason=reason,
                        )
                    )
        if not candidates:
            raise MemoryError("no safe measured residency plan is feasible")
        best_total_us = min(plan.predicted_total_us for plan in candidates)
        near_optimal = [
            plan
            for plan in candidates
            if plan.predicted_total_us
            <= best_total_us * (1.0 + self.PLAN_HYSTERESIS_RATIO)
        ]
        return min(
            near_optimal,
            key=lambda plan: (
                -plan.resident_prefix_layers,
                plan.predicted_total_us,
                plan.generator_kv_limit_bytes,
            ),
        )

    def plan_fixed_kv(
        self,
        state: RoundState,
        *,
        generator_kv_capacity_bytes: int,
        generator_footprint_bytes: int,
        previous_resident_prefix_layers: int | None = None,
        minimum_resident_prefix_layers: int = 0,
    ) -> ResidencyPlan:
        """Choose residency online when V0 owns a fixed KV allocation.

        V0 cannot remap its KV tensors after engine initialization. The
        controller therefore uses the measured generator CUDA footprint as a
        fixed term and adapts verifier residency and packing to each live round.
        """
        if generator_kv_capacity_bytes <= 0 or generator_footprint_bytes <= 0:
            raise ValueError("fixed V0 generator memory must be positive")
        upper_resident = (
            self.num_layers
            if previous_resident_prefix_layers is None
            else previous_resident_prefix_layers
        )
        if not (
            0
            <= minimum_resident_prefix_layers
            <= upper_resident
            <= self.num_layers
        ):
            raise ValueError("invalid fixed-KV residency bounds")

        memory = self.config.memory
        non_generator_fixed = (
            memory.verifier_fixed_bytes
            + memory.verifier_kv_bytes
            + memory.runtime_bytes
            + memory.staging_bytes
        )
        candidates: list[ResidencyPlan] = []
        for pack_limit, pack_tokens, activation_bytes in self._pack_shapes(state):
            available = (
                memory.usable_bytes
                - generator_footprint_bytes
                - non_generator_fixed
                - activation_bytes
            )
            max_resident = -1
            if available >= 0:
                for layer_count, prefix_bytes in enumerate(
                    self._layer_prefix_bytes
                ):
                    if prefix_bytes <= available:
                        max_resident = layer_count
                    else:
                        break
            max_resident = min(max_resident, upper_resident)
            if max_resident < minimum_resident_prefix_layers:
                continue
            for resident_layers in {
                minimum_resident_prefix_layers,
                max_resident,
            }:
                verifier_us, exposed_us = verifier_cost_us(
                    self.config.layer_profiles,
                    resident_layers,
                    pack_tokens,
                    self.config.fixed_verifier_us_per_pack,
                )
                candidates.append(
                    ResidencyPlan(
                        resident_prefix_layers=resident_layers,
                        generator_kv_limit_bytes=generator_kv_capacity_bytes,
                        verifier_kv_limit_bytes=memory.verifier_kv_bytes,
                        verifier_pack_token_limit=pack_limit,
                        predicted_generator_waves=1,
                        predicted_generator_us=0,
                        predicted_verifier_us=verifier_us,
                        predicted_switch_us=self._switch_cost_us(
                            previous_resident_prefix_layers, resident_layers
                        ),
                        predicted_exposed_h2d_us=exposed_us,
                        reason=(
                            "online V0 fixed-KV residency from live round shape; "
                            f"generator_footprint={generator_footprint_bytes}"
                        ),
                    )
                )
        if not candidates:
            raise MemoryError("no safe online V0 residency plan is feasible")
        best_total_us = min(plan.predicted_total_us for plan in candidates)
        near_optimal = [
            plan for plan in candidates
            if plan.predicted_total_us
            <= best_total_us * (1.0 + self.PLAN_HYSTERESIS_RATIO)
        ]
        return min(
            near_optimal,
            key=lambda plan: (
                -plan.resident_prefix_layers,
                plan.predicted_total_us,
                -plan.verifier_pack_token_limit,
            ),
        )

    def _shape_points(
        self,
        state: RoundState,
        points: Iterable[GeneratorCapacityPoint],
    ) -> tuple[GeneratorCapacityPoint, ...]:
        context_tokens = len(state.prompt_tokens)
        exact_cardinality = [
            point
            for point in points
            if point.num_sequences == state.num_candidates
            and point.num_parent_groups == state.num_parents
        ]
        matching = [
            point
            for point in (
                exact_cardinality
                if exact_cardinality or not self.config.allow_conservative_shape_fallback
                else points
            )
            if point.num_sequences >= state.num_candidates
            and point.num_parent_groups >= state.num_parents
            and point.context_token_tier >= context_tokens
            and point.step_token_tier >= state.max_new_tokens
            and point.kv_limit_bytes >= state.generator_live_kv_bytes
        ]
        if not matching:
            return ()
        best_sequences = min(point.num_sequences for point in matching)
        best_parents = min(
            point.num_parent_groups
            for point in matching
            if point.num_sequences == best_sequences
        )
        best_context = min(
            point.context_token_tier
            for point in matching
            if point.num_sequences == best_sequences
            and point.num_parent_groups == best_parents
        )
        best_step = min(
            point.step_token_tier
            for point in matching
            if point.num_sequences == best_sequences
            and point.num_parent_groups == best_parents
            and point.context_token_tier == best_context
        )
        return tuple(
            point
            for point in matching
            if point.num_sequences == best_sequences
            and point.num_parent_groups == best_parents
            and point.context_token_tier == best_context
            and point.step_token_tier == best_step
        )

    def _pack_shapes(
        self, state: RoundState
    ) -> tuple[tuple[int, tuple[int, ...], int], ...]:
        if state.verifier_new_tokens_by_parent is None:
            counts = tuple(
                max(value, 1) for value in state.verifier_parent_miss_tokens
            )
            if state.committed_suffix_tokens:
                counts = (
                    counts[0] + state.committed_suffix_tokens,
                    *counts[1:],
                )
        else:
            counts = tuple(max(value, 1) for value in state.verifier_new_tokens_by_parent)
        return tuple(
            (
                pack_limit,
                self._pack_counts(counts, pack_limit),
                max(
                    conservative_tier(
                        layer.activation_bytes_by_token_tier, pack_limit
                    )
                    for layer in self.config.layer_profiles
                ),
            )
            for pack_limit in self.config.pack_token_tiers
        )

    @staticmethod
    def _pack_counts(counts: Sequence[int], limit: int) -> tuple[int, ...]:
        packs: list[int] = []
        current = 0
        for count in counts:
            if current and current + count > limit:
                packs.append(current)
                current = 0
            if count > limit:
                if current:
                    packs.append(current)
                    current = 0
                full_packs, remainder = divmod(count, limit)
                packs.extend([limit] * full_packs)
                if remainder:
                    current = remainder
            else:
                current += count
        if current:
            packs.append(current)
        return tuple(packs)

    def _resident_reference_waves(
        self,
        points: Sequence[GeneratorCapacityPoint],
        upper_resident: int,
        activation_bytes: int,
    ) -> int | None:
        feasible = [
            point.waves
            for point in points
            if (
                point.max_resident_prefix_layers is None
                or point.max_resident_prefix_layers >= upper_resident
            )
            if self._fits(point.kv_limit_bytes, upper_resident, activation_bytes)
        ]
        return min(feasible) if feasible else None

    def _resident_reference_execution_steps(
        self,
        points: Sequence[GeneratorCapacityPoint],
        upper_resident: int,
        activation_bytes: int,
    ) -> int | None:
        feasible = [
            point.execution_steps
            for point in points
            if point.execution_steps > 0
            and (
                point.max_resident_prefix_layers is None
                or point.max_resident_prefix_layers >= upper_resident
            )
            and self._fits(
                point.kv_limit_bytes,
                upper_resident,
                activation_bytes,
            )
        ]
        return min(feasible) if feasible else None

    def _max_resident_layers(self, kv_bytes: int, activation_bytes: int) -> int:
        available = (
            self.config.memory.usable_bytes
            - self.config.memory.fixed_bytes
            - kv_bytes
            - activation_bytes
        )
        if available < 0:
            return -1
        resident = 0
        for index, prefix_bytes in enumerate(self._layer_prefix_bytes):
            if prefix_bytes <= available:
                resident = index
            else:
                break
        return resident

    def _fits(self, kv_bytes: int, resident: int, activation_bytes: int) -> bool:
        total = (
            self.config.memory.fixed_bytes
            + kv_bytes
            + self._layer_prefix_bytes[resident]
            + activation_bytes
        )
        return total <= self.config.memory.usable_bytes

    def _switch_cost_us(
        self, previous: int | None, resident: int
    ) -> int:
        if previous is None or resident <= previous:
            return 0
        loaded_bytes = (
            self._layer_prefix_bytes[resident]
            - self._layer_prefix_bytes[previous]
        )
        return round(loaded_bytes * self.config.switch_us_per_loaded_byte)
