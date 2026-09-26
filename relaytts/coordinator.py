from __future__ import annotations

from collections.abc import Iterable

from .memory_coordinator import AppliedMemoryPlan, MemoryCoordinator
from .planner import ResidencyPlanner
from .types import GeneratorCapacityPoint, ResidencyPlan, RoundState


class RelayCoordinator:
    def __init__(
        self,
        planner: ResidencyPlanner,
        memory: MemoryCoordinator | None = None,
    ) -> None:
        self.planner = planner
        self.memory = memory
        self._request_id: str | None = None
        self._resident_layers: int | None = None

    def prepare_generation(
        self,
        state: RoundState,
        capacity_points: Iterable[GeneratorCapacityPoint],
    ) -> ResidencyPlan:
        new_request = state.request_id != self._request_id
        previous = None if new_request else self._resident_layers
        plan = self.planner.plan(state, capacity_points, previous)
        self._apply(plan, state, allow_growth=new_request)
        self._request_id = state.request_id
        self._resident_layers = plan.resident_prefix_layers
        return plan

    def memory_pressure(
        self,
        state: RoundState,
        capacity_points: Iterable[GeneratorCapacityPoint],
    ) -> ResidencyPlan:
        if state.request_id != self._request_id:
            raise ValueError("memory pressure update requires an active request")
        plan = self.planner.plan(state, capacity_points, self._resident_layers)
        self._apply(plan, state, allow_growth=False)
        self._resident_layers = plan.resident_prefix_layers
        return plan

    def prepare_verification(
        self,
        state: RoundState,
        capacity_points: Iterable[GeneratorCapacityPoint],
    ) -> ResidencyPlan:
        if state.verifier_new_tokens_by_parent is None:
            raise ValueError("verification planning requires actual prefix-miss tokens")
        if state.request_id != self._request_id:
            raise ValueError("verification requires a prepared request")
        plan = self.planner.plan(state, capacity_points, self._resident_layers)
        self._apply(plan, state, allow_growth=False)
        self._resident_layers = plan.resident_prefix_layers
        return plan

    def _apply(
        self, plan: ResidencyPlan, state: RoundState, *, allow_growth: bool
    ) -> AppliedMemoryPlan | None:
        if self.memory is None:
            return None
        return self.memory.apply(
            plan,
            generator_live_kv_bytes=state.generator_live_kv_bytes,
            allow_residency_growth=allow_growth,
        )
