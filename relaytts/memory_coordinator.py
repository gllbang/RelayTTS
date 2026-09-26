from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Protocol

from .types import ResidencyPlan


class VerifierResidencyBackend(Protocol):
    @property
    def resident_prefix_layers(self) -> int: ...

    def set_resident_prefix_layers(self, layers: int, *, revision: int) -> None: ...


class KVLimitBackend(Protocol):
    def set_limit(self, limit_bytes: int, *, revision: int) -> dict[str, Any]: ...


class KVCachedLimitBackend:
    """Process-local adapter for kvcached's live pool registry."""

    def set_limit(self, limit_bytes: int, *, revision: int) -> dict[str, Any]:
        try:
            from kvcached.control import set_instance_memory_limit
        except ImportError as error:
            raise RuntimeError("kvcached is not installed in the model worker") from error
        return set_instance_memory_limit(limit_bytes, revision=revision)


@dataclass(frozen=True)
class AppliedMemoryPlan:
    revision: int
    generator_state: dict[str, Any]
    resident_prefix_layers: int


class MemoryCoordinator:
    """Serialize verifier residency and generator KV limit revisions."""

    def __init__(
        self,
        kv_backend: KVLimitBackend,
        verifier_backend: VerifierResidencyBackend,
    ) -> None:
        self._kv_backend = kv_backend
        self._verifier_backend = verifier_backend
        self._revision = 0
        self._lock = threading.RLock()

    @property
    def revision(self) -> int:
        return self._revision

    def apply(
        self,
        plan: ResidencyPlan,
        *,
        generator_live_kv_bytes: int,
        allow_residency_growth: bool,
    ) -> AppliedMemoryPlan:
        if plan.generator_kv_limit_bytes < generator_live_kv_bytes:
            raise ValueError("generator limit cannot revoke live KV")
        with self._lock:
            current_layers = self._verifier_backend.resident_prefix_layers
            target_layers = plan.resident_prefix_layers
            if target_layers > current_layers and not allow_residency_growth:
                raise ValueError("verifier residency may only shrink within a request")
            revision = self._revision + 1

            if target_layers <= current_layers:
                self._verifier_backend.set_resident_prefix_layers(
                    target_layers, revision=revision
                )
                generator_state = self._kv_backend.set_limit(
                    plan.generator_kv_limit_bytes, revision=revision
                )
            else:
                generator_state = self._kv_backend.set_limit(
                    plan.generator_kv_limit_bytes, revision=revision
                )
                self._validate_kv_state(generator_state, revision)
                self._verifier_backend.set_resident_prefix_layers(
                    target_layers, revision=revision
                )

            self._validate_kv_state(generator_state, revision)
            self._revision = revision
            return AppliedMemoryPlan(
                revision=revision,
                generator_state=generator_state,
                resident_prefix_layers=target_layers,
            )

    @staticmethod
    def _validate_kv_state(state: dict[str, Any], revision: int) -> None:
        status = state.get("status")
        if status in {"conflict", "stale", "unavailable"}:
            raise RuntimeError(f"kvcached limit revision failed: {state}")
        if int(state.get("revision", revision)) != revision:
            raise RuntimeError(f"kvcached returned a different revision: {state}")
