from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RoundTrace:
    request_id: str
    round_id: int
    method: str
    generator_prompt_tokens: int
    generator_generated_tokens: int
    generator_speculative_tokens: int
    generator_waves: int
    generator_preemptions: int
    generator_recomputed_tokens: int
    generator_live_kv_bytes: int
    generator_cached_kv_bytes: int
    verifier_full_tokens: int
    verifier_prefix_hit_tokens: int
    verifier_new_tokens: int
    verifier_parent_groups: int
    verifier_pack_tokens: tuple[int, ...]
    verifier_resident_layers: int
    h2d_bytes: int
    h2d_total_us: int
    h2d_exposed_us: int
    generator_us: int
    verifier_us: int
    selection_us: int
    control_us: int
    nvml_used_bytes: int
    torch_allocated_bytes: int
    torch_reserved_bytes: int
    mapped_bytes: int
    predicted_generator_us: int
    predicted_verifier_us: int
    plan_revision: int
    candidate_ids: tuple[str, ...] = ()
    survivor_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RequestTrace:
    request_id: str
    method: str
    seed: int
    wall_us: int
    generator_tokens: int
    answer: str
    rounds: int
    metadata: dict[str, Any] = field(default_factory=dict)


class JsonlTraceWriter:
    """Buffer trace records so request wall-clock excludes disk persistence."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def append(self, record: RequestTrace | RoundTrace) -> None:
        with self._lock:
            self._records.append(asdict(record))

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            records, self._records = self._records, []
        with self.path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
