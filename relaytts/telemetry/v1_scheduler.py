from __future__ import annotations

import math
from typing import Any


class V1SchedulerTelemetry:
    """Request-scoped telemetry derived from vLLM V1 SchedulerOutput."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.steps: list[dict[str, int]] = []
        self.request_passes: dict[str, int] = {}
        self.recomputed_tokens = 0

    def observe(self, output: Any, *, running: int, waiting: int) -> None:
        new_ids = [request.req_id for request in output.scheduled_new_reqs]
        cached = output.scheduled_cached_reqs
        resumed_ids = [
            request_id
            for request_id, resumed in zip(
                cached.req_ids, cached.resumed_from_preemption
            )
            if resumed
        ]
        for request_id in new_ids:
            self.request_passes.setdefault(request_id, 1)
        for request_id in resumed_ids:
            self.request_passes[request_id] = (
                self.request_passes.get(request_id, 1) + 1
            )
            self.recomputed_tokens += int(
                output.num_scheduled_tokens.get(request_id, 0)
            )
        self.steps.append({
            "scheduled_requests": len(output.num_scheduled_tokens),
            "scheduled_tokens": int(output.total_num_scheduled_tokens),
            "new_requests": len(new_ids),
            "resumed_requests": len(resumed_ids),
            "running": int(running),
            "waiting": int(waiting),
        })

    def snapshot(self) -> dict[str, Any]:
        unique_requests = len(self.request_passes)
        peak_running = max(
            (step["running"] for step in self.steps), default=0
        )
        return {
            "execution_steps": len(self.steps),
            "execution_group_counts": [
                step["scheduled_requests"] for step in self.steps
            ],
            "batched_token_counts": [
                step["scheduled_tokens"] for step in self.steps
            ],
            "running_counts": [step["running"] for step in self.steps],
            "waiting_counts": [step["waiting"] for step in self.steps],
            "unique_requests": unique_requests,
            "peak_running": peak_running,
            "resumptions": sum(
                step["resumed_requests"] for step in self.steps
            ),
            "recomputed_tokens": self.recomputed_tokens,
            "observed_resume_waves": max(
                self.request_passes.values(), default=0
            ),
            "admission_waves": (
                math.ceil(unique_requests / peak_running)
                if peak_running
                else 0
            ),
        }
