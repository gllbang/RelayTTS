from __future__ import annotations

import hashlib
import json
import os
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from types import MethodType
from typing import Any, Optional, Sequence

import torch


class ForcedTokenLogitsProcessor:
    """Pickle-safe exact-token replay for the vLLM V0 sampling path."""

    def __init__(self, token_ids: Sequence[int]) -> None:
        self.token_ids = tuple(int(token_id) for token_id in token_ids)

    def __call__(
        self,
        prompt_token_ids: Sequence[int],
        output_token_ids: Sequence[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        position = len(output_token_ids)
        if position >= len(self.token_ids):
            raise RuntimeError(
                f"forced replay exhausted at output position {position}"
            )
        forced_id = self.token_ids[position]
        logits.fill_(float("-inf"))
        logits[forced_id] = 0
        return logits


TRACE_SCHEMA_VERSION = 2
SUPPORTED_TRACE_SCHEMA_VERSIONS = {1, TRACE_SCHEMA_VERSION}
FORCED_TOKENS_KEY = "relaytts_forced_token_ids"
FORCED_REPLAY_TRACE_ENV = "RELAYTTS_FORCED_REPLAY_TRACE"
_active_replay_request_key: ContextVar[Optional[str]] = ContextVar(
    "relaytts_active_replay_request_key", default=None
)


def _replay_request_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


@lru_cache(maxsize=32)
def _load_search_replay_rounds(
    path: str, request_key: Optional[str] = None
) -> tuple[dict[str, Any], ...]:
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) == 1:
        record = records[0]
    elif request_key is None:
        if len(records) != 1:
            raise ValueError(
                "multi-request replay requires an active request prompt"
            )
        record = records[0]
    else:
        matches = [
            item for item in records
            if _replay_request_key(str(item.get("prompt", ""))) == request_key
        ]
        if len(matches) != 1:
            raise ValueError(
                "search replay request prompt matched "
                f"{len(matches)} traces"
            )
        record = matches[0]
    try:
        rounds = tuple(record["solutions"]["round_metrics"])
    except (KeyError, TypeError) as exc:
        raise ValueError("search replay is missing round metrics") from exc
    for round_id, round_data in enumerate(rounds):
        try:
            trace = round_data["generator"]["replay_trace"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"search replay round {round_id} is missing generator trace"
            ) from exc
        if trace["schema_version"] not in SUPPORTED_TRACE_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported replay trace: {trace}")
        survivor_ids = round_data.get("survivor_ids")
        if (
            not isinstance(survivor_ids, list)
            or not all(isinstance(value, str) for value in survivor_ids)
            or len(set(survivor_ids)) != len(survivor_ids)
        ):
            raise ValueError(
                f"search replay round {round_id} has malformed survivor_ids"
            )
    return rounds


def activate_forced_replay_request(prompt: str) -> None:
    """Select the trace record corresponding to the current search prompt."""
    _active_replay_request_key.set(_replay_request_key(prompt))


def activate_forced_replay_for_prompts(prompts: Sequence[str]) -> None:
    """Bind a single-request search invocation to its canonical trace row."""
    if not forced_replay_active():
        return
    if len(prompts) != 1:
        raise ValueError("forced replay requires exactly one active prompt")
    activate_forced_replay_request(str(prompts[0]))


def _active_search_replay_rounds(path: str) -> tuple[dict[str, Any], ...]:
    return _load_search_replay_rounds(
        str(Path(path).resolve()), _active_replay_request_key.get()
    )


def forced_replay_calls_for_round(
    round_id: int,
) -> Optional[list[dict[str, Any]]]:
    path = os.getenv(FORCED_REPLAY_TRACE_ENV)
    if not path:
        return None
    rounds = _active_search_replay_rounds(path)
    if not 0 <= round_id < len(rounds):
        raise ValueError(f"forced replay trace has no round {round_id}")
    return list(rounds[round_id]["generator"]["replay_trace"]["calls"])


def forced_replay_active() -> bool:
    """Return whether search ordering must follow the captured baseline."""
    return bool(os.getenv(FORCED_REPLAY_TRACE_ENV))


def forced_survivor_ids_for_round(round_id: int) -> Optional[list[str]]:
    path = os.getenv(FORCED_REPLAY_TRACE_ENV)
    if not path:
        return None
    rounds = _active_search_replay_rounds(path)
    if not 0 <= round_id < len(rounds):
        raise ValueError(f"forced replay trace has no round {round_id}")
    return list(rounds[round_id]["survivor_ids"])


def apply_forced_survivor_selection(
    candidate_ids: Sequence[str],
    beams: Sequence[Any],
    expected_survivor_ids: Optional[Sequence[str]],
) -> Optional[list[str]]:
    if expected_survivor_ids is None:
        return None
    if len(candidate_ids) != len(beams):
        raise RuntimeError("forced survivor replay candidate/beam count mismatch")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise RuntimeError("forced survivor replay requires unique candidate IDs")

    expected = list(expected_survivor_ids)
    missing = [value for value in expected if value not in set(candidate_ids)]
    if missing:
        raise RuntimeError(
            f"forced survivor replay is missing candidate IDs: {missing}"
        )

    expected_set = set(expected)
    for candidate_id, beam in zip(candidate_ids, beams):
        beam.pruned = candidate_id not in expected_set
    selected = [
        candidate_id
        for candidate_id, beam in zip(candidate_ids, beams)
        if not beam.pruned
    ]
    if selected != expected:
        raise RuntimeError(
            "forced survivor replay order mismatch: "
            f"selected {selected}, expected {expected}"
        )
    return selected


def sampling_params_with_forced_tokens(
    params: Any, token_ids: Sequence[int]
) -> Any:
    forced = copy_sampling_params(params)
    forced.max_tokens = len(token_ids)
    forced.min_tokens = len(token_ids)
    forced.ignore_eos = True
    extra_args = dict(forced.extra_args or {})
    extra_args[FORCED_TOKENS_KEY] = list(token_ids)
    forced.extra_args = extra_args
    processors = list(forced.logits_processors or ())
    processors.append(ForcedTokenLogitsProcessor(token_ids))
    forced.logits_processors = processors
    return forced


def copy_sampling_params(params: Any) -> Any:
    # SamplingParams contains mutable stop-token state, so preserve it with
    # the same deepcopy used by the search harness.
    import copy

    return copy.deepcopy(params)


def validate_forced_replay_call(
    actual: dict[str, Any], expected: dict[str, Any], *, call_id: int
) -> None:
    for field in ("prompt_token_ids", "output_token_ids"):
        if actual[field] != expected[field]:
            raise RuntimeError(
                f"forced replay call {call_id} mismatched {field}"
            )


def capture_generation_call(outputs: Sequence[Any]) -> dict[str, Any]:
    """Capture the exact vLLM token workload for one generate call."""
    prompts: list[list[int]] = []
    prompt_texts: list[str] = []
    completions: list[list[int]] = []
    output_texts: list[str] = []
    stop_reasons: list[str | None] = []
    for output in outputs:
        prompt_token_ids = getattr(output, "prompt_token_ids", None)
        if prompt_token_ids is None:
            raise ValueError("vLLM output did not include prompt token IDs")
        if len(output.outputs) != 1:
            raise ValueError("generator replay requires one output per request")
        output_token_ids = list(output.outputs[0].token_ids)
        if not output_token_ids:
            raise ValueError("generator replay cannot encode an empty output")
        prompts.append(list(prompt_token_ids))
        prompt_texts.append(str(getattr(output, "prompt", "")))
        completions.append(output_token_ids)
        output_texts.append(str(output.outputs[0].text))
        stop_reasons.append(output.outputs[0].stop_reason)
    return {
        "prompt_token_ids": prompts,
        "prompt_texts": prompt_texts,
        "output_token_ids": completions,
        "output_texts": output_texts,
        "stop_reasons": stop_reasons,
    }


def canonical_replay_output(
    expected_call: dict[str, Any] | None,
    index: int,
    actual_text: str,
    actual_stop_reason: str | None,
) -> tuple[str, str | None]:
    """Restore text boundaries omitted by token-only forced generation."""
    if expected_call is None or "output_texts" not in expected_call:
        return actual_text, actual_stop_reason
    texts = expected_call["output_texts"]
    reasons = expected_call.get("stop_reasons")
    if len(texts) != len(expected_call["output_token_ids"]):
        raise ValueError("forced replay output text count is malformed")
    if reasons is not None and len(reasons) != len(texts):
        raise ValueError("forced replay stop-reason count is malformed")
    return texts[index], reasons[index] if reasons is not None else actual_stop_reason


def canonical_replay_prompts(
    expected_call: dict[str, Any] | None,
    actual_prompts: Sequence[str],
) -> list[str]:
    if expected_call is None or "prompt_texts" not in expected_call:
        return list(actual_prompts)
    prompts = list(expected_call["prompt_texts"])
    if len(prompts) != len(actual_prompts) or not all(prompts):
        raise ValueError("forced replay canonical prompt texts are malformed")
    return prompts


def attach_generation_trace(
    generator: Any,
    calls: Sequence[dict[str, Any]],
) -> None:
    metrics = dict(getattr(generator, "last_generate_metrics", {}))
    payload = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "calls": list(calls),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    payload["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    metrics["replay_trace"] = payload
    generator.last_generate_metrics = metrics


def install_v1_forced_replay_sampler(engine: Any) -> None:
    """Force captured tokens after the normal vLLM V1 sampler executes."""
    core = engine.engine_core.engine_core
    worker_wrapper = core.model_executor.driver_worker
    worker = getattr(worker_wrapper, "worker", worker_wrapper)
    model_runner = worker.model_runner
    sampler = model_runner.sampler
    if getattr(sampler, "_relaytts_forced_replay_installed", False):
        return

    original_forward = sampler.forward

    def forward_with_forced_tokens(
        sampler_self: Any,
        logits: torch.Tensor,
        sampling_metadata: Any,
    ) -> Any:
        result = original_forward(
            logits=logits,
            sampling_metadata=sampling_metadata,
        )
        forced_ids: list[int] = []
        has_forced_request = False
        for request_id in model_runner.input_batch.req_ids:
            request = model_runner.requests[request_id]
            params = request.sampling_params
            extra_args = params.extra_args if params is not None else None
            token_ids = (
                extra_args.get(FORCED_TOKENS_KEY)
                if extra_args is not None
                else None
            )
            if token_ids is None:
                forced_ids.append(-1)
                continue
            position = len(request.output_token_ids)
            if position >= len(token_ids):
                raise RuntimeError(
                    f"forced replay exhausted request {request_id} at "
                    f"position {position}"
                )
            forced_ids.append(int(token_ids[position]))
            has_forced_request = True

        if not has_forced_request:
            return result
        sampled = result.sampled_token_ids
        if sampled.shape != (len(forced_ids), 1):
            raise RuntimeError(
                "forced replay requires non-speculative one-token sampling; "
                f"received shape {tuple(sampled.shape)}"
            )
        forced = torch.tensor(
            forced_ids,
            dtype=sampled.dtype,
            device=sampled.device,
        ).unsqueeze(1)
        result.sampled_token_ids = torch.where(forced >= 0, forced, sampled)
        return result

    sampler.forward = MethodType(forward_with_forced_tokens, sampler)
    sampler._relaytts_forced_replay_installed = True
