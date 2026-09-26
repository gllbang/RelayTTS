"""Shared result-contract helpers for every search strategy.

The benchmark compares methods only when they return the requested number of
completed candidates and expose enough accounting to audit the work done.
Keeping the contract construction in one place avoids strategy-specific
omissions that previously allowed truncated searches to look successful.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def build_search_contract(
    *,
    requested_n: int,
    completed_n: int,
    returned_n: int,
    rounds: int,
    generated_tokens: int,
    boundary: str | None,
) -> dict[str, Any]:
    """Build the canonical per-request search contract."""
    requested_n = int(requested_n)
    completed_n = int(completed_n)
    returned_n = int(returned_n)
    generated_tokens = int(generated_tokens)
    if requested_n <= 0:
        raise ValueError("requested_n must be positive")
    if min(completed_n, returned_n, rounds, generated_tokens) < 0:
        raise ValueError("search contract counters cannot be negative")
    return {
        "requested_n": requested_n,
        "completed_n": completed_n,
        "returned_n": returned_n,
        "complete": completed_n >= requested_n and returned_n == requested_n,
        "rounds": int(rounds),
        "generated_tokens": generated_tokens,
        "boundary": boundary,
    }


def finalize_search_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Recompute completion after per-problem results have been grouped.

    Search implementations construct the contract before grouping completed
    beams by prompt, so ``returned_n`` is filled in afterwards. Keeping this
    final step explicit prevents a valid result from being marked incomplete
    merely because the initial placeholder was zero.
    """
    contract["complete"] = (
        int(contract.get("completed_n", 0)) >= int(contract["requested_n"])
        and int(contract.get("returned_n", 0)) == int(contract["requested_n"])
    )
    return contract


def finalise_open_beams(
    beams: Sequence[Any],
    *,
    finish_reason: str,
    completion_time: float,
) -> list[Any]:
    """Close candidates left open by a finite search horizon.

    A fixed iteration budget is a valid terminal condition.  Without this
    finalisation, non-EOS paths disappear from the result and the measured
    method silently executes a smaller workload than requested.
    """
    finalised: list[Any] = []
    for beam in beams:
        if getattr(beam, "pruned", False):
            continue
        if not getattr(beam, "completed", False):
            beam.completed = True
            beam.finish_reason = finish_reason
            beam.completion_time = completion_time
        finalised.append(beam)
    return finalised


def recover_pruned_candidates(
    completed_beams: Sequence[Any],
    candidate_pool: Sequence[Any],
    *,
    requested_n: int,
    completion_time: float,
    finish_reason: str = "beam_pruned",
) -> list[Any]:
    """Restore generated paths discarded by finite beam pruning.

    A search can retain only ``n / beam_width`` paths for later rounds.  If
    those live paths all stop at the same boundary, returning immediately
    would expose fewer than the requested candidates.  Paths in
    ``candidate_pool`` already have generated text and verifier scores, so
    restore them as terminal candidates instead of fabricating duplicates.
    """
    if requested_n <= 0:
        raise ValueError("requested_n must be positive")
    recovered = list(completed_beams)
    seen = {id(beam) for beam in recovered}
    for beam in candidate_pool:
        if len(recovered) >= requested_n:
            break
        if id(beam) in seen:
            continue
        seen.add(id(beam))
        beam.pruned = False
        if not getattr(beam, "completed", False):
            beam.completed = True
            beam.finish_reason = finish_reason
            beam.completion_time = completion_time
        recovered.append(beam)
    return recovered
