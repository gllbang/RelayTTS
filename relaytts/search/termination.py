"""Common search termination semantics.

The generator uses ``None`` as the stop reason while a request is still
running.  A speculative beam boundary is deliberately non-terminal, whereas
EOS, a length cap, an empty response, and any other explicit stop reason are
terminal.  Keeping this policy in one module prevents each search strategy
from silently interpreting the vLLM output differently.
"""

from __future__ import annotations

from typing import Any


EOS_REASON = "EOS"
LENGTH_REASON = "length"
EMPTY_REASON = "empty"


def is_boundary_reason(reason: Any, boundary: str | None) -> bool:
    """Return whether ``reason`` denotes the search step separator."""
    return boundary is not None and reason == boundary


def is_terminal_reason(reason: Any, boundary: str | None) -> bool:
    """Return whether an output reason ends a candidate path.

    ``None`` is an in-flight output in vLLM V0 and must never be treated as
    EOS.  Only the configured separator is retained as a non-terminal SBE
    boundary; every other explicit reason is terminal.
    """
    if reason is None or is_boundary_reason(reason, boundary):
        return False
    return True


def beam_is_completed(
    beam: Any,
    token_length: int,
    boundary: str | None,
    max_model_len: int = 4096,
) -> bool:
    """Apply the same terminal-state contract to every search strategy."""
    if token_length >= max_model_len:
        return True
    reasons = getattr(beam, "stop_reasons", None) or ()
    reason = reasons[0] if reasons else None
    texts = getattr(beam, "next_texts", None) or ()
    text = texts[0] if texts else None
    if text == "":
        return True
    return is_terminal_reason(reason, boundary)


def search_round_is_completed(
    beam: Any,
    token_length: int,
    boundary: str | None,
    *,
    round_id: int,
    num_iterations: int,
    max_model_len: int = 4096,
) -> bool:
    """Apply termination semantics to one finite search round.

    ``max_tokens`` is a per-round generation cap. vLLM reports ``length``
    when that cap is reached, but the candidate must continue in the next
    round unless its accumulated context has reached ``max_model_len``.
    """
    if (
        round_id < num_iterations - 1
        and token_length < max_model_len
        and (getattr(beam, "stop_reasons", None) or (None,))[0]
        == LENGTH_REASON
    ):
        return False
    return beam_is_completed(beam, token_length, boundary, max_model_len)


def normalize_stop_reason(reason: Any, text: str) -> Any:
    """Normalize only genuinely empty outputs; preserve an in-flight None."""
    if reason is None and not text:
        return EMPTY_REASON
    return reason
