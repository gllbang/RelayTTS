from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

from ..types import Candidate, VerificationPack


class ParentCompletePacker:
    """Pack sibling candidates without splitting a parent group when possible."""

    def __init__(self, token_limit: int) -> None:
        if token_limit <= 0:
            raise ValueError("token_limit must be positive")
        self.token_limit = token_limit

    def pack(self, candidates: Sequence[Candidate]) -> tuple[VerificationPack, ...]:
        groups: OrderedDict[str, list[Candidate]] = OrderedDict()
        for candidate in candidates:
            if candidate.new_token_count < 0:
                raise ValueError("candidate token count must be non-negative")
            groups.setdefault(candidate.parent_id, []).append(candidate)

        packs: list[VerificationPack] = []
        current: list[Candidate] = []
        current_tokens = 0

        def flush() -> None:
            nonlocal current, current_tokens
            if current:
                packs.append(VerificationPack(tuple(current), current_tokens))
                current = []
                current_tokens = 0

        for group in groups.values():
            group_tokens = sum(candidate.new_token_count for candidate in group)
            if group_tokens <= self.token_limit:
                if current and current_tokens + group_tokens > self.token_limit:
                    flush()
                current.extend(group)
                current_tokens += group_tokens
                continue

            flush()
            split: list[Candidate] = []
            split_tokens = 0
            for candidate in group:
                tokens = candidate.new_token_count
                if split and split_tokens + tokens > self.token_limit:
                    packs.append(VerificationPack(tuple(split), split_tokens))
                    split = []
                    split_tokens = 0
                split.append(candidate)
                split_tokens += tokens
                if split_tokens >= self.token_limit:
                    packs.append(VerificationPack(tuple(split), split_tokens))
                    split = []
                    split_tokens = 0
            if split:
                packs.append(VerificationPack(tuple(split), split_tokens))
        flush()
        return tuple(packs)


def restore_score_order(
    packs: Sequence[VerificationPack], pack_scores: Sequence[Sequence[float]]
) -> list[float]:
    if len(packs) != len(pack_scores):
        raise ValueError("score pack count mismatch")
    ordered: list[tuple[int, float]] = []
    for pack, scores in zip(packs, pack_scores):
        if len(pack.candidates) != len(scores):
            raise ValueError("score count mismatch within pack")
        ordered.extend(
            (candidate.original_index, score)
            for candidate, score in zip(pack.candidates, scores)
        )
    indices = [index for index, _ in ordered]
    if len(set(indices)) != len(indices):
        raise ValueError("original indices must be unique")
    return [score for _, score in sorted(ordered)]
