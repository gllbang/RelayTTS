from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from .types import GeneratorCapacityPoint, LayerProfile


def conservative_tier(table: Mapping[int, int], token_count: int) -> int:
    """Return the first profiled value at or above token_count."""
    for tier in sorted(table):
        if token_count <= tier:
            return table[tier]
    raise KeyError(f"no conservative profile tier for {token_count} tokens")


def wave_cliff_points(
    points: Iterable[GeneratorCapacityPoint],
) -> tuple[GeneratorCapacityPoint, ...]:
    """Keep measured KV points that enter a better scheduler regime."""
    cliffs: list[GeneratorCapacityPoint] = []
    best_waves: int | None = None
    best_steps: int | None = None
    for point in sorted(points, key=lambda value: value.kv_limit_bytes):
        improves_waves = best_waves is None or point.waves < best_waves
        improves_steps = (
            point.execution_steps > 0
            and (best_steps is None or point.execution_steps < best_steps)
        )
        if improves_waves or improves_steps:
            cliffs.append(point)
        best_waves = (
            point.waves if best_waves is None else min(best_waves, point.waves)
        )
        if point.execution_steps > 0:
            best_steps = (
                point.execution_steps
                if best_steps is None
                else min(best_steps, point.execution_steps)
            )
    return tuple(cliffs)


def verifier_pack_cost_us(
    layers: Sequence[LayerProfile],
    resident_prefix_layers: int,
    token_count: int,
    fixed_us: int = 0,
) -> tuple[int, int]:
    """Return measured pipeline time and exposed H2D time for one pack."""
    if not 0 <= resident_prefix_layers <= len(layers):
        raise ValueError("invalid resident prefix")
    total_us = fixed_us
    exposed_us = 0
    for index, layer in enumerate(layers):
        compute_us = conservative_tier(layer.compute_us_by_token_tier, token_count)
        if index < resident_prefix_layers:
            total_us += compute_us
            continue
        overlapped_us = conservative_tier(
            layer.overlapped_us_by_token_tier, token_count
        )
        total_us += overlapped_us
        exposed_us += max(0, overlapped_us - compute_us)
    return total_us, exposed_us


def verifier_cost_us(
    layers: Sequence[LayerProfile],
    resident_prefix_layers: int,
    pack_tokens: Sequence[int],
    fixed_us_per_pack: int = 0,
) -> tuple[int, int]:
    total_us = 0
    exposed_us = 0
    for tokens in pack_tokens:
        pack_us, pack_exposed_us = verifier_pack_cost_us(
            layers,
            resident_prefix_layers,
            max(tokens, 1),
            fixed_us_per_pack,
        )
        total_us += pack_us
        exposed_us += pack_exposed_us
    return total_us, exposed_us
