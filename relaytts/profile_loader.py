from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .planner import ResidencyPlanner
from .types import (
    GeneratorCapacityPoint,
    LayerProfile,
    MemoryBudget,
    PlannerConfig,
)


def load_planner_profile(
    path: str | Path,
    *,
    gpu_memory_cap_bytes: int | None = None,
    pack_token_tiers: tuple[int, ...] | None = None,
    expected_verifier_model: str | Path | None = None,
    expected_generator_model: str | Path | None = None,
    expected_combination: str | None = None,
    expected_backend: str = "v0",
    expected_vllm_version: str | None = "0.9.2",
) -> tuple[ResidencyPlanner, tuple[GeneratorCapacityPoint, ...]]:
    profile_path = Path(path).resolve()
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 2:
        raise ValueError(
            f"planner profile requires schema_version=2: {profile_path}"
        )
    owner = data.get("owner_combination")
    if not isinstance(owner, str) or not owner:
        raise ValueError(f"planner profile has no owner_combination: {profile_path}")
    if expected_combination is not None and owner != expected_combination:
        raise ValueError(
            "planner profile combination mismatch: "
            f"expected {expected_combination}, found {owner}"
        )
    backend = data.get("backend")
    if backend != expected_backend:
        raise ValueError(
            f"planner profile backend mismatch: expected {expected_backend}, found {backend}"
        )
    if expected_vllm_version is not None and data.get("vllm_version") != expected_vllm_version:
        raise ValueError(
            "planner profile vLLM version mismatch: "
            f"expected {expected_vllm_version}, found {data.get('vllm_version')}"
        )
    measurement_source = data.get("measurement_source")
    if not isinstance(measurement_source, str) or not measurement_source:
        raise ValueError(
            f"planner profile has no measurement_source: {profile_path}"
        )
    # Raw calibration logs are not distributed. The profile
    # stores the measured planner inputs directly; this field is provenance.
    if expected_verifier_model is not None:
        profiled_model = data.get("verifier_model")
        if not profiled_model:
            raise ValueError(
                f"planner profile does not identify its verifier: {profile_path}"
            )
        expected_name = Path(expected_verifier_model).name
        profiled_name = Path(profiled_model).name
        if expected_name != profiled_name:
            raise ValueError(
                "planner profile verifier mismatch: "
                f"expected {expected_name}, found {profiled_name}"
            )
    if expected_generator_model is not None:
        profiled_model = data.get("generator_model")
        if not profiled_model:
            raise ValueError(
                f"planner profile does not identify its generator: {profile_path}"
            )
        expected_name = Path(expected_generator_model).name
        profiled_name = Path(profiled_model).name
        if expected_name != profiled_name:
            raise ValueError(
                "planner profile generator mismatch: "
                f"expected {expected_name}, found {profiled_name}"
            )
    memory = MemoryBudget(**data["memory"])
    if gpu_memory_cap_bytes is not None:
        if gpu_memory_cap_bytes <= memory.guard_bytes:
            raise ValueError("GPU memory cap must exceed the guard budget")
        memory = replace(
            memory,
            gpu_bytes=min(int(gpu_memory_cap_bytes), memory.gpu_bytes),
        )
    verifier = data["verifier"]
    tiers = {
        int(tier): values
        for tier, values in verifier["token_tiers"].items()
    }
    if pack_token_tiers is not None:
        requested = tuple(sorted(set(map(int, pack_token_tiers))))
        missing = sorted(set(requested) - set(tiers))
        if missing:
            raise ValueError(
                f"planner profile has no verifier tiers for {missing}"
            )
        tiers = {tier: tiers[tier] for tier in requested}
    layers = tuple(
        LayerProfile(
            layer_id=index,
            weight_bytes=int(verifier["weight_bytes_per_layer"]),
            h2d_us=int(verifier["h2d_us_per_layer"]),
            compute_us_by_token_tier={
                tier: int(values["compute_us_per_layer"])
                for tier, values in tiers.items()
            },
            overlapped_us_by_token_tier={
                tier: int(values["overlapped_us_per_layer"])
                for tier, values in tiers.items()
            },
            activation_bytes_by_token_tier={
                tier: int(values["activation_bytes"])
                for tier, values in tiers.items()
            },
        )
        for index in range(int(verifier["num_layers"]))
    )
    planner = ResidencyPlanner(
        PlannerConfig(
            memory=memory,
            layer_profiles=layers,
            pack_token_tiers=tuple(sorted(tiers)),
            max_exposed_h2d_ratio=float(
                data.get("max_exposed_h2d_ratio", 0.10)
            ),
            fixed_verifier_us_per_pack=int(
                verifier.get("fixed_us_per_pack", 0)
            ),
            allow_conservative_shape_fallback=bool(
                data.get("allow_conservative_shape_fallback", False)
            ),
        )
    )

    points: list[GeneratorCapacityPoint] = []
    generator_profiles = data.get("generator_profiles")
    fixed_v0_only = data.get("planner_mode") == "fixed_v0"
    if not isinstance(generator_profiles, list) or (
        not generator_profiles and not fixed_v0_only
    ):
        raise ValueError(
            f"planner profile has no generator capacity profiles: {profile_path}"
        )
    for relative_path in generator_profiles:
        generator_path = profile_path.parent / relative_path
        generator = json.loads(generator_path.read_text(encoding="utf-8"))
        if generator.get("schema_version") != 2:
            raise ValueError(
                f"generator profile requires schema_version=2: {generator_path}"
            )
        generator_owner = generator.get("owner_combination")
        compatible_combinations = generator.get("compatible_combinations", [])
        if not isinstance(compatible_combinations, list):
            compatible_combinations = []
        if generator_owner != owner and owner not in compatible_combinations:
            raise ValueError(
                "generator profile combination mismatch: "
                f"expected {owner}, found {generator_owner}: {generator_path}"
            )
        if generator.get("backend") != expected_backend:
            raise ValueError(
                f"generator profile backend mismatch: {generator_path}"
            )
        if (
            expected_vllm_version is not None
            and generator.get("vllm_version") != expected_vllm_version
        ):
            raise ValueError(
                f"generator profile vLLM version mismatch: {generator_path}"
            )
        generator_source = generator.get("measurement_source")
        if not isinstance(generator_source, str) or not generator_source:
            raise ValueError(
                f"generator profile has no measurement_source: {generator_path}"
            )
        # Raw calibration logs are omitted; measured points are embedded here.
        for point in generator["points"]:
            points.append(
                GeneratorCapacityPoint(
                    kv_limit_bytes=int(point["limit_bytes"]),
                    num_sequences=int(generator["num_sequences"]),
                    context_token_tier=int(generator["context_tokens"]),
                    step_token_tier=int(generator["step_tokens"]),
                    waves=int(point["observed_waves"]),
                    latency_us=int(point["latency_us"]),
                    num_parent_groups=int(
                        generator.get(
                            "parent_groups", generator["num_sequences"]
                        )
                    ),
                    preemptions=int(point.get("resumptions", 0)),
                    recomputed_tokens=int(
                        point.get("recomputed_tokens", 0)
                    ),
                    execution_steps=int(
                        point.get("execution_steps", 0)
                        or point.get("scheduler", {}).get(
                            "execution_steps", 0
                        )
                    ),
                    max_resident_prefix_layers=(
                        int(point["max_resident_prefix_layers"])
                        if point.get("max_resident_prefix_layers") is not None
                        else None
                    ),
                )
            )
    return planner, tuple(points)
