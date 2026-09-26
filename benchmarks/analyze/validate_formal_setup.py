from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml


FASTTTS_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = FASTTTS_ROOT.parent
os.environ.setdefault("RELAYTTS_REPO_ROOT", str(FASTTTS_ROOT))
os.environ.setdefault("RELAYTTS_MODEL_ROOT", str(FASTTTS_ROOT / "models"))
os.environ.setdefault("RELAYTTS_WORKLOAD_ROOT", str(FASTTTS_ROOT / "workloads"))

CONFIGS = {
    "g1.5_v7": {
        "vllm": "matrix_g1.5_v7_vllm.yaml",
        "fasttts": "matrix_g1.5_v7_fasttts.yaml",
        "relaytts": "matrix_g1.5_v7_relaytts.yaml",
    },
    "g1.5_v1.5": {
        "vllm": "matrix_g1.5_v1.5_vllm.yaml",
        "fasttts": "matrix_g1.5_v1.5_fasttts.yaml",
        "relaytts": "matrix_g1.5_v1.5_relaytts_parent_kv.yaml",
    },
    "g3_v7": {
        "vllm": "matrix_g3_v7_vllm.yaml",
        "fasttts": "matrix_g3_v7_fasttts.yaml",
        "relaytts": "matrix_g3_v7_relaytts.yaml",
    },
    "g7_v7": {
        "vllm": "g7_v7_vllm.yaml",
        "fasttts": "g7_v7_fasttts.yaml",
        "relaytts": "g7_v7_relaytts.yaml",
    },
}

# Boundary points use measured scheduler shapes rather than the broad matrix
# defaults. Keep these overrides under the same model/profile contract check so
# a tuned point cannot silently inherit another combination's planner.
OVERRIDE_CONFIGS = {
    ("g1.5_v7", 64): "matrix_g1.5_v7_relaytts_n64_seq128.yaml",
}

STATIC_KEYS = {
    "relaytts_monotonic_residency",
    "relaytts_pack_schedule",
    "relaytts_resident_schedule",
}
ELASTIC_V1_KEYS = {
    "relaytts_initial_kv_limit_bytes",
    "relaytts_kv_limit_schedule_bytes",
}


def _load_config(filename: str) -> tuple[Path, dict[str, Any]]:
    path = FASTTTS_ROOT / "benchmarks/configs/relaytts" / filename
    if not path.is_file():
        raise ValueError(f"missing formal config: {path}")
    value = _expand_environment(yaml.safe_load(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError(f"formal config must contain one mapping: {path}")
    return path, value


def _expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    return value


def _model_name(value: str) -> str:
    return Path(value).name


def _validate_model(path_value: Any, label: str, errors: list[str]) -> None:
    if not isinstance(path_value, str) or not path_value:
        errors.append(f"{label}: missing model path")
        return
    model_path = Path(path_value)
    if (
        os.getenv("RELAYTTS_REQUIRE_MODELS", "0") == "1"
        and (not model_path.is_dir() or not (model_path / "config.json").is_file())
    ):
        errors.append(f"{label}: model directory is incomplete: {model_path}")


def _validate_profile(
    profile_value: Any,
    generator_model: str,
    verifier_model: str,
    generator_prefix_caching: Any,
    requested_tiers: Any,
    label: str,
    errors: list[str],
    expected_combination: str | None = None,
) -> None:
    if not isinstance(profile_value, str) or not profile_value:
        errors.append(f"{label}: online planner profile is missing")
        return
    profile_path = Path(profile_value)
    if not profile_path.is_file():
        errors.append(f"{label}: planner profile does not exist: {profile_path}")
        return
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"{label}: invalid planner profile: {error}")
        return
    if not isinstance(profile, dict):
        errors.append(f"{label}: planner profile must be an object")
        return

    if profile.get("schema_version") != 2:
        errors.append(f"{label}: planner profile requires schema_version=2")
    owner = profile.get("owner_combination")
    if not isinstance(owner, str) or not owner:
        errors.append(f"{label}: planner profile has no owner_combination")
    elif expected_combination is not None and owner != expected_combination:
        errors.append(
            f"{label}: planner owner {owner} does not match {expected_combination}"
        )
    if profile.get("backend") != "v0":
        errors.append(f"{label}: planner profile backend must be v0")
    if profile.get("vllm_version") != "0.9.2":
        errors.append(f"{label}: planner profile vLLM version must be 0.9.2")
    measurement_source = profile.get("measurement_source")
    if not isinstance(measurement_source, str) or not measurement_source:
        errors.append(f"{label}: planner profile has no measurement_source")
    else:
        source_path = Path(measurement_source)
        if not source_path.is_absolute():
            source_path = (profile_path.parent / source_path).resolve()
        # Calibration logs are not distributed; measured values are embedded
        # in the planner profile and this field remains provenance metadata.

    # Validate the measured profile schema before comparing model names.  A
    # syntactically valid JSON file with missing/zero budgets can otherwise
    # make the online planner silently select an unmeasured point.
    memory = profile.get("memory")
    if not isinstance(memory, dict):
        errors.append(f"{label}: planner profile has no memory object")
        memory = {}
    for field in (
        "gpu_bytes",
        "generator_weight_bytes",
        "verifier_fixed_bytes",
        "runtime_bytes",
        "guard_bytes",
        "staging_bytes",
    ):
        value = memory.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            errors.append(f"{label}: memory.{field} must be a positive integer")
    verifier_kv_bytes = memory.get("verifier_kv_bytes")
    if not isinstance(verifier_kv_bytes, int) or isinstance(verifier_kv_bytes, bool) or verifier_kv_bytes < 0:
        errors.append(f"{label}: memory.verifier_kv_bytes must be a non-negative integer")

    verifier_profile = profile.get("verifier")
    if not isinstance(verifier_profile, dict):
        errors.append(f"{label}: planner profile has no verifier object")
        verifier_profile = {}
    for field in ("num_layers", "weight_bytes_per_layer", "h2d_us_per_layer"):
        value = verifier_profile.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            errors.append(f"{label}: verifier.{field} must be a positive integer")
    if isinstance(verifier_model, str) and isinstance(verifier_profile.get("num_layers"), int):
        model_config_path = Path(verifier_model) / "config.json"
        try:
            model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
            model_layers = model_config.get("num_hidden_layers")
            if isinstance(model_layers, int) and model_layers != verifier_profile["num_layers"]:
                errors.append(
                    f"{label}: planner num_layers={verifier_profile['num_layers']} "
                    f"does not match verifier config num_hidden_layers={model_layers}"
                )
        except (OSError, json.JSONDecodeError):
            # _validate_model reports incomplete model directories separately.
            pass
    token_tiers = verifier_profile.get("token_tiers")
    if not isinstance(token_tiers, dict) or not token_tiers:
        errors.append(f"{label}: verifier.token_tiers must be a non-empty object")
        token_tiers = {}
    for tier, values in token_tiers.items():
        try:
            int(tier)
        except (TypeError, ValueError):
            errors.append(f"{label}: invalid verifier token tier {tier!r}")
            continue
        if not isinstance(values, dict):
            errors.append(f"{label}: token tier {tier} is not an object")
            continue
        for field in (
            "compute_us_per_layer",
            "overlapped_us_per_layer",
            "activation_bytes",
        ):
            value = values.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"{label}: token tier {tier}.{field} must be non-negative integer")
    profiled_model = profile.get("verifier_model")
    if not profiled_model:
        errors.append(f"{label}: planner profile has no verifier_model")
    elif _model_name(profiled_model) != _model_name(verifier_model):
        errors.append(
            f"{label}: planner verifier {_model_name(profiled_model)} does not "
            f"match {_model_name(verifier_model)}"
        )
    profiled_generator = profile.get("generator_model")
    if not profiled_generator:
        errors.append(f"{label}: planner profile has no generator_model")
    elif _model_name(profiled_generator) != _model_name(generator_model):
        errors.append(
            f"{label}: planner generator {_model_name(profiled_generator)} does not "
            f"match {_model_name(generator_model)}"
        )
    generator_profiles = profile.get("generator_profiles")
    fixed_v0_only = profile.get("planner_mode") == "fixed_v0"
    if not isinstance(generator_profiles, list) or (
        not generator_profiles and not fixed_v0_only
    ):
        errors.append(f"{label}: planner profile has no generator_profiles")
        generator_profiles = []
    for relative_generator in generator_profiles:
        if not isinstance(relative_generator, str) or not relative_generator:
            errors.append(f"{label}: generator profile path is not a non-empty string")
            continue
        generator_path = (profile_path.parent / relative_generator).resolve()
        try:
            generator_path.relative_to(profile_path.parent)
        except ValueError:
            errors.append(f"{label}: generator profile escapes planner directory: {relative_generator}")
            continue
        try:
            generator_profile = json.loads(
                generator_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{label}: invalid generator profile {generator_path}: {error}")
            continue
        if not isinstance(generator_profile, dict):
            errors.append(f"{label}: generator profile is not an object: {generator_path}")
            continue
        generator_profile_model = generator_profile.get("model")
        if not generator_profile_model:
            errors.append(f"{label}: generator profile has no model: {generator_path}")
        elif _model_name(generator_profile_model) != _model_name(generator_model):
            errors.append(
                f"{label}: generator profile {_model_name(generator_profile_model)} "
                f"does not match {_model_name(generator_model)}"
            )
        if generator_profile.get("schema_version") != 2:
            errors.append(
                f"{label}: generator profile requires schema_version=2: {generator_path}"
            )
        compatible_combinations = generator_profile.get(
            "compatible_combinations", []
        )
        if not isinstance(compatible_combinations, list):
            compatible_combinations = []
        if (
            generator_profile.get("owner_combination") != owner
            and owner not in compatible_combinations
        ):
            errors.append(
                f"{label}: generator profile owner does not match planner: {generator_path}"
            )
        if generator_profile.get("backend") != "v0":
            errors.append(
                f"{label}: generator profile backend is not v0: {generator_path}"
            )
        if generator_profile.get("vllm_version") != "0.9.2":
            errors.append(
                f"{label}: generator profile vLLM version is not 0.9.2: {generator_path}"
            )
        generator_source = generator_profile.get("measurement_source")
        if not isinstance(generator_source, str) or not generator_source:
            errors.append(
                f"{label}: generator profile has no measurement_source: {generator_path}"
            )
        else:
            generator_source_path = Path(generator_source)
            if not generator_source_path.is_absolute():
                generator_source_path = (profile_path.parent / generator_source_path).resolve()
            # Calibration logs are not distributed; see the planner note above.
        for field in ("num_sequences", "context_tokens", "step_tokens"):
            value = generator_profile.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                errors.append(f"{label}: generator profile {field} is invalid: {generator_path}")
        parent_groups = generator_profile.get("parent_groups")
        if parent_groups is not None and (
            not isinstance(parent_groups, int)
            or isinstance(parent_groups, bool)
            or parent_groups <= 0
        ):
            errors.append(f"{label}: generator profile parent_groups is invalid: {generator_path}")
        if (
            isinstance(parent_groups, int)
            and isinstance(generator_profile.get("num_sequences"), int)
            and parent_groups > generator_profile["num_sequences"]
        ):
            errors.append(f"{label}: generator profile parent_groups exceeds num_sequences: {generator_path}")
        points = generator_profile.get("points")
        if not isinstance(points, list) or not points:
            errors.append(f"{label}: generator profile has no points: {generator_path}")
            points = []
        for point in points:
            if not isinstance(point, dict):
                errors.append(f"{label}: generator profile contains non-object point: {generator_path}")
                continue
            for field in ("limit_bytes", "latency_us", "observed_waves"):
                value = point.get(field)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    errors.append(f"{label}: generator point {field} is invalid: {generator_path}")
        profiled_generator_prefix = generator_profile.get("prefix_caching")
        if (
            profiled_generator_prefix is not None
            and bool(profiled_generator_prefix) != bool(generator_prefix_caching)
        ):
            errors.append(
                f"{label}: generator profile prefix-caching mode does not match "
                f"generator: {generator_path}"
            )
    if not profile.get("hardware"):
        errors.append(f"{label}: planner profile has no hardware metadata")
    profiled_prefix_caching = profile.get("prefix_caching")
    if (
        profiled_prefix_caching is not None
        and bool(profiled_prefix_caching) != bool(generator_prefix_caching)
    ):
        errors.append(
            f"{label}: planner prefix-caching mode does not match generator"
        )
    available_tiers = {
        int(value) for value in profile.get("verifier", {}).get("token_tiers", {})
    }
    missing_tiers = sorted(
        set(map(int, requested_tiers or ())) - available_tiers
    )
    if missing_tiers:
        errors.append(f"{label}: planner profile lacks pack tiers {missing_tiers}")


def _validate_override(
    combination: str,
    n: int,
    filename: str,
    errors: list[str],
) -> None:
    """Validate a tuned RelayTTS shape against its combination's base pair."""
    base_path, base = _load_config(CONFIGS[combination]["vllm"])
    path, config = _load_config(filename)
    label = f"{combination}/relaytts override n={n} ({path.name})"
    generator = config.get("generator_model", {})
    verifier = config.get("verifier_model", {})
    base_generator = base.get("generator_model", {})
    base_verifier = base.get("verifier_model", {})
    _validate_model(generator.get("model"), f"{label} generator", errors)
    _validate_model(verifier.get("model"), f"{label} verifier", errors)
    if generator.get("model") != base_generator.get("model"):
        errors.append(f"{label}: generator model differs from {base_path.name}")
    if verifier.get("model") != base_verifier.get("model"):
        errors.append(f"{label}: verifier model differs from {base_path.name}")
    if not config.get("enable_spec_diff"):
        errors.append(f"{label}: SBE is not enabled")
    if not config.get("enable_prefix_aware_scheduling"):
        errors.append(f"{label}: prefix-aware scheduling is not enabled")
    if config.get("offload_enabled"):
        errors.append(f"{label}: tuned co-resident shape unexpectedly enables offload")
    if verifier.get("relaytts_mode") != "relay":
        errors.append(f"{label}: relay mode is not enabled")
    if verifier.get("relaytts_executor") != "parent_kv":
        errors.append(f"{label}: parent-KV executor is not enabled")
    if verifier.get("relaytts_profile_owner") != combination:
        errors.append(
            f"{label}: relaytts_profile_owner must be {combination}"
        )
    search = dict(config.get("search_config") or {})
    base_search = dict(base.get("search_config") or {})
    if search.get("n") != n:
        errors.append(f"{label}: search n is {search.get('n')}, expected {n}")
    search.pop("n", None)
    base_search.pop("n", None)
    if search != base_search:
        errors.append(f"{label}: search configuration differs from {base_path.name}")
    _validate_profile(
        verifier.get("relaytts_planner_profile"),
        str(generator.get("model", "")),
        str(verifier.get("model", "")),
        generator.get("enable_prefix_caching"),
        verifier.get("relaytts_planner_pack_token_tiers"),
        label,
        errors,
        expected_combination=combination,
    )


def validate() -> list[str]:
    errors: list[str] = []
    for combination, filenames in CONFIGS.items():
        configs: dict[str, dict[str, Any]] = {}
        for method, filename in filenames.items():
            path, config = _load_config(filename)
            configs[method] = config
            label = f"{combination}/{method} ({path.name})"
            generator = config.get("generator_model", {})
            verifier = config.get("verifier_model", {})
            _validate_model(generator.get("model"), f"{label} generator", errors)
            _validate_model(verifier.get("model"), f"{label} verifier", errors)
            for side, model in (("generator", generator), ("verifier", verifier)):
                try:
                    utilization = float(model["gpu_memory_utilization"])
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{label}: invalid {side} gpu_memory_utilization")
                    continue
                if not 0 < utilization <= 0.95:
                    errors.append(
                        f"{label}: {side} gpu_memory_utilization must be in (0, 0.95]"
                    )
            if not config.get("offload_enabled", False):
                total = float(generator.get("gpu_memory_utilization", 1)) + float(
                    verifier.get("gpu_memory_utilization", 1)
                )
                if total > 0.95 + 1e-9:
                    errors.append(
                        f"{label}: co-resident utilization sum {total:.2f} exceeds 0.95"
                    )
            found_v1 = sorted(ELASTIC_V1_KEYS & generator.keys())
            if found_v1:
                errors.append(f"{label}: V1-only generator controls present: {found_v1}")

            expects_sbe = method != "vllm"
            if bool(config.get("enable_spec_diff")) != expects_sbe:
                errors.append(f"{label}: SBE flag does not match the method")
            if bool(config.get("enable_prefix_aware_scheduling")) != expects_sbe:
                errors.append(f"{label}: prefix scheduling flag does not match the method")
            if method == "relaytts":
                if verifier.get("relaytts_mode") != "relay":
                    errors.append(f"{label}: relay mode is not enabled")
                if verifier.get("relaytts_executor") != "parent_kv":
                    errors.append(f"{label}: parent-KV executor is not enabled")
                if verifier.get("relaytts_profile_owner") != combination:
                    errors.append(
                        f"{label}: relaytts_profile_owner must be {combination}"
                    )
                found_static = sorted(STATIC_KEYS & verifier.keys())
                if found_static:
                    errors.append(f"{label}: static RelayTTS controls present: {found_static}")
                _validate_profile(
                    verifier.get("relaytts_planner_profile"),
                    str(generator.get("model", "")),
                    str(verifier.get("model", "")),
                    generator.get("enable_prefix_caching"),
                    verifier.get("relaytts_planner_pack_token_tiers"),
                    label,
                    errors,
                    expected_combination=combination,
                )

        vllm = configs["vllm"]
        fasttts = configs["fasttts"]
        for key in ("generator_model", "verifier_model", "search_config"):
            if vllm.get(key) != fasttts.get(key):
                errors.append(
                    f"{combination}: vLLM and FastTTS differ in {key}"
                )
        if vllm.get("offload_enabled") != fasttts.get("offload_enabled"):
            errors.append(f"{combination}: vLLM and FastTTS offload modes differ")
        relay = configs["relaytts"]
        for side in ("generator_model", "verifier_model"):
            baseline_model = vllm.get(side, {}).get("model")
            relay_model = relay.get(side, {}).get("model")
            if baseline_model != relay_model:
                errors.append(f"{combination}: RelayTTS changes the {side} model")
        # Scheduler capacity is an experimental control. RelayTTS may change
        # memory placement and SBE, but it must not receive a larger generator
        # batch window than either baseline method.
        for field in (
            "max_num_seqs",
            "max_num_batched_tokens",
            "max_model_len",
            "enable_prefix_caching",
        ):
            values = {
                method: configs[method].get("generator_model", {}).get(field)
                for method in ("vllm", "fasttts", "relaytts")
            }
            if len(set(values.values())) != 1:
                errors.append(
                    f"{combination}: generator {field} differs across methods: {values}"
                )
        if vllm.get("search_config") != relay.get("search_config"):
            errors.append(f"{combination}: RelayTTS changes the search configuration")
    for (combination, n), filename in OVERRIDE_CONFIGS.items():
        _validate_override(combination, n, filename, errors)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    errors = validate()
    if errors:
        if not args.quiet:
            print(json.dumps({"status": "invalid", "errors": errors}, indent=2))
        return 1
    if not args.quiet:
        print(json.dumps({"status": "ok", "formal_configs": 12}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
