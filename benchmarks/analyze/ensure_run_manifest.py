from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml


SOURCE_ROOT = Path(__file__).resolve().parents[2]


ENV_KEYS = (
    "PYTORCH_CUDA_ALLOC_CONF",
    "RELAYTTS_BENCHMARK_NAME",
    "RELAYTTS_DATASET_LIMIT",
    "RELAYTTS_DATASET_PATH",
    "RELAYTTS_MEMORY_CAP_GIB",
    "RELAYTTS_N",
    "RELAYTTS_OFFLOAD_PIN_MEMORY",
    "RELAYTTS_PIN_HOST_LAYERS",
    "RELAYTTS_PACK_TOKEN_LIMIT",
    "RELAYTTS_SEARCH_APPROACH",
    "RELAYTTS_SEED",
    "RELAYTTS_STATIC_RESIDENT_LAYERS",
    "RELAYTTS_VARIANT",
    "RELAYTTS_WARMUP",
    "RELAYTTS_WARMUP_N",
    "KVCACHED_PAGE_PREALLOC_ENABLED",
    "ENABLE_KVCACHED",
    "KVCACHED_AUTOPATCH",
    "RELAYTTS_REQUIRE_BACKEND",
    "VLLM_USE_V1",
)


def portable_path(path: str | os.PathLike[str] | None) -> str | None:
    """Represent a path without retaining machine or account components."""
    if not path:
        return None
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        return candidate.as_posix()
    resolved = candidate.resolve(strict=False)
    try:
        return resolved.relative_to(SOURCE_ROOT).as_posix()
    except ValueError:
        return f"external/{resolved.name}" if resolved.name else "external"


def portable_environment() -> dict[str, str | None]:
    values = {key: os.environ.get(key) for key in ENV_KEYS}
    dataset_path = values.get("RELAYTTS_DATASET_PATH")
    if dataset_path:
        values["RELAYTTS_DATASET_PATH"] = portable_path(dataset_path)
    return values


def stable_run_tag(value: str | None) -> str | None:
    if value is None:
        return None
    return "run-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]

IMPLEMENTATION_FILES = (
    "relaytts/config.py",
    "benchmarks/benchmark_config.py",
    "benchmarks/run_benchmarks.py",
    "benchmarks/analyze/validate_formal_setup.py",
    "benchmarks/analyze/validate_formal_contract.py",
    "benchmarks/scripts/relaytts/run_gpu.sh",
    "benchmarks/scripts/relaytts/run_final_experiments.sh",
    "relaytts/fasttts.py",
    "relaytts/models/vllm_wrapper.py",
    "relaytts/models/tts_llm.py",
    "relaytts/models/generator_engine.py",
    "relaytts/models/custom_scheduler.py",
    "relaytts/models/spec_stopchecker.py",
    "relaytts/models/math_shepherd_vllm.py",
    "relaytts/models/skywork_qwen_vllm.py",
    "relaytts/planner.py",
    "relaytts/profile_loader.py",
    "relaytts/replay.py",
    "relaytts/verifier/adapter.py",
    "relaytts/verifier/relay_executor.py",
    "relaytts/search/beam_search.py",
    "relaytts/search/dvts.py",
    "relaytts/search/relay_control.py",
    "relaytts/search/result_contract.py",
    "relaytts/search/termination.py",
    "relaytts/search/vg_search.py",
    "relaytts/search/best_of_n.py",
    "relaytts/search/dynamic_branching.py",
)

# These files only validate or orchestrate runs.  A change to either file does
# not alter model execution, so historical measurements remain compatible when
# every runtime implementation, config, profile, and environment field still
# matches.  Runtime files remain strict below.
NON_RUNTIME_IMPLEMENTATION_FILES = frozenset({
    "benchmarks/analyze/validate_formal_setup.py",
    "benchmarks/scripts/relaytts/run_final_experiments.sh",
})


def file_identity(path: str | None) -> dict[str, object] | None:
    if not path:
        return None
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "path": portable_path(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def content_identity(path: str | None) -> dict[str, object] | None:
    identity = file_identity(path)
    if identity is None:
        return None
    resolved = Path(path).resolve()
    identity["sha256"] = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return identity


def planner_profile_identity(config: Path) -> dict[str, object] | None:
    data = _expand_environment(yaml.safe_load(config.read_text(encoding="utf-8"))) or {}
    if not isinstance(data, dict):
        return None
    profile = (data.get("verifier_model") or {}).get(
        "relaytts_planner_profile"
    )
    identity = content_identity(profile)
    if identity is None:
        return None
    profile_path = Path(str(profile)).resolve()
    try:
        profile_data = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return identity
    generator_identities = []
    for relative_path in profile_data.get("generator_profiles", []):
        generator_path = profile_path.parent / str(relative_path)
        generator_identities.append(content_identity(str(generator_path)))
    identity["generator_profiles"] = generator_identities
    return identity


def _expand_environment(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    return value


def build_manifest(config: Path, replay: str | None, run_tag: str | None) -> dict:
    config = config.resolve()
    source_root = SOURCE_ROOT
    payload = {
        "schema": 1,
        "config_path": portable_path(config),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "environment": portable_environment(),
        "forced_replay": file_identity(replay),
        "planner_profile": planner_profile_identity(config),
        "implementation_sha256": {
            relative: hashlib.sha256(
                (source_root / relative).read_bytes()
            ).hexdigest()
            for relative in IMPLEMENTATION_FILES
        },
        "run_tag": stable_run_tag(run_tag),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return {
        "fingerprint": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        "payload": payload,
    }


def write_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def ensure_manifest(
    result: Path, config: Path, replay: str | None, run_tag: str | None
) -> int:
    manifest_path = Path(f"{result}.run.json")
    expected = build_manifest(config, replay, run_tag)
    if not manifest_path.exists():
        write_atomic(manifest_path, expected)
        return 0
    actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    if actual.get("fingerprint") == expected["fingerprint"]:
        return 0
    if _compatible_manifest(actual, expected):
        return 0
    print(json.dumps({
        "status": "config_mismatch",
        "result": str(result),
        "manifest": str(manifest_path),
        "actual": actual,
        "expected": expected,
    }, sort_keys=True))
    return 3


def _compatible_manifest(actual: dict, expected: dict) -> bool:
    """Accept metadata-only validator/orchestrator changes for old results."""
    actual_payload = actual.get("payload")
    expected_payload = expected.get("payload")
    if not isinstance(actual_payload, dict) or not isinstance(expected_payload, dict):
        return False
    for key in actual_payload.keys() | expected_payload.keys():
        if key == "implementation_sha256":
            continue
        if actual_payload.get(key) != expected_payload.get(key):
            return False
    actual_impl = actual_payload.get("implementation_sha256", {})
    expected_impl = expected_payload.get("implementation_sha256", {})
    if not isinstance(actual_impl, dict) or not isinstance(expected_impl, dict):
        return False
    for relative in actual_impl.keys() | expected_impl.keys():
        if relative in NON_RUNTIME_IMPLEMENTATION_FILES:
            continue
        if actual_impl.get(relative) != expected_impl.get(relative):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--replay")
    parser.add_argument("--run-tag")
    args = parser.parse_args()
    return ensure_manifest(args.result, args.config, args.replay, args.run_tag)


if __name__ == "__main__":
    raise SystemExit(main())
