#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "Usage: $0 <config.yaml> [forced-replay-results.jsonl] [run-tag]" >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fasttts_root="$(cd "${script_dir}/../../.." && pwd)"
workspace_root="${fasttts_root}"
benchmark_root="${fasttts_root}/benchmarks"
python_bin="${RELAYTTS_PYTHON:-python}"

config_path="$1"
if [[ "${config_path}" != /* ]]; then
    config_path="${benchmark_root}/${config_path}"
fi
if [[ ! -f "${config_path}" ]]; then
    echo "Config does not exist: ${config_path}" >&2
    exit 2
fi
if ! command -v "${python_bin}" >/dev/null 2>&1 && [[ ! -x "${python_bin}" ]]; then
    echo "Python interpreter not found: ${python_bin}" >&2
    exit 2
fi

artifact_root="${RELAYTTS_ARTIFACT_ROOT:-${workspace_root}/../relaytts-artifacts}"
mkdir -p "${artifact_root}/cache" "${artifact_root}/hf-cache" "${artifact_root}/tmp"

export CUDA_VISIBLE_DEVICES="${RELAYTTS_GPU:-0}"
if ! [[ "${CUDA_VISIBLE_DEVICES}" =~ ^[0-9]+$ ]]; then
    echo "RELAYTTS_GPU must be a non-negative GPU index" >&2
    exit 2
fi
export ENABLE_KVCACHED=false
export KVCACHED_AUTOPATCH=0
export KVCACHED_SOCKET_ROOT="${artifact_root}/tmp"
export VLLM_USE_V1=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export RELAYTTS_REQUIRE_BACKEND=v0
# Host-side offload buffers must remain pageable. Pinned buffers are driver-
# owned pages and can survive an abnormal CUDA worker exit.
export RELAYTTS_OFFLOAD_PIN_MEMORY=0
# Pinned CPU copies of a 7B verifier can survive an abnormal worker exit as
# driver-owned pages. Formal runs use pageable CPU truth unless explicitly
# overridden, preventing retries from accumulating host memory.
export RELAYTTS_PIN_HOST_LAYERS=0
# Disable the kvcached background page preallocator for one-shot benchmark
# processes. It is useful for a long-lived server, but adds an asynchronous
# allocator thread that can outlive a killed vLLM worker.
export KVCACHED_PAGE_PREALLOC_ENABLED="${KVCACHED_PAGE_PREALLOC_ENABLED:-false}"
export PYTHONPATH="${fasttts_root}${PYTHONPATH:+:${PYTHONPATH}}"
export RELAYTTS_REPO_ROOT="${workspace_root}"
export RELAYTTS_MODEL_ROOT="${RELAYTTS_MODEL_ROOT:-${workspace_root}/models}"
export RELAYTTS_WORKLOAD_ROOT="${RELAYTTS_WORKLOAD_ROOT:-${workspace_root}/workloads}"
export HF_HOME="${artifact_root}/hf-cache"
export XDG_CACHE_HOME="${artifact_root}/cache"
export TMPDIR="${artifact_root}/tmp"
if grep -Eq '^offload_enabled:[[:space:]]*true[[:space:]]*$' "${config_path}"; then
    if [[ "${PYTORCH_CUDA_ALLOC_CONF:-}" == *"expandable_segments:True"* ]]; then
        echo "Offload/sleep mode is incompatible with expandable CUDA segments" >&2
        exit 2
    fi
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
else
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

if [[ $# -ge 2 && -n "$2" ]]; then
    replay_path="$2"
    if [[ "${replay_path}" != /* ]]; then
        replay_path="${workspace_root}/${replay_path}"
    fi
    if [[ ! -f "${replay_path}" ]]; then
        echo "Replay trace does not exist: ${replay_path}" >&2
        exit 2
    fi
    export RELAYTTS_ENABLE_FORCED_REPLAY=1
    export RELAYTTS_FORCED_REPLAY_TRACE="${replay_path}"
else
    unset RELAYTTS_ENABLE_FORCED_REPLAY RELAYTTS_FORCED_REPLAY_TRACE
fi

cd "${benchmark_root}"
command=("${python_bin}" run_benchmarks.py "${config_path}")
if [[ -n "${RELAYTTS_N:-}" ]]; then
    command+=(--n "${RELAYTTS_N}")
fi
if [[ -n "${RELAYTTS_DATASET_PATH:-}" ]]; then
    command+=(--dataset-path "${RELAYTTS_DATASET_PATH}")
fi
if [[ -n "${RELAYTTS_DATASET_LIMIT:-}" ]]; then
    command+=(--dataset-limit "${RELAYTTS_DATASET_LIMIT}")
fi
if [[ -n "${RELAYTTS_SEARCH_APPROACH:-}" ]]; then
    command+=(--search-approach "${RELAYTTS_SEARCH_APPROACH}")
fi
if [[ -n "${RELAYTTS_OUTPUT_DIR:-}" ]]; then
    command+=(--output-dir "${RELAYTTS_OUTPUT_DIR}")
fi
if [[ -n "${RELAYTTS_BENCHMARK_NAME:-}" ]]; then
    command+=(--benchmark-name "${RELAYTTS_BENCHMARK_NAME}")
fi
if [[ "${RELAYTTS_WARMUP:-0}" == "1" ]]; then
    command+=(--warmup)
elif [[ -n "${RELAYTTS_WARMUP:-}" ]]; then
    command+=(--no-warmup)
fi
if [[ -n "${RELAYTTS_WARMUP_N:-}" ]]; then
    command+=(--warmup-n "${RELAYTTS_WARMUP_N}")
fi
if [[ -n "${RELAYTTS_VARIANT:-}" ]]; then
    command+=(--relaytts-variant "${RELAYTTS_VARIANT}")
fi
if [[ -n "${RELAYTTS_MEMORY_CAP_GIB:-}" ]]; then
    command+=(--memory-cap-gib "${RELAYTTS_MEMORY_CAP_GIB}")
fi
if [[ -n "${RELAYTTS_PACK_TOKEN_LIMIT:-}" ]]; then
    command+=(--pack-token-limit "${RELAYTTS_PACK_TOKEN_LIMIT}")
fi
if [[ -n "${RELAYTTS_STATIC_RESIDENT_LAYERS:-}" ]]; then
    command+=(--static-resident-layers "${RELAYTTS_STATIC_RESIDENT_LAYERS}")
fi
if [[ $# -eq 3 ]]; then
    command+=(--run-tag "$3")
fi
exec "${command[@]}"
