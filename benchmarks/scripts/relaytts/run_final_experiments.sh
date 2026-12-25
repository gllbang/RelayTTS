#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fasttts_root="$(cd "${script_dir}/../../.." && pwd)"
workspace_root="${fasttts_root}"
result_root="${RELAYTTS_RESULT_ROOT:-${workspace_root}/../relaytts-results}"
log_root="${result_root}/logs"
python_bin="${RELAYTTS_PYTHON:-python}"
gpu="${RELAYTTS_GPU:-0}"
tag_prefix="${RELAYTTS_RUN_TAG_PREFIX:-seed}"
seeds="${RELAYTTS_SEEDS:-42 43 44}"
dry_run="${RELAYTTS_DRY_RUN:-0}"
preflight_rows="${RELAYTTS_PREFLIGHT_ROWS:-0}"
shard_count="${RELAYTTS_SHARD_COUNT:-1}"
shard_index="${RELAYTTS_SHARD_INDEX:-0}"
dynamic_queue="${RELAYTTS_DYNAMIC_QUEUE:-0}"
point_failures=0
lock_root="${result_root}/locks"

# run_gpu.sh changes its cwd to benchmarks before launching the Python
# benchmark. Normalize caller-provided relative roots here so the benchmark
# and the controller always address the same result directory.
if [[ "${result_root}" != /* ]]; then
    result_root="${workspace_root}/${result_root}"
    log_root="${result_root}/logs"
    lock_root="${result_root}/locks"
fi

if ! [[ "${gpu}" =~ ^[0-9]+$ ]]; then
    echo "RELAYTTS_GPU must be a non-negative GPU index" >&2
    exit 2
fi
if ! [[ "${shard_count}" =~ ^[1-9][0-9]*$ ]] ||
    ! [[ "${shard_index}" =~ ^[0-9]+$ ]] ||
    (( shard_index >= shard_count )); then
    echo "Invalid shard: index=${shard_index}, count=${shard_count}" >&2
    exit 2
fi
if [[ "${dynamic_queue}" != "0" && "${dynamic_queue}" != "1" ]]; then
    echo "RELAYTTS_DYNAMIC_QUEUE must be 0 or 1" >&2
    exit 2
fi
if ! [[ "${preflight_rows}" =~ ^[0-9]+$ ]]; then
    echo "RELAYTTS_PREFLIGHT_ROWS must be a non-negative integer" >&2
    exit 2
fi
for seed in ${seeds}; do
    if ! [[ "${seed}" =~ ^[0-9]+$ ]]; then
        echo "RELAYTTS_SEEDS must contain non-negative integers" >&2
        exit 2
    fi
done
mkdir -p "${result_root}" "${log_root}" "${lock_root}"
export PYTHONPATH="${fasttts_root}:${fasttts_root}/benchmarks${PYTHONPATH:+:${PYTHONPATH}}"
export RELAYTTS_REPO_ROOT="${workspace_root}"
export RELAYTTS_MODEL_ROOT="${RELAYTTS_MODEL_ROOT:-${workspace_root}/models}"
export RELAYTTS_WORKLOAD_ROOT="${RELAYTTS_WORKLOAD_ROOT:-${workspace_root}/workloads}"
if [[ "${dry_run}" != "1" ]]; then
    export RELAYTTS_REQUIRE_MODELS=1
fi
manifest_path="${RELAYTTS_WORKLOAD_ROOT}/manifest.json"
if [[ -f "${manifest_path}" ]]; then
    "${python_bin}" "${fasttts_root}/benchmarks/data/validate_final_datasets.py" \
        "${manifest_path}" >&2
else
    echo "Dataset manifest not found at ${manifest_path}; setup validation will rely on the supplied workload paths" >&2
fi
"${python_bin}" "${fasttts_root}/benchmarks/analyze/validate_formal_setup.py" >&2
echo "Formal worker GPU${gpu}: shard ${shard_index}/${shard_count}" >&2
report_worker_exit() {
    local status=$?
    # EXIT traps otherwise replace the worker's real status with the status of
    # the final echo, which hid failed/incomplete workers as successful.
    trap - EXIT
    # Functions used in command substitutions run in a Bash subshell and
    # inherit this trap.  They are not worker exits; reporting them made a
    # successful point look like an early worker termination in the control
    # log.  Only the top-level shell owns the worker status.
    if (( BASH_SUBSHELL == 0 )); then
        echo "Formal worker GPU${gpu} exited with status ${status}" >&2
    fi
    exit "${status}"
}
trap report_worker_exit EXIT

point_selected() {
    local key="$1" checksum bucket
    if [[ "${dynamic_queue}" == "1" ]]; then
        return 0
    fi
    if (( shard_count == 1 )); then
        return 0
    fi
    read -r checksum _ < <(printf '%s' "${key}" | cksum)
    bucket=$((checksum % shard_count))
    [[ "${bucket}" -eq "${shard_index}" ]]
}

begin_point() {
    local key="$1"
    if ! point_selected "${key}"; then
        if [[ "${dry_run}" == "1" ]]; then
            echo "SHARDSKIP ${key} shard=${shard_index}/${shard_count}" >&2
        fi
        return 1
    fi
    if [[ "${dry_run}" == "1" ]]; then
        echo "DRYRUN_POINT ${key} shard=${shard_index}/${shard_count}" >&2
        return 0
    fi
    exec {point_lock_fd}>"${lock_root}/${key}.lock"
    if [[ "${dynamic_queue}" == "1" ]]; then
        if ! flock -n "${point_lock_fd}"; then
            echo "BUSY ${key}; another GPU owns this point" >&2
            exec {point_lock_fd}>&-
            return 1
        fi
    else
        flock "${point_lock_fd}"
    fi
    echo "POINT ${key} on GPU${gpu}" >&2
}

end_point() {
    if [[ "${dry_run}" == "1" ]]; then
        return 0
    fi
    flock -u "${point_lock_fd}"
    exec {point_lock_fd}>&-
}

config_for() {
    local combination="$1" method="$2"
    case "${combination}:${method}" in
        g1.5_v7:vllm) echo configs/relaytts/matrix_g1.5_v7_vllm.yaml ;;
        g1.5_v7:fasttts) echo configs/relaytts/matrix_g1.5_v7_fasttts.yaml ;;
        g1.5_v7:relaytts) echo configs/relaytts/matrix_g1.5_v7_relaytts.yaml ;;
        g1.5_v1.5:vllm) echo configs/relaytts/matrix_g1.5_v1.5_vllm.yaml ;;
        g1.5_v1.5:fasttts) echo configs/relaytts/matrix_g1.5_v1.5_fasttts.yaml ;;
        g1.5_v1.5:relaytts) echo configs/relaytts/matrix_g1.5_v1.5_relaytts_parent_kv.yaml ;;
        g3_v7:vllm) echo configs/relaytts/matrix_g3_v7_vllm.yaml ;;
        g3_v7:fasttts) echo configs/relaytts/matrix_g3_v7_fasttts.yaml ;;
        g3_v7:relaytts) echo configs/relaytts/matrix_g3_v7_relaytts.yaml ;;
        g7_v7:vllm) echo configs/relaytts/g7_v7_vllm.yaml ;;
        g7_v7:fasttts) echo configs/relaytts/g7_v7_fasttts.yaml ;;
        g7_v7:relaytts) echo configs/relaytts/g7_v7_relaytts.yaml ;;
        *) echo "No config for ${combination}:${method}" >&2; return 2 ;;
    esac
}

iteration_count() {
    [[ "$1" == dvts ]] && echo 2 || echo 8
}

find_result() {
    local output_dir="$1" name="$2" n="$3" search="$4"
    local iterations
    iterations="$(iteration_count "${search}")"
    find "${output_dir}" -maxdepth 1 -type f \
        -name "${name}_bw4_n${n}_iter${iterations}*_${tag}_results.jsonl" \
        -print | sort | tail -n 1
}

result_complete() {
    local result="$1" dataset="$2" expected_rows="$3"
    [[ -n "${result}" && -f "${result}" ]] || return 1
    "${python_bin}" "${fasttts_root}/benchmarks/analyze/validate_result_jsonl.py" \
        "${result}" "${dataset}" --rows "${expected_rows}" --quiet
}

result_contract_valid() {
    local result="$1" method="$2" expected_n="$3"
    [[ -n "${result}" && -f "${result}" ]] || return 1
    "${python_bin}" "${fasttts_root}/benchmarks/analyze/validate_formal_contract.py" \
        "${result}" --method "${method}" --n "${expected_n}" --quiet
}

gpu_used_mib() {
    nvidia-smi --id="${gpu}" --query-gpu=memory.used \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' '
}

wait_for_clean_gpu() {
    local context="$1" attempt used
    for attempt in $(seq 1 30); do
        used="$(gpu_used_mib)"
        if [[ "${used}" =~ ^[0-9]+$ ]] && (( used <= 128 )); then
            return 0
        fi
        sleep 1
    done
    echo "GPU${gpu} did not become idle for ${context} (${used:-unknown} MiB used)" >&2
    return 1
}

require_host_memory() {
    local config="$1" available_kib required_gib=24
    if grep -Eq '^offload_enabled:[[:space:]]*true[[:space:]]*$' "${config}"; then
        required_gib=64
    fi
    available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    if ! [[ "${available_kib}" =~ ^[0-9]+$ ]] || \
        (( available_kib < required_gib * 1024 * 1024 )); then
        echo "Insufficient host memory: need ${required_gib} GiB available for ${config}" >&2
        return 1
    fi
}

run_process() {
    local name="$1" config="$2" dataset="$3" limit="$4" search="$5"
    local n="$6" expected_rows="$7" replay="$8" warmup="$9"
    shift 9
    local output_dir="${result_root}/${name%%_*}"
    local log_path="${log_root}/${name}_${tag}.log"
    local samples_path="${log_root}/${name}_${tag}.gpu.csv"
    local peak_path="${log_root}/${name}_${tag}.peak.tsv"
    local result
    local method="relaytts"
    [[ "${name}" == *_vllm ]] && method="vllm"
    [[ "${name}" == *_fasttts ]] && method="fasttts"
    mkdir -p "${output_dir}"
    if [[ ! -f "${fasttts_root}/benchmarks/${config}" ]]; then
        echo "Missing benchmark config: ${config}" >&2
        return 2
    fi
    if [[ "${dry_run}" != "1" && ! -f "${dataset}" ]]; then
        echo "Missing frozen dataset: ${dataset}" >&2
        return 2
    fi
    if [[ -n "${replay}" && "${dry_run}" != "1" && ! -f "${replay}" ]]; then
        echo "Missing canonical replay: ${replay}" >&2
        return 2
    fi
    if [[ -n "${replay}" ]]; then
        echo "Formal runs forbid forced replay: ${name}" >&2
        return 2
    fi
    if [[ "${dry_run}" == "1" ]]; then
        echo "DRYRUN ${name} config=${config} rows=${expected_rows} warmup=${warmup}" >&2
        echo "${output_dir}/${name}.dryrun.jsonl"
        return
    fi
    local -a env_args=(
        "RELAYTTS_GPU=${gpu}"
        "RELAYTTS_N=${n}"
        "RELAYTTS_DATASET_PATH=${dataset}"
        "RELAYTTS_DATASET_LIMIT=${limit}"
        "RELAYTTS_SEARCH_APPROACH=${search}"
        "RELAYTTS_OUTPUT_DIR=${output_dir}"
        "RELAYTTS_BENCHMARK_NAME=${name}"
        "RELAYTTS_WARMUP=${warmup}"
        "RELAYTTS_WARMUP_N=16"
        "RELAYTTS_SEED=${seed}"
        RELAYTTS_OFFLOAD_PIN_MEMORY=0
        RELAYTTS_PIN_HOST_LAYERS=0
        KVCACHED_PAGE_PREALLOC_ENABLED=false
        ENABLE_KVCACHED=false
        KVCACHED_AUTOPATCH=0
        RELAYTTS_REQUIRE_BACKEND=v0
        VLLM_USE_V1=0
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    )
    env_args+=("$@")
    local config_path="${fasttts_root}/benchmarks/${config}"
    # Keep host-memory admission independent per GPU.  A global gate
    # made one GPU sit idle whenever another ran an offload baseline,
    # even though the workers use separate cards and the host has enough RAM for
    # the checked configurations.  The per-GPU gate still serializes admission
    # within one worker and preserves the available-memory guard, while allowing
    # the two shards to load models concurrently.
    local host_gate_fd host_gate_path="${result_root}/host_memory_gate_gpu${gpu}.lock"
    exec {host_gate_fd}>"${host_gate_path}"
    flock "${host_gate_fd}"
    # Check memory after acquiring the gate.  An offload point must not reject
    # itself based on RAM temporarily held by a point that is about to finish.
    require_host_memory "${config_path}"
    local manifest_tool="${fasttts_root}/benchmarks/analyze/ensure_run_manifest.py"
    ensure_manifest() {
        local candidate="$1"
        local -a command=(
            "${python_bin}" "${manifest_tool}" "${candidate}" "${config_path}"
            --run-tag "${tag}"
        )
        if [[ -n "${replay}" ]]; then
            command+=(--replay "${replay}")
        fi
        env "${env_args[@]}" "${command[@]}"
    }
    quarantine_mismatch() {
        local candidate="$1" suffix quarantine_dir manifest
        suffix="$(date +%s%N)"
        quarantine_dir="${result_root}/quarantine/config_mismatch"
        manifest="${candidate}.run.json"
        mkdir -p "${quarantine_dir}"
        echo "QUARANTINE config mismatch ${candidate}" >&2
        mv "${candidate}" "${quarantine_dir}/$(basename "${candidate}").${suffix}"
        if [[ -f "${manifest}" ]]; then
            mv "${manifest}" "${quarantine_dir}/$(basename "${manifest}").${suffix}"
        fi
    }
    quarantine_preflight_mismatch() {
        local candidate="$1" suffix quarantine_dir manifest
        suffix="$(date +%s%N)"
        quarantine_dir="${result_root}/quarantine/preflight_mismatch"
        manifest="${candidate}.run.json"
        mkdir -p "${quarantine_dir}"
        echo "QUARANTINE preflight row/contract mismatch ${candidate}" >&2
        mv "${candidate}" "${quarantine_dir}/$(basename "${candidate}").${suffix}"
        if [[ -f "${manifest}" ]]; then
            mv "${manifest}" "${quarantine_dir}/$(basename "${manifest}").${suffix}"
        fi
    }
    result="$(find_result "${output_dir}" "${name}" "${n}" "${search}")"
    # A preflight run intentionally uses a one-row dataset slice.  Do not let
    # a checkpoint produced with a larger slice satisfy the first request and
    # silently carry extra rows into the new one-row result.  Formal runs keep
    # their resumable partial checkpoints unchanged.
    if (( preflight_rows > 0 )) && [[ -n "${result}" && -f "${result}" ]]; then
        if ! result_complete "${result}" "${dataset}" "${expected_rows}" || \
            ! result_contract_valid "${result}" "${method}" "${n}"; then
            quarantine_preflight_mismatch "${result}"
            result=""
        fi
    fi
    if [[ -n "${result}" && -f "${result}" ]] && \
        result_complete "${result}" "${dataset}" "${expected_rows}" && \
        result_contract_valid "${result}" "${method}" "${n}"; then
        if ensure_manifest "${result}"; then
            echo "SKIP complete ${name}" >&2
            echo "${result}"
            return
        fi
        quarantine_mismatch "${result}"
        result=""
    fi
    if [[ -n "${result}" && -f "${result}" ]] && ! ensure_manifest "${result}"; then
        quarantine_mismatch "${result}"
        result=""
    fi
    echo "RUN ${name} on GPU${gpu}" >&2
    local monitor_pid="" benchmark_pid="" benchmark_pgid="" status=0 attempt
    local max_attempts="${RELAYTTS_CONFIG_MAX_ATTEMPTS:-2}"
    if ! [[ "${max_attempts}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid RELAYTTS_CONFIG_MAX_ATTEMPTS=${max_attempts}" >&2
        return 2
    fi
    stop_process_group() {
        local pid="$1" signal="$2" pgid="${3:-}"
        [[ "${pid}" =~ ^[0-9]+$ ]] || return 0
        if [[ -z "${pgid}" ]]; then
            pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"
        fi
        if [[ "${pgid}" =~ ^[0-9]+$ ]] && [[ "${pgid}" == "${pid}" ]]; then
            kill -"${signal}" -- "-${pgid}" 2>/dev/null || true
        elif kill -0 "${pid}" 2>/dev/null; then
            kill -"${signal}" "${pid}" 2>/dev/null || true
        fi
    }
    cleanup_run() {
        if [[ -n "${benchmark_pid}" ]]; then
            stop_process_group "${benchmark_pid}" INT "${benchmark_pgid}"
            for _ in $(seq 1 15); do
                kill -0 "${benchmark_pid}" 2>/dev/null || break
                sleep 1
            done
            stop_process_group "${benchmark_pid}" TERM "${benchmark_pgid}"
            for _ in $(seq 1 5); do
                kill -0 "${benchmark_pid}" 2>/dev/null || break
                sleep 1
            done
            stop_process_group "${benchmark_pid}" KILL "${benchmark_pgid}"
            wait "${benchmark_pid}" 2>/dev/null || true
        fi
        if [[ -n "${monitor_pid}" ]] && kill -0 "${monitor_pid}" 2>/dev/null; then
            kill "${monitor_pid}" 2>/dev/null || true
            wait "${monitor_pid}" 2>/dev/null || true
        fi
    }
    oom_failure() {
        local exit_status="$1"
        if [[ "${exit_status}" == 9 || "${exit_status}" == 137 ]]; then
            return 0
        fi
        grep -Eqi 'out of memory|oom-kill|exitcode=-9|worker exited with code -9|killed process' \
            "${log_path}" 2>/dev/null
    }
    trap 'cleanup_run; exit 130' INT TERM HUP
    trap cleanup_run EXIT
    : >"${log_path}"
    : >"${samples_path}"
    for attempt in $(seq 1 "${max_attempts}"); do
        wait_for_clean_gpu "${name} attempt ${attempt}"
        require_host_memory "${config_path}"
        echo "===== formal attempt ${attempt}/${max_attempts} =====" >>"${log_path}"
        nvidia-smi --id="${gpu}" \
            --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.current.graphics,clocks.current.memory \
            --format=csv,noheader,nounits --loop-ms=200 >>"${samples_path}" &
        monitor_pid=$!
        setsid env "${env_args[@]}" "${script_dir}/run_gpu.sh" \
            "${config}" "${replay}" "${tag}" >>"${log_path}" 2>&1 &
        benchmark_pid=$!
        benchmark_pgid="$(ps -o pgid= -p "${benchmark_pid}" 2>/dev/null | tr -d ' ')"
        if wait "${benchmark_pid}"; then
            status=0
        else
            status=$?
        fi
        finished_benchmark_pid="${benchmark_pid}"
        # A parent can exit while CUDA/vLLM descendants remain alive (notably
        # after SIGKILL). Reap the whole isolated process group before retrying
        # or moving to the next method/configuration.
        stop_process_group "${finished_benchmark_pid}" TERM "${benchmark_pgid}"
        stop_process_group "${finished_benchmark_pid}" KILL "${benchmark_pgid}"
        benchmark_pid=""
        benchmark_pgid=""
        kill "${monitor_pid}" 2>/dev/null || true
        wait "${monitor_pid}" 2>/dev/null || true
        monitor_pid=""
        if ! wait_for_clean_gpu "${name} cleanup"; then
            status=137
            break
        fi
        # A CUDA worker killed by the host OOM killer can leave driver-owned
        # pinned pages behind. Retrying would multiply the leak, so stop after
        # the process group has been reaped and require operator intervention.
        if oom_failure "${status}"; then
            echo "FATAL ${name}: OOM/SIGKILL detected; refusing automatic retry" >&2
            status=137
            break
        fi
        result="$(find_result "${output_dir}" "${name}" "${n}" "${search}")"
        if result_complete "${result}" "${dataset}" "${expected_rows}" && \
            result_contract_valid "${result}" "${method}" "${n}"; then
            status=0
            break
        fi
        if [[ -n "${result}" && -f "${result}" ]] && ! ensure_manifest "${result}"; then
            quarantine_mismatch "${result}"
            result=""
            status=1
        fi
        if [[ ${status} -eq 0 ]]; then
            status=1
        fi
        if (( attempt < max_attempts )); then
            echo "RETRY ${name} after attempt ${attempt}/${max_attempts}; checkpoint preserved" >&2
            sleep 2
        fi
    done
    trap - EXIT INT TERM HUP
    awk -F, '
        BEGIN { peak_mem=0; peak_util=0; peak_power=0; peak_temp=0;
                min_graphics=100000; max_graphics=0; min_memory=100000; max_memory=0 }
        { mem=$2+0; util=$3+0; power=$4+0; temp=$5+0;
          graphics=$6+0; memory=$7+0;
          if (mem > peak_mem) peak_mem=mem;
          if (util > peak_util) peak_util=util;
          if (power > peak_power) peak_power=power;
          if (temp > peak_temp) peak_temp=temp;
          if (graphics > 0 && graphics < min_graphics) min_graphics=graphics;
          if (graphics > max_graphics) max_graphics=graphics;
          if (memory > 0 && memory < min_memory) min_memory=memory;
          if (memory > max_memory) max_memory=memory }
        END { printf "peak_memory_mib\t%d\npeak_gpu_util_pct\t%d\npeak_power_w\t%.2f\npeak_temperature_c\t%d\nmin_graphics_clock_mhz\t%d\nmax_graphics_clock_mhz\t%d\nmin_memory_clock_mhz\t%d\nmax_memory_clock_mhz\t%d\n",
              peak_mem, peak_util, peak_power, peak_temp,
              min_graphics == 100000 ? 0 : min_graphics, max_graphics,
              min_memory == 100000 ? 0 : min_memory, max_memory }
    ' "${samples_path}" >"${peak_path}"
    if [[ ${status} -ne 0 ]]; then
        echo "FAILED ${name}; see ${log_path}" >&2
        return "${status}"
    fi
    result="$(find_result "${output_dir}" "${name}" "${n}" "${search}")"
    if ! result_complete "${result}" "${dataset}" "${expected_rows}"; then
        echo "Incomplete result for ${name}; see ${log_path}" >&2
        return 1
    fi
    if ! result_contract_valid "${result}" "${method}" "${n}"; then
        echo "Invalid V0/SBE/online contract for ${name}; see ${log_path}" >&2
        return 1
    fi
    if ! ensure_manifest "${result}"; then
        quarantine_mismatch "${result}"
        echo "Manifest mismatch after ${name}" >&2
        return 1
    fi
    echo "${result}"
}

run_public_point() {
    local experiment="$1" combination="$2" dataset_key="$3" dataset="$4"
    local limit="$5" rows="$6" search="$7" n="$8"
    local prefix="${experiment}_${combination}_${dataset_key}_${search}_n${n}"
    local formal_vllm formal_fasttts relaytts relay_config
    local -a allocator_env=()
    if ! begin_point "${prefix}"; then
        return
    fi
    if [[ "${combination}" == g3_v7 ]]; then
        allocator_env=(
            PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
            RELAYTTS_OFFLOAD_PIN_MEMORY=0
        )
    elif [[ "${combination}" == g7_v7 ]]; then
        # The baseline uses vLLM sleep mode, whose CUDA memory pool is not
        # compatible with PyTorch expandable segments.
        allocator_env=(
            PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
            RELAYTTS_OFFLOAD_PIN_MEMORY=0
        )
    fi
    if ! formal_vllm="$(run_process "${prefix}_vllm" "$(config_for "${combination}" vllm)" \
        "${dataset}" "${limit}" "${search}" "${n}" "${rows}" "" 1 \
        "${allocator_env[@]}")"; then
        echo "POINT_FAILED ${prefix}_vllm; preserving checkpoint and continuing" >&2
        end_point
        return 1
    fi
    if ! formal_fasttts="$(run_process "${prefix}_fasttts" "$(config_for "${combination}" fasttts)" \
        "${dataset}" "${limit}" "${search}" "${n}" "${rows}" "" 1 \
        "${allocator_env[@]}")"; then
        echo "POINT_FAILED ${prefix}_fasttts; preserving checkpoint and continuing" >&2
        end_point
        return 1
    fi
    local -a relay_env=("${allocator_env[@]}")
    # The long Math-500 n=512 point needs the measured 4K activation tier.
    if [[ "${n}" == 512 && "${combination}" == g1.5_v7 && "${dataset_key}" == math500_60 ]]; then
        relay_env+=(RELAYTTS_PACK_TOKEN_LIMIT=4096)
    fi
    # High-n runs need the larger measured envelope.  The previous
    # 18/22 GiB + 4K settings left too little room for verifier residency and
    # reduced RelayTTS to near-baseline end-to-end latency.  The 24 GiB + 8K
    # envelope was exercised successfully in the pressure qualification and
    # keeps the planner online/dynamic while allowing more resident layers.
    if [[ "${combination}" == g3_v7 && "${n}" == 512 ]]; then
        relay_env+=(RELAYTTS_MEMORY_CAP_GIB=24 RELAYTTS_PACK_TOKEN_LIMIT=8192)
        echo "PRESSURE_ENVELOPE ${prefix}_relaytts cap=24GiB pack=8192" >&2
    elif [[ "${combination}" == g7_v7 && ( "${n}" == 256 || "${n}" == 512 ) ]]; then
        relay_env+=(RELAYTTS_MEMORY_CAP_GIB=24 RELAYTTS_PACK_TOKEN_LIMIT=8192)
        echo "PRESSURE_ENVELOPE ${prefix}_relaytts cap=24GiB pack=8192" >&2
    fi
    relay_config="$(config_for "${combination}" relaytts)"
    # Use the measured 1.5B+7B activation-bound point while preserving the
    # same models, search settings, seed, and V0/SBE contract.
    if [[ "${combination}" == g1.5_v7 && "${search}" == beam_search && "${n}" == 64 ]]; then
        relay_config="configs/relaytts/matrix_g1.5_v7_relaytts_n64_seq128.yaml"
    fi
    if ! relaytts="$(run_process "${prefix}_relaytts" "${relay_config}" \
        "${dataset}" "${limit}" "${search}" "${n}" "${rows}" "" 1 \
        "${relay_env[@]}")"; then
        echo "POINT_FAILED ${prefix}_relaytts; preserving checkpoint and continuing" >&2
        end_point
        return 1
    fi
    end_point
}

run_public_point_continue() {
    if run_public_point "$@"; then
        return 0
    fi
    point_failures=$((point_failures + 1))
    echo "POINT_FAILED $1 $2 $3 $7 n=$8; continuing with remaining points" >&2
    return 0
}

record_auxiliary_failure() {
    point_failures=$((point_failures + 1))
}

run_experiment_1() {
    local -a datasets=(
        "aime2026|${RELAYTTS_WORKLOAD_ROOT}/aime_2026.parquet|-1|30"
        "amc2025|${RELAYTTS_WORKLOAD_ROOT}/amc12_2025.parquet|-1|50"
        "math500_60|${RELAYTTS_WORKLOAD_ROOT}/math500_60.parquet|-1|60"
    )
    local item key path limit rows search n
    for item in "${datasets[@]}"; do
        IFS='|' read -r key path limit rows <<<"${item}"
        if (( preflight_rows > 0 )); then limit="${preflight_rows}"; rows="${preflight_rows}"; fi
        for search in beam_search dvts; do
            for n in 16 32 64 128 256 512; do
                run_public_point_continue exp1 g1.5_v7 "${key}" "${path}" "${limit}" "${rows}" "${search}" "${n}"
            done
        done
    done
}

run_experiment_2() {
    local -a datasets=(
        "aime2026|${RELAYTTS_WORKLOAD_ROOT}/aime_2026.parquet|-1|30"
        "amc2025|${RELAYTTS_WORKLOAD_ROOT}/amc12_2025.parquet|-1|50"
    )
    local combination item key path limit rows n
    local -a n_values
    for combination in g1.5_v1.5 g3_v7 g7_v7; do
        if [[ "${combination}" == g3_v7 || "${combination}" == g7_v7 ]]; then
            # The 3B/7B verifier combinations are already memory-heavy.  The
            # The larger model combinations stop at n=128 to stay within the
            # measured memory envelope.
            n_values=(16 32 64 128)
        else
            n_values=(16 32 64 128 256 512)
        fi
        for item in "${datasets[@]}"; do
            IFS='|' read -r key path limit rows <<<"${item}"
            if (( preflight_rows > 0 )); then limit="${preflight_rows}"; rows="${preflight_rows}"; fi
            for n in "${n_values[@]}"; do
                run_public_point_continue exp2 "${combination}" "${key}" "${path}" "${limit}" "${rows}" beam_search "${n}"
            done
        done
    done
}

run_experiment_3() {
    local -a datasets=(
        "aime2026|${RELAYTTS_WORKLOAD_ROOT}/aime_2026.parquet|30"
        "amc2025|${RELAYTTS_WORKLOAD_ROOT}/amc12_2025.parquet|50"
    )
    local item key path limit rows n prefix full candidate variant variant_name
    for item in "${datasets[@]}"; do
        IFS='|' read -r key path rows <<<"${item}"
        limit=-1
        if (( preflight_rows > 0 )); then
            # Keep the preflight sample size consistent with the row contract.
            # Previously only the expected row count changed, while the
            # benchmark consumes the complete workload outside preflight mode.
            limit="${preflight_rows}"
            rows="${preflight_rows}"
        fi
        for n in 16 64 256; do
            prefix="exp3_g1.5_v7_${key}_beam_n${n}"
            if ! begin_point "${prefix}"; then
                continue
            fi
            if ! full="$(run_process "${prefix}_full" "$(config_for g1.5_v7 relaytts)" \
                "${path}" "${limit}" beam_search "${n}" "${rows}" "" 1 \
                RELAYTTS_VARIANT=full RELAYTTS_MEMORY_CAP_GIB=21 RELAYTTS_PACK_TOKEN_LIMIT=32768)"; then
                record_auxiliary_failure
                echo "POINT_FAILED ${prefix}_full; preserving checkpoint and continuing" >&2
                full=""
            fi
            for variant in no_parent_group no_overlap; do
                variant_name="${variant#no_}"
                if ! candidate="$(run_process "${prefix}_without_${variant_name}" "$(config_for g1.5_v7 relaytts)" \
                    "${path}" "${limit}" beam_search "${n}" "${rows}" "" 1 \
                    "RELAYTTS_VARIANT=${variant}" RELAYTTS_MEMORY_CAP_GIB=21 RELAYTTS_PACK_TOKEN_LIMIT=32768)"; then
                    record_auxiliary_failure
                    echo "POINT_FAILED ${prefix}_without_${variant_name}; preserving checkpoint and continuing" >&2
                    candidate=""
                fi
            done
            end_point
        done
    done
}

run_experiment_4() {
    local -a datasets=(
        "aime2026|${RELAYTTS_WORKLOAD_ROOT}/aime_2026.parquet|30"
        "amc2025|${RELAYTTS_WORKLOAD_ROOT}/amc12_2025.parquet|50"
    )
    local item key path limit rows prefix baseline candidate cap pack label
    for item in "${datasets[@]}"; do
        IFS='|' read -r key path rows <<<"${item}"
        limit=-1
        if (( preflight_rows > 0 )); then
            # Match the requested preflight row count on the actual benchmark
            # input, not just in post-run validation.
            limit="${preflight_rows}"
            rows="${preflight_rows}"
        fi
        prefix="exp4_g1.5_v7_${key}_beam_n256"
        if ! begin_point "${prefix}"; then
            continue
        fi
        if ! baseline="$(run_process "${prefix}_cap24_pack32k" "$(config_for g1.5_v7 relaytts)" \
            "${path}" "${limit}" beam_search 256 "${rows}" "" 1 \
            RELAYTTS_VARIANT=full RELAYTTS_MEMORY_CAP_GIB=24 RELAYTTS_PACK_TOKEN_LIMIT=32768)"; then
            record_auxiliary_failure
            echo "POINT_FAILED ${prefix}_cap24_pack32k; preserving checkpoint and continuing" >&2
            baseline=""
        fi
        for cap in 18 21; do
            if ! candidate="$(run_process "${prefix}_cap${cap}_pack32k" "$(config_for g1.5_v7 relaytts)" \
                "${path}" "${limit}" beam_search 256 "${rows}" "" 1 \
                RELAYTTS_VARIANT=full "RELAYTTS_MEMORY_CAP_GIB=${cap}" RELAYTTS_PACK_TOKEN_LIMIT=32768)"; then
                record_auxiliary_failure
                echo "POINT_FAILED ${prefix}_cap${cap}_pack32k; preserving checkpoint and continuing" >&2
                candidate=""
            fi
        done
        for pack in 8192 16384 40960; do
            label="$((pack / 1024))k"
            if ! candidate="$(run_process "${prefix}_cap24_pack${label}" "$(config_for g1.5_v7 relaytts)" \
                "${path}" "${limit}" beam_search 256 "${rows}" "" 1 \
                RELAYTTS_VARIANT=full RELAYTTS_MEMORY_CAP_GIB=24 "RELAYTTS_PACK_TOKEN_LIMIT=${pack}")"; then
                record_auxiliary_failure
                echo "POINT_FAILED ${prefix}_cap24_pack${label}; preserving checkpoint and continuing" >&2
                candidate=""
            fi
        done
        end_point
    done
}

run_experiment_5() {
    local -a datasets=(
        "aime2026|${RELAYTTS_WORKLOAD_ROOT}/aime_2026.parquet|30"
        "amc2025|${RELAYTTS_WORKLOAD_ROOT}/amc12_2025.parquet|50"
    )
    local item key path rows prefix online candidate pack
    for item in "${datasets[@]}"; do
        IFS='|' read -r key path rows <<<"${item}"
        prefix="exp5_g1.5_v7_${key}_dvts_n256"
        if ! begin_point "${prefix}"; then
            continue
        fi
        if ! online="$(run_process "${prefix}_online" "$(config_for g1.5_v7 relaytts)" \
            "${path}" -1 dvts 256 "${rows}" "" 1 RELAYTTS_VARIANT=full)"
        then
            record_auxiliary_failure
            echo "POINT_FAILED ${prefix}_online; preserving checkpoint and continuing" >&2
            online=""
        fi
        if ! candidate="$(run_process "${prefix}_freeze_round0" "$(config_for g1.5_v7 relaytts)" \
            "${path}" -1 dvts 256 "${rows}" "" 1 RELAYTTS_VARIANT=freeze_round0)"
        then
            record_auxiliary_failure
            echo "POINT_FAILED ${prefix}_freeze_round0; preserving checkpoint and continuing" >&2
            candidate=""
        fi
        for pack in 8192 16384 32768 40960; do
            if ! candidate="$(run_process "${prefix}_online_pack${pack}" "$(config_for g1.5_v7 relaytts)" \
                "${path}" -1 dvts 256 "${rows}" "" 1 RELAYTTS_VARIANT=full \
                "RELAYTTS_PACK_TOKEN_LIMIT=${pack}")"; then
                record_auxiliary_failure
                echo "POINT_FAILED ${prefix}_online_pack${pack}; preserving checkpoint and continuing" >&2
                candidate=""
            fi
        done
        end_point
    done
}

run_selected_experiment() {
    case "${1:-all}" in
        1|exp1) run_experiment_1 ;;
        2|exp2) run_experiment_2 ;;
        3|exp3) run_experiment_3 ;;
        4|exp4) run_experiment_4 ;;
        5|exp5) run_experiment_5 ;;
        all)
            run_experiment_1
            run_experiment_2
            run_experiment_3
            run_experiment_4
            run_experiment_5
            ;;
        *) echo "Usage: $0 {1|2|3|4|5|all}" >&2; exit 2 ;;
    esac
}

for seed in ${seeds}; do
    tag="${tag_prefix}${seed}"
    export RELAYTTS_SEED="${seed}"
    echo "Running seed ${seed}" >&2
    run_selected_experiment "${1:-all}"
done

if (( point_failures > 0 )); then
    echo "Formal run completed with ${point_failures} failed point/variant(s); checkpoints were preserved" >&2
    exit 1
fi
