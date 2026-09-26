import argparse
import copy
import hashlib
import json
import logging
import os
import random
import re
import time
from pathlib import Path
import yaml

from tqdm import tqdm

from relaytts.fasttts import FastTTS
from benchmark_config import build_benchmark_config_from_yaml
from dataset_utils import load_dataset_for_benchmarking
from relaytts.replay import FORCED_REPLAY_TRACE_ENV

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _expand_environment(value):
    """Expand repository-local path variables in YAML values."""
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    return value


def _seed_runtime(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def _apply_seed(config_dict: dict, seed: int | None) -> dict:
    if seed is None:
        return config_dict
    overridden = dict(config_dict)
    for key in ("generator_model", "verifier_model"):
        model = dict(overridden.get(key) or {})
        model["seed"] = seed
        overridden[key] = model
    return overridden


def write_jsonl_atomic(output_file: Path, results: list[dict]) -> None:
    """Commit a checkpoint without exposing a partially rewritten JSONL."""
    temporary = output_file.with_name(
        f".{output_file.name}.tmp.{os.getpid()}"
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(result) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output_file)
    finally:
        temporary.unlink(missing_ok=True)


def build_warmup_search_config(search_config, warmup_n: int | None):
    if warmup_n is None:
        return search_config
    if warmup_n <= 0:
        raise ValueError("warmup n must be positive")
    warmup_config = copy.deepcopy(search_config)
    warmup_config.n = min(int(warmup_n), int(search_config.n))
    return warmup_config


def checkpoint_row_is_usable(result: object, config) -> bool:
    """Return whether a checkpoint row is safe to skip on resume.

    A row can have a valid request ID and still contain a truncated search or
    an artifact produced by a different backend. Such rows must be rerun;
    otherwise the benchmark would keep skipping them forever while the final
    contract validator rejects the output.
    """
    if not isinstance(result, dict) or "id" not in result:
        return False
    solutions = result.get("solutions")
    if not isinstance(solutions, dict):
        return False
    expected_n = int(config.search_config.n)
    contract = solutions.get("search_contract")
    if not isinstance(contract, dict):
        return False
    if (
        contract.get("complete") is not True
        or contract.get("requested_n") != expected_n
        or contract.get("returned_n") != expected_n
        or not isinstance(contract.get("completed_n"), int)
        or contract["completed_n"] < expected_n
        or not isinstance(contract.get("rounds"), int)
        or contract["rounds"] <= 0
        or not isinstance(solutions.get("round_metrics"), list)
        or contract["rounds"] != len(solutions["round_metrics"])
        or contract.get("generated_tokens") != solutions.get("total_num_tokens")
    ):
        return False
    for field in (
        "completions",
        "completion_tokens",
        "effective_num_tokens",
        "scores",
        "completion_time",
    ):
        value = solutions.get(field)
        if not isinstance(value, list) or len(value) != 1:
            return False
        if not isinstance(value[0], list) or len(value[0]) != expected_n:
            return False

    runtime = result.get("runtime_contract")
    if not isinstance(runtime, dict):
        return False
    generator = runtime.get("generator")
    verifier = runtime.get("verifier")
    if not isinstance(generator, dict) or not isinstance(verifier, dict):
        return False
    expects_sbe = bool(config.fasttts_config.spec_beam_extension)
    if generator.get("backend") != "v0" or bool(generator.get("sbe_enabled")) != expects_sbe:
        return False
    expects_relay = bool(
        config.fasttts_config.verifier_vllm_config.get("relaytts_planner_profile")
    )
    expected_verifier_backend = "relaytts_parent_kv" if expects_relay else "verifier_v0"
    if verifier.get("backend") != expected_verifier_backend:
        return False
    if expects_relay and verifier.get("relaytts_executor") != "parent_kv":
        return False
    if bool(runtime.get("spec_beam_extension_requested")) != expects_sbe:
        return False
    if bool(runtime.get("relaytts_online_planner")) != expects_relay:
        return False
    return True


def validate_backend_contract(config_dict: dict) -> None:
    """Reject formal V0 configurations that silently request V1 controls."""
    if os.getenv("RELAYTTS_REQUIRE_BACKEND") != "v0":
        return
    generator = config_dict.get("generator_model", {})
    verifier = config_dict.get("verifier_model", {})
    forbidden_generator = {
        "relaytts_initial_kv_limit_bytes",
        "relaytts_kv_limit_schedule_bytes",
    }
    found_generator = sorted(forbidden_generator & generator.keys())
    if found_generator:
        raise ValueError(
            "V0 formal runs cannot use elastic V1 KV controls: "
            f"{found_generator}"
        )
    if verifier.get("relaytts_mode") == "relay":
        if "relaytts_resident_schedule" in verifier:
            raise ValueError(
                "formal RelayTTS must use online residency, not a layer schedule"
            )
        if not verifier.get("relaytts_planner_profile"):
            raise ValueError("formal RelayTTS requires an online planner profile")
        if verifier.get("relaytts_monotonic_residency"):
            raise ValueError(
                "online planner owns request-level monotonicity; adapter-level "
                "monotonicity would suppress new-request residency restoration"
            )

def apply_config_overrides(
    config_dict: dict,
    *,
    n: int | None = None,
    dataset_path: str | None = None,
    dataset_limit: int | None = None,
    search_approach: str | None = None,
    output_dir: str | None = None,
    benchmark_name: str | None = None,
    warmup: bool | None = None,
    relaytts_variant: str | None = None,
    memory_cap_gib: int | None = None,
    pack_token_limit: int | None = None,
    static_resident_layers: int | None = None,
) -> dict:
    """Apply explicit, validated matrix overrides."""
    overridden = dict(config_dict)
    if benchmark_name is not None:
        if re.fullmatch(r"[A-Za-z0-9._-]+", benchmark_name) is None:
            raise ValueError("benchmark name contains unsupported characters")
        overridden["name"] = benchmark_name
    if output_dir is not None:
        overridden["output_dir"] = output_dir
    if warmup is not None:
        overridden["warmup"] = bool(warmup)
    if dataset_path is not None or dataset_limit is not None:
        dataset = dict(config_dict["dataset"])
        if dataset_path is not None:
            dataset["name"] = dataset_path
        if dataset_limit is not None:
            if dataset_limit == -1:
                dataset.pop("limit", None)
            elif dataset_limit <= 0:
                raise ValueError("dataset limit must be positive or -1")
            else:
                dataset["limit"] = dataset_limit
        overridden["dataset"] = dataset
    if n is not None or search_approach is not None:
        search = dict(config_dict["search_config"])
        overridden["search_config"] = search
    if n is not None:
        if n <= 0:
            raise ValueError("n must be positive")
        search["n"] = n
    if search_approach is not None:
        search_shapes = {
            "beam_search": (8, 128),
            "dvts": (2, 1024),
        }
        if search_approach not in search_shapes:
            raise ValueError(f"unsupported search approach: {search_approach}")
        iterations, max_tokens = search_shapes[search_approach]
        search["approach"] = search_approach
        search["num_iterations"] = iterations
        search["max_tokens"] = max_tokens
        generator = dict(config_dict["generator_model"])
        if "relaytts_step_token_tiers" in generator:
            generator["relaytts_step_token_tiers"] = (
                [128] * 8 if search_approach == "beam_search" else [128, 1024]
            )
        overridden["generator_model"] = generator
    if any(value is not None for value in (
        relaytts_variant, memory_cap_gib, pack_token_limit,
        static_resident_layers,
    )):
        verifier = dict(config_dict["verifier_model"])
        if verifier.get("relaytts_mode") != "relay":
            raise ValueError("RelayTTS overrides require relay mode")
        overridden["verifier_model"] = verifier
        variants = {
            "full": {},
            "freeze_round0": {"relaytts_freeze_round0_plan": True},
            "no_parent_group": {"relaytts_parent_group_packing": False},
            "no_overlap": {"relaytts_copy_compute_overlap": False},
        }
        if relaytts_variant is not None:
            if relaytts_variant not in variants:
                raise ValueError(
                    f"unsupported RelayTTS variant: {relaytts_variant}"
                )
            verifier.update(variants[relaytts_variant])
        if memory_cap_gib is not None:
            if memory_cap_gib <= 0:
                raise ValueError("memory cap GiB must be positive")
            verifier["relaytts_gpu_memory_cap_bytes"] = (
                int(memory_cap_gib) * 1024**3
            )
        if pack_token_limit is not None:
            if pack_token_limit <= 0:
                raise ValueError("pack token limit must be positive")
            pack_token_limit = int(pack_token_limit)
            verifier["relaytts_planner_pack_token_tiers"] = [
                pack_token_limit
            ]
            if "relaytts_pack_schedule" in verifier:
                verifier["relaytts_pack_schedule"] = [
                    min(int(value), pack_token_limit)
                    for value in verifier["relaytts_pack_schedule"]
                ]
            verifier["max_num_batched_tokens"] = pack_token_limit
        if static_resident_layers is not None:
            profile_path = verifier.get("relaytts_planner_profile")
            if profile_path is None:
                raise ValueError("static residency requires a planner profile")
            profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
            num_layers = int(profile["verifier"]["num_layers"])
            if not 0 <= static_resident_layers <= num_layers:
                raise ValueError("static resident layers are out of range")
            static_pack = int(pack_token_limit or 32768)
            token_tiers = profile["verifier"]["token_tiers"]
            if str(static_pack) not in token_tiers:
                raise ValueError(
                    f"planner profile has no {static_pack}-token tier"
                )
            memory = profile["memory"]
            usable = (
                min(
                    int(memory_cap_gib) * 1024**3,
                    int(memory["gpu_bytes"]),
                ) - int(memory["guard_bytes"])
                if memory_cap_gib is not None
                else int(memory["gpu_bytes"]) - int(memory["guard_bytes"])
            )
            fixed = sum(int(memory[key]) for key in (
                "generator_weight_bytes",
                "verifier_fixed_bytes",
                "verifier_kv_bytes",
                "runtime_bytes",
                "staging_bytes",
            ))
            activation = int(
                token_tiers[str(static_pack)]["activation_bytes"]
            )
            resident_bytes = static_resident_layers * int(
                profile["verifier"]["weight_bytes_per_layer"]
            )
            kv_bytes = usable - fixed - activation - resident_bytes
            if kv_bytes <= 0:
                raise ValueError("static residency leaves no generator KV")
            iterations = int(overridden["search_config"]["num_iterations"])
            generator = dict(config_dict["generator_model"])
            generator["relaytts_initial_kv_limit_bytes"] = kv_bytes
            generator["relaytts_kv_limit_schedule_bytes"] = [
                kv_bytes
            ] * iterations
            overridden["generator_model"] = generator
            verifier["resident_prefix_layers"] = static_resident_layers
            verifier["relaytts_resident_schedule"] = [
                static_resident_layers
            ] * iterations
            verifier["relaytts_pack_schedule"] = [static_pack] * iterations
            verifier["max_num_batched_tokens"] = static_pack
            verifier.pop("relaytts_planner_profile", None)
    return overridden


def run_benchmark_from_config(
    config_path: str,
    run_tag: str | None = None,
    *,
    n: int | None = None,
    dataset_path: str | None = None,
    dataset_limit: int | None = None,
    search_approach: str | None = None,
    output_dir: str | None = None,
    benchmark_name: str | None = None,
    warmup: bool | None = None,
    warmup_n: int | None = None,
    relaytts_variant: str | None = None,
    memory_cap_gib: int | None = None,
    pack_token_limit: int | None = None,
    static_resident_layers: int | None = None,
):
    """
    Runs one or more benchmarks as specified in a YAML config file.
    """
    os.environ.setdefault(
        "RELAYTTS_REPO_ROOT", str(Path(__file__).resolve().parents[1])
    )
    os.environ.setdefault(
        "RELAYTTS_MODEL_ROOT",
        str(Path(os.environ["RELAYTTS_REPO_ROOT"]) / "models"),
    )
    os.environ.setdefault(
        "RELAYTTS_WORKLOAD_ROOT",
        str(Path(os.environ["RELAYTTS_REPO_ROOT"]) / "workloads"),
    )
    seed_env = os.getenv("RELAYTTS_SEED")
    seed = None
    if seed_env is not None:
        try:
            seed = int(seed_env)
        except ValueError as error:
            raise ValueError("RELAYTTS_SEED must be an integer") from error
        if seed < 0:
            raise ValueError("RELAYTTS_SEED must be non-negative")
    _seed_runtime(seed)
    with open(config_path, 'r', encoding="utf-8") as f:
        yaml_obj = _expand_environment(yaml.safe_load(f))

    # Support either a single config or a list of configs
    configs = yaml_obj if isinstance(yaml_obj, list) else [yaml_obj]

    for config_dict in configs:
        config_dict = _apply_seed(config_dict, seed)
        config_dict = apply_config_overrides(
            config_dict,
            n=n,
            dataset_path=dataset_path,
            dataset_limit=dataset_limit,
            search_approach=search_approach,
            output_dir=output_dir,
            benchmark_name=benchmark_name,
            warmup=warmup,
            relaytts_variant=relaytts_variant,
            memory_cap_gib=memory_cap_gib,
            pack_token_limit=pack_token_limit,
            static_resident_layers=static_resident_layers,
        )
        validate_backend_contract(config_dict)
        config = build_benchmark_config_from_yaml(config_dict)
        logger.info(f"Starting benchmark: {config.name}")
        logger.info(f"  Dataset: {config.dataset_name}")
        if config.dataset_subset:
            logger.info(f"  Subset: {config.dataset_subset}")
        if config.prompt_field or config.answer_field:
            logger.info(f"  Custom fields -> prompt: {config.prompt_field}, answer: {config.answer_field}")
        logger.info(f"  Beam width: {config.search_config.beam_width}")
        logger.info(f"  N: {config.search_config.n}")
        logger.info(f"  Iterations: {config.search_config.num_iterations}")
        logger.info(f"  Spec diff: {config.enable_spec_diff}")
        logger.info(f"  Offload enabled: {config.offload_enabled}")
        logger.info(f"  Prefix aware scheduling: {config.enable_prefix_aware_scheduling}")

        # --- Load Dataset ---
        problems = load_dataset_for_benchmarking(
            dataset_name=config.dataset_name,
            split=config.dataset_split,
            limit=config.limit,
            prompt_field=config.prompt_field,
            answer_field=config.answer_field,
            subset=config.dataset_subset,
        )
        if not problems:
            logger.error("No problems loaded. Exiting.")
            continue

        # --- Initialize FastTTS ---
        logger.info("Initializing FastTTS...")
        fast_tts = FastTTS(config.fasttts_config)

        try:
            fast_tts.initialize()
            runtime_contract = fast_tts.runtime_contract()
            logger.info("Runtime contract: %s", runtime_contract)
            if config.warmup:
                logger.info("Running one untimed warmup request")
                warmup_search = build_warmup_search_config(
                    config.search_config, warmup_n
                )
                replay_path = os.environ.pop(FORCED_REPLAY_TRACE_ENV, None)
                try:
                    fast_tts.search(
                        problems=[problems[0]["prompt"]],
                        search_config=warmup_search,
                    )
                finally:
                    if replay_path is not None:
                        os.environ[FORCED_REPLAY_TRACE_ENV] = replay_path
                reset_result = fast_tts.reset_after_warmup()
                logger.info("Warmup state reset: %s", reset_result)
            # --- Run Inference ---
            output_dir = Path(config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            config_suffix = f"_bw{config.search_config.beam_width}_n{config.search_config.n}_iter{config.search_config.num_iterations}"
            if config.enable_spec_diff:
                config_suffix += "_specdiff"
            if config.offload_enabled:
                config_suffix += "_offload"
            if run_tag:
                if re.fullmatch(r"[A-Za-z0-9._-]+", run_tag) is None:
                    raise ValueError(
                        "run tag may contain only letters, digits, '.', '_', and '-'"
                    )
                hashed_tag = hashlib.sha256(
                    run_tag.encode("utf-8")
                ).hexdigest()[:12]
                config_suffix += f"_run-{hashed_tag}"
            output_file = output_dir / f"{config.name}{config_suffix}_results.jsonl"
            existing_ids = set()
            existing_results = []
            if output_file.exists():
                logger.info(f"Output file {output_file} already exists. Loading existing results...")
                with open(output_file, "r") as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            if checkpoint_row_is_usable(data, config):
                                existing_ids.add(data["id"])
                                existing_results.append(data)
                            elif isinstance(data, dict) and "id" in data:
                                logger.warning(
                                    "Ignoring unusable checkpoint row %s; rerunning it",
                                    data["id"],
                                )
                        except Exception as e:
                            logger.warning(f"Skipping invalid line in output file: {e}")

            logger.info(f"Running inference on {len(problems)} problems...")
            logger.info(f"Results will be saved to: {output_file}")
            start_time = time.time()
            new_results = []
            for problem in tqdm(problems, desc=f"Benchmarking {config.name}"):
                qid = problem["id"]
                if qid in existing_ids:
                    logger.info(f"Skipping problem {qid} - already processed")
                    continue
                request_start_ns = time.perf_counter_ns()
                all_solutions = fast_tts.search(
                    problems=[problem["prompt"]],
                    search_config=config.search_config
                )
                # Save with question id
                result = {"id": qid, "prompt": problem["prompt"], "reference_answer": problem.get("reference_answer"), "solutions": all_solutions}
                result["runtime_contract"] = runtime_contract
                result["wall_clock_s"] = (
                    time.perf_counter_ns() - request_start_ns
                ) / 1_000_000_000
                new_results.append(result)
                existing_ids.add(qid)
                
                # Write results incrementally to avoid losing progress if process is killed
                all_results = existing_results + new_results
                all_results.sort(key=lambda x: str(x["id"]))
                write_jsonl_atomic(output_file, all_results)
            end_time = time.time()
            total_time = end_time - start_time
            logger.info("--- Benchmark Summary ---")
            logger.info(f"Dataset: {config.dataset_name}")
            logger.info(f"Problems attempted: {len(problems)}")
            logger.info(f"Total time: {total_time:.2f}s")
            logger.info(f"Average time per problem: {total_time/len(problems):.2f}s")
            logger.info(f"Results saved to: {output_file}")
            logger.info("-------------------------")
        except Exception as e:
            logger.error(f"Error running benchmark: {e}")
            raise e
        finally:
            fast_tts.shutdown()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path")
    parser.add_argument("--run-tag")
    parser.add_argument("--n", type=int)
    parser.add_argument("--dataset-path")
    parser.add_argument("--dataset-limit", type=int)
    parser.add_argument(
        "--search-approach", choices=("beam_search", "dvts")
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--benchmark-name")
    parser.add_argument(
        "--warmup", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--warmup-n", type=int)
    parser.add_argument(
        "--relaytts-variant",
        choices=("full", "freeze_round0", "no_parent_group", "no_overlap"),
    )
    parser.add_argument("--memory-cap-gib", type=int)
    parser.add_argument("--pack-token-limit", type=int)
    parser.add_argument("--static-resident-layers", type=int)
    args = parser.parse_args()
    run_benchmark_from_config(
        args.config_path,
        run_tag=args.run_tag,
        n=args.n,
        dataset_path=args.dataset_path,
        dataset_limit=args.dataset_limit,
        search_approach=args.search_approach,
        output_dir=args.output_dir,
        benchmark_name=args.benchmark_name,
        warmup=args.warmup,
        warmup_n=args.warmup_n,
        relaytts_variant=args.relaytts_variant,
        memory_cap_gib=args.memory_cap_gib,
        pack_token_limit=args.pack_token_limit,
        static_resident_layers=args.static_resident_layers,
    )
