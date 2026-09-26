from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _nested_rows(value: Any, *, field: str, row_index: int, errors: list[str]) -> list[Any] | None:
    """Return the one-request inner list used by all search outputs."""
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], list):
        errors.append(f"row {row_index}: {field} must be a one-request list")
        return None
    return value[0]


def _finite_nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and value >= 0


def validate(path: Path, method: str, expected_n: int | None = None) -> list[str]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as error:
        return [f"cannot read result: {error}"]
    errors: list[str] = []
    expects_sbe = method != "vllm"
    expects_online_planner = method == "relaytts"
    sbe_boundaries = 0
    online_decisions = 0
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"row {row_index}: result is not an object")
            continue
        contract = row.get("runtime_contract", {})
        if not isinstance(contract, dict):
            errors.append(f"row {row_index}: runtime_contract is not an object")
            contract = {}
        generator = contract.get("generator", {})
        if not isinstance(generator, dict):
            errors.append(f"row {row_index}: generator runtime contract is not an object")
            generator = {}
        if generator.get("backend") != "v0":
            errors.append(f"row {row_index}: generator backend is not v0")
        verifier = contract.get("verifier", {})
        if not isinstance(verifier, dict):
            errors.append(f"row {row_index}: verifier runtime contract is not an object")
            verifier = {}
        expected_verifier_backend = (
            "relaytts_parent_kv" if method == "relaytts" else "verifier_v0"
        )
        if verifier.get("backend") != expected_verifier_backend:
            errors.append(
                f"row {row_index}: verifier backend is "
                f"{verifier.get('backend')!r}, expected {expected_verifier_backend!r}"
            )
        if method == "relaytts" and verifier.get("relaytts_executor") != "parent_kv":
            errors.append(f"row {row_index}: RelayTTS verifier executor is not parent_kv")
        if bool(contract.get("spec_beam_extension_requested")) != expects_sbe:
            errors.append(f"row {row_index}: SBE request flag mismatch")
        if bool(generator.get("sbe_enabled")) != expects_sbe:
            errors.append(f"row {row_index}: SBE runtime flag mismatch")
        if bool(contract.get("relaytts_online_planner")) != expects_online_planner:
            errors.append(f"row {row_index}: online planner flag mismatch")

        solutions = row.get("solutions", {})
        if not isinstance(solutions, dict):
            errors.append(f"row {row_index}: solutions is not an object")
            continue

        # The search contract is the authoritative completion boundary.  A
        # result without it is an old or partial artifact and must never be
        # reused by the formal runner.
        search_contract = solutions.get("search_contract")
        if not isinstance(search_contract, dict):
            errors.append(f"row {row_index}: missing search_contract")
            search_contract = {}
        if expected_n is not None and search_contract.get("requested_n") != expected_n:
            errors.append(
                f"row {row_index}: requested_n={search_contract.get('requested_n')} != {expected_n}"
            )
        if search_contract.get("complete") is not True:
            errors.append(f"row {row_index}: search_contract.complete is false")
        requested_n = search_contract.get("requested_n")
        returned_n = search_contract.get("returned_n")
        completed_n = search_contract.get("completed_n")
        if not isinstance(requested_n, int) or requested_n <= 0:
            errors.append(f"row {row_index}: invalid search_contract.requested_n")
        if not isinstance(completed_n, int) or not isinstance(requested_n, int) or completed_n < requested_n:
            errors.append(f"row {row_index}: completed_n is smaller than requested_n")
        if not isinstance(returned_n, int) or returned_n != requested_n:
            errors.append(f"row {row_index}: returned_n={returned_n} does not equal requested_n={requested_n}")
        rounds = search_contract.get("rounds")
        if not isinstance(rounds, int) or rounds <= 0:
            errors.append(f"row {row_index}: invalid search_contract.rounds")
        generated_tokens = search_contract.get("generated_tokens")
        total_tokens = solutions.get("total_num_tokens")
        if not isinstance(generated_tokens, int) or generated_tokens < 0:
            errors.append(f"row {row_index}: invalid search_contract.generated_tokens")
        if not isinstance(total_tokens, int) or total_tokens < 0:
            errors.append(f"row {row_index}: invalid total_num_tokens")
        if isinstance(generated_tokens, int) and generated_tokens != total_tokens:
            errors.append(f"row {row_index}: generated token total does not match search_contract")

        if isinstance(requested_n, int) and requested_n > 0:
            inner_values: dict[str, list[Any] | None] = {}
            for field in (
                "completions",
                "completion_tokens",
                "effective_num_tokens",
                "scores",
                "completion_time",
            ):
                inner_values[field] = _nested_rows(
                    solutions.get(field), field=field, row_index=row_index, errors=errors
                )
                values = inner_values[field]
                if values is not None and len(values) != requested_n:
                    errors.append(
                        f"row {row_index}: {field} has {len(values)} entries, expected {requested_n}"
                    )
            if inner_values["completions"] is not None:
                if any(not isinstance(value, str) for value in inner_values["completions"]):
                    errors.append(f"row {row_index}: completions contain non-string values")
            for field in ("completion_tokens", "effective_num_tokens", "completion_time"):
                values = inner_values[field]
                if values is not None and any(not _finite_nonnegative(value) for value in values):
                    errors.append(f"row {row_index}: {field} contains invalid values")
            effective = inner_values["effective_num_tokens"]
            n_tokens = solutions.get("n_completion_tokens")
            if effective is not None and isinstance(n_tokens, (int, float)):
                if not math.isclose(float(sum(effective)), float(n_tokens), rel_tol=0.0, abs_tol=1e-6):
                    errors.append(f"row {row_index}: n_completion_tokens does not equal effective token sum")
            elif not isinstance(n_tokens, (int, float)):
                errors.append(f"row {row_index}: invalid n_completion_tokens")

        round_metrics = solutions.get("round_metrics")
        if not isinstance(round_metrics, list):
            errors.append(f"row {row_index}: round_metrics is missing or not a list")
            round_metrics = []
        if isinstance(rounds, int) and len(round_metrics) != rounds:
            errors.append(f"row {row_index}: round_metrics length does not match contract rounds")
        seen_round_ids: set[int] = set()
        for round_metric in round_metrics:
            if not isinstance(round_metric, dict):
                errors.append(f"row {row_index}: non-object round metric")
                continue
            round_id = round_metric.get("round_id")
            if not isinstance(round_id, int) or round_id in seen_round_ids:
                errors.append(f"row {row_index}: duplicate or invalid round_id")
            else:
                seen_round_ids.add(round_id)
            candidate_ids = round_metric.get("candidate_ids")
            survivor_ids = round_metric.get("survivor_ids")
            if not isinstance(candidate_ids, list) or not candidate_ids:
                errors.append(f"row {row_index}: round candidate_ids missing")
                candidate_ids = []
            if not isinstance(survivor_ids, list):
                errors.append(f"row {row_index}: round survivor_ids missing")
                survivor_ids = []
            if len(candidate_ids) != len(set(map(str, candidate_ids))):
                errors.append(f"row {row_index}: duplicate candidate_ids")
            if len(survivor_ids) != len(set(map(str, survivor_ids))):
                errors.append(f"row {row_index}: duplicate survivor_ids")
            candidate_set = set(map(str, candidate_ids))
            if not set(map(str, survivor_ids)).issubset(candidate_set):
                errors.append(f"row {row_index}: survivor_ids are not a subset of candidate_ids")
            active_count = round_metric.get("num_active_candidates")
            scored_count = round_metric.get("num_scored_candidates")
            if active_count != len(candidate_ids):
                errors.append(f"row {row_index}: num_active_candidates disagrees with candidate_ids")
            if not isinstance(scored_count, int) or scored_count < 0 or scored_count > len(candidate_ids):
                errors.append(f"row {row_index}: invalid num_scored_candidates")

        if expected_n is not None and isinstance(returned_n, int) and returned_n != expected_n:
            errors.append(f"row {row_index}: returned candidate count is not expected n")

        for round_metric in round_metrics:
            generator_metrics = round_metric.get("generator", {})
            if not isinstance(generator_metrics, dict):
                errors.append(f"row {row_index}: round generator metrics are not an object")
                generator_metrics = {}
            if generator_metrics.get("engine_backend") != "v0":
                errors.append(
                    f"row {row_index}: round generator backend is not v0"
                )
            sbe = generator_metrics.get("sbe", {})
            if not isinstance(sbe, dict):
                sbe = {}
            if bool(sbe.get("enabled")) != expects_sbe:
                errors.append(f"row {row_index}: round SBE flag mismatch")
            sbe_boundaries += int(sbe.get("boundary_hits", 0))
            if expects_online_planner:
                controls = round_metric.get("relay_control", {})
                if not isinstance(controls, dict):
                    controls = {}
                for phase in ("generation", "verification"):
                    control = controls.get(phase, {})
                    if not isinstance(control, dict):
                        control = {}
                    if control.get("policy") in {
                        "v0_online_fixed_kv",
                        "frozen_round0_plan",
                    }:
                        online_decisions += 1

    if expects_sbe and sbe_boundaries <= 0:
        errors.append("no real SBE stop boundary was observed")
    if expects_online_planner and online_decisions <= 0:
        errors.append("no online RelayTTS residency decision was recorded")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--method", choices=("vllm", "fasttts", "relaytts"), required=True)
    parser.add_argument("--n", type=int)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    errors = validate(args.result, args.method, expected_n=args.n)
    if errors:
        if not args.quiet:
            print(json.dumps({"status": "invalid", "errors": errors}, indent=2))
        return 1
    if not args.quiet:
        print(json.dumps({"status": "ok", "result": str(args.result)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
