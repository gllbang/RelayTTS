from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, replace
import time
from typing import Any, Sequence

from relaytts.profile_loader import load_planner_profile
from relaytts.types import RoundState


def build_sampling_seeds(
    active_beams: Sequence[Any], generator: Any, round_id: int
) -> list[int]:
    base_seed = int(generator.config.generator_vllm_config.get("seed", 0))
    occurrences: dict[str, int] = {}
    records = []
    generated_records = []
    for beam in active_beams:
        # Scheduling may reorder otherwise identical beam groups. Tying a seed
        # to the list position makes that harmless reordering change the search
        # trajectory. Key seeds by the actual generation input instead, while
        # retaining distinct samples for duplicate beams.
        identity = json.dumps(
            (
                base_seed,
                int(round_id),
                str(getattr(beam, "prompt", "")),
                str(getattr(beam, "current_text", "")),
            ),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        occurrence = occurrences.get(identity, 0)
        occurrences[identity] = occurrence + 1
        record = (identity, occurrence)
        records.append(record)
        if not getattr(beam, "skipped_this_step", False):
            generated_records.append(record)

    # Assign the same consecutive seed range as the positional policy, but in
    # canonical input order. This preserves the established round-zero stream
    # (all initial beams have the same identity) and makes later scheduling
    # permutations observationally irrelevant.
    canonical_rank = {
        record: rank for rank, record in enumerate(sorted(records))
    }
    round_seed = base_seed + int(round_id) * 1_000_003
    return [
        (round_seed + canonical_rank[record]) % (2**31 - 1)
        for record in generated_records
    ]


def build_candidate_ids(
    active_beams: Sequence[Any], round_id: int
) -> list[str]:
    request_text = "\0".join(str(beam.prompt) for beam in active_beams[:1])
    request_id = hashlib.sha256(request_text.encode("utf-8")).hexdigest()[:16]
    candidate_ids = []
    for position, beam in enumerate(active_beams):
        parent_id = beam_parent_lineage(beam, round_id)
        parent_digest = (
            "root"
            if parent_id == "root"
            else hashlib.sha256(parent_id.encode("utf-8")).hexdigest()[:12]
        )
        candidate_ids.append(
            f"{request_id}:r{round_id}:c{position}:p{parent_digest}"
        )
    return candidate_ids


def beam_parent_lineage(beam: Any, round_id: int) -> str:
    if round_id == 0:
        return "root"
    lineage_id = getattr(beam, "lineage_id", None)
    if not lineage_id:
        raise ValueError(
            f"beam is missing lineage_id before search round {round_id}"
        )
    return str(lineage_id)


def assign_candidate_lineages(
    active_beams: Sequence[Any], candidate_ids: Sequence[str]
) -> None:
    if len(active_beams) != len(candidate_ids):
        raise ValueError(
            "cannot assign candidate lineages with mismatched beam and ID counts"
        )
    for beam, candidate_id in zip(active_beams, candidate_ids, strict=True):
        beam.lineage_id = str(candidate_id)


def stable_payload_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_round_state(
    active_beams: Sequence[Any],
    tokenizer: Any,
    prompt_token_length: int,
    search_config: Any,
    generator: Any,
    round_id: int,
    search_method: str,
) -> RoundState:
    if not active_beams:
        raise ValueError("cannot plan an empty search round")

    parent_tokens: OrderedDict[str, int] = OrderedDict()
    max_context_tokens = prompt_token_length
    for beam in active_beams:
        context_tokens = prompt_token_length + len(tokenizer.encode(beam.current_text))
        max_context_tokens = max(max_context_tokens, context_tokens)
        parent_id = beam_parent_lineage(beam, round_id)
        parent_tokens[parent_id] = parent_tokens.get(parent_id, 0) + context_tokens

    generator_config = generator.config.generator_vllm_config
    step_tiers = generator_config.get("relaytts_step_token_tiers")
    if not step_tiers:
        raise ValueError(
            "profiled RelayTTS requires relaytts_step_token_tiers"
        )
    if len(step_tiers) == search_config.num_iterations:
        step_tier = int(step_tiers[round_id])
    else:
        step_tier = int(
            step_tiers[-1]
            if round_id == search_config.num_iterations - 1
            else step_tiers[0]
        )

    kv_state = generator.last_kv_limit_result
    live_kv_bytes = int(kv_state.get("mapped_bytes", 0))
    cached_kv_bytes = live_kv_bytes
    request_text = "\0".join(str(beam.prompt) for beam in active_beams[:1])
    request_id = hashlib.sha256(request_text.encode("utf-8")).hexdigest()[:16]

    return RoundState(
        request_id=request_id,
        round_id=round_id,
        search_method=search_method,
        num_parents=len(parent_tokens),
        num_candidates=len(active_beams),
        prompt_tokens=tuple(range(max_context_tokens)),
        max_new_tokens=step_tier,
        generator_live_kv_bytes=live_kv_bytes,
        generator_cached_kv_bytes=cached_kv_bytes,
        generator_free_pages=0,
        verifier_parent_miss_tokens=tuple(parent_tokens.values()),
        committed_suffix_tokens=0,
    )


def _fixed_targets(generator: Any, verifier: Any, round_id: int) -> tuple[int, int, int]:
    generator_schedule = generator.config.generator_vllm_config.get(
        "relaytts_kv_limit_schedule_bytes"
    )
    verifier_schedule = verifier.config.verifier_vllm_config.get(
        "relaytts_resident_schedule"
    )
    pack_schedule = verifier.config.verifier_vllm_config.get(
        "relaytts_pack_schedule"
    )
    if generator_schedule is None or verifier_schedule is None:
        raise ValueError("Relay round schedules must specify both KV and residency")
    if round_id >= len(generator_schedule) or round_id >= len(verifier_schedule):
        raise ValueError("Relay round schedule is shorter than the search")
    return (
        int(verifier_schedule[round_id]),
        int(generator_schedule[round_id]),
        int(
            pack_schedule[round_id]
            if pack_schedule is not None
            else verifier.config.verifier_vllm_config["max_num_batched_tokens"]
        ),
    )


def prepare_relay_round(
    generator: Any,
    verifier: Any,
    round_id: int,
    round_state: RoundState | None = None,
    *,
    phase: str = "generation",
    allow_residency_change: bool = True,
) -> dict[str, Any]:
    if phase not in {"generation", "verification"}:
        raise ValueError(f"unsupported Relay phase: {phase}")
    verifier_config = verifier.config.verifier_vllm_config
    planner_profile = verifier_config.get("relaytts_planner_profile")
    has_fixed_policy = any(
        value is not None
        for value in (
            generator.config.generator_vllm_config.get(
                "relaytts_kv_limit_schedule_bytes"
            ),
            verifier_config.get("relaytts_resident_schedule"),
        )
    )
    if planner_profile is None and not has_fixed_policy:
        return {}

    current_layers = verifier.resident_prefix_layers
    if current_layers is None:
        raise ValueError("Relay control requires a vLLM relay verifier")

    request_id = round_state.request_id if round_state is not None else None
    previous_request_id = getattr(
        verifier, "_relaytts_active_request_id", None
    )
    new_request = phase == "generation" and (
        request_id != previous_request_id
        if request_id is not None
        else round_id == 0
    )
    prediction: dict[str, Any] | None = None
    pressure_plan = None
    if planner_profile is not None:
        if round_state is None:
            raise ValueError("profiled RelayTTS requires a RoundState")
        cache = getattr(verifier, "_relaytts_planner_cache", None)
        gpu_memory_cap_bytes = verifier_config.get(
            "relaytts_gpu_memory_cap_bytes"
        )
        configured_pack_tiers = verifier_config.get(
            "relaytts_planner_pack_token_tiers"
        )
        planner_cache_key = (
            planner_profile,
            gpu_memory_cap_bytes,
            tuple(configured_pack_tiers or ()),
        )
        if cache is None or cache[0] != planner_cache_key:
            planner, capacity_points = load_planner_profile(
                planner_profile,
                gpu_memory_cap_bytes=(
                    int(gpu_memory_cap_bytes)
                    if gpu_memory_cap_bytes is not None
                    else None
                ),
                pack_token_tiers=(
                    tuple(map(int, configured_pack_tiers))
                    if configured_pack_tiers is not None
                    else None
                ),
                expected_verifier_model=verifier_config.get("model"),
                expected_generator_model=generator.config.generator_vllm_config.get(
                    "model"
                ),
                expected_combination=verifier_config.get(
                    "relaytts_profile_owner"
                ),
            )
            cache = (planner_cache_key, planner, capacity_points)
            verifier._relaytts_planner_cache = cache
        _, planner, capacity_points = cache
        previous_layers = None if new_request else current_layers
        fixed_v0 = generator.last_kv_limit_result.get("status") == "fixed_v0"
        try:
            if fixed_v0:
                plan = planner.plan_fixed_kv(
                    round_state,
                    generator_kv_capacity_bytes=int(
                        generator.last_kv_limit_result["limit_bytes"]
                    ),
                    generator_footprint_bytes=int(
                        generator.last_kv_limit_result["footprint_bytes"]
                    ),
                    previous_resident_prefix_layers=previous_layers,
                    minimum_resident_prefix_layers=(
                        0 if allow_residency_change else current_layers
                    ),
                )
            else:
                plan = planner.plan(
                    round_state,
                    capacity_points,
                    previous_resident_prefix_layers=previous_layers,
                    minimum_resident_prefix_layers=(
                        0 if allow_residency_change else current_layers
                    ),
                )
        except MemoryError:
            # A profile may only contain a larger step-token tier than this
            # short round (for example Beam 128 measured at DVTS 1024).  If
            # the normal policy has no candidate, reuse that measured point
            # conservatively; all fit and exposed-H2D guards still apply.
            if phase != "generation" or not allow_residency_change:
                raise
            if fixed_v0:
                raise
            plan = planner.plan(
                round_state,
                capacity_points,
                previous_resident_prefix_layers=previous_layers,
                minimum_resident_prefix_layers=0,
                allow_conservative_relay=True,
            )
        if phase == "generation" and not fixed_v0:
            pressure_plan = planner.plan(
                round_state,
                capacity_points,
                previous_resident_prefix_layers=current_layers,
                allow_conservative_relay=True,
            )
        if verifier_config.get("relaytts_freeze_round0_plan", False):
            frozen = getattr(verifier, "_relaytts_frozen_round0_plan", None)
            if new_request or frozen is None or frozen[0] != request_id:
                if phase != "generation" or round_id != 0:
                    raise RuntimeError(
                        "frozen RelayTTS policy must start at generation round 0"
                    )
                frozen = (request_id, plan)
                verifier._relaytts_frozen_round0_plan = frozen
            else:
                plan = frozen[1]
            pressure_plan = None
        target_layers = plan.resident_prefix_layers
        target_kv = plan.generator_kv_limit_bytes
        target_pack = plan.verifier_pack_token_limit
        prediction = asdict(plan)
        prediction["predicted_total_us"] = plan.predicted_total_us
        policy = (
            "v0_online_fixed_kv"
            if fixed_v0
            else (
                "frozen_round0_plan"
                if verifier_config.get("relaytts_freeze_round0_plan", False)
                else "profiled_planner"
            )
        )
    else:
        target_layers, target_kv, target_pack = _fixed_targets(
            generator, verifier, round_id
        )
        policy = "fixed_schedule"

    current_pack = int(verifier_config["max_num_batched_tokens"])
    current_kv = generator.last_kv_limit_result.get("limit_bytes")
    if target_layers > current_layers and not new_request:
        # Residency is irreversible within a request.  A planner estimate can
        # still select a larger endpoint when the measured profile changes
        # tiers; keep the currently resident prefix instead of aborting the
        # whole configuration.
        target_layers = current_layers
        prediction = (
            {**prediction, "resident_prefix_layers": current_layers}
            if prediction is not None
            else None
        )
    if round_state is not None and target_kv < round_state.generator_live_kv_bytes:
        raise ValueError("generator KV target cannot revoke live KV")

    base = {
        "policy": policy,
        "phase": phase,
        "resident_prefix_layers": target_layers,
        "generator_kv_limit_bytes": target_kv,
        "verifier_pack_token_limit": target_pack,
        "prediction": prediction,
    }
    if pressure_plan is not None:
        base["pressure_prediction"] = {
            **asdict(pressure_plan),
            "predicted_total_us": pressure_plan.predicted_total_us,
        }
    if round_state is not None:
        base["round_state"] = {
            "request_id": round_state.request_id,
            "num_parents": round_state.num_parents,
            "num_candidates": round_state.num_candidates,
            "context_tokens": len(round_state.prompt_tokens),
            "max_new_tokens": round_state.max_new_tokens,
            "generator_live_kv_bytes": round_state.generator_live_kv_bytes,
            "verifier_parent_miss_tokens": list(
                round_state.verifier_parent_miss_tokens
            ),
        }
    pressure_target = pressure_plan
    can_arm_pressure = (
        pressure_target is not None
        and phase == "generation"
        and pressure_target.resident_prefix_layers < current_layers
        and current_kv is not None
        and pressure_target.generator_kv_limit_bytes > current_kv
        and hasattr(generator, "arm_memory_pressure")
    )
    if can_arm_pressure:
        revision = max(
            generator.kv_limit_revision,
            int(getattr(verifier, "_relaytts_control_revision", 0)),
        ) + 1
        arm_result = generator.arm_memory_pressure({
            "resident_prefix_layers": pressure_target.resident_prefix_layers,
            "generator_kv_limit_bytes": pressure_target.generator_kv_limit_bytes,
            "revision": revision,
        })
        if arm_result.get("status") != "armed":
            raise RuntimeError(
                f"Relay memory-pressure transition was not armed: {arm_result}"
            )
        if (
            target_layers == current_layers
            and current_kv == target_kv
            and target_pack == current_pack
        ):
            result = {
                **base,
                "revision": revision,
                "status": "unchanged_pressure_armed",
                "pressure": arm_result,
            }
            if request_id is not None:
                verifier._relaytts_active_request_id = request_id
            return result

    if (
        target_layers == current_layers
        and current_kv == target_kv
        and target_pack == current_pack
    ):
        result = {
            **base,
            "revision": generator.kv_limit_revision,
            "status": "unchanged",
        }
        if phase == "generation" and request_id is not None:
            verifier._relaytts_active_request_id = request_id
        return result

    revision = max(
        generator.kv_limit_revision,
        int(getattr(verifier, "_relaytts_control_revision", 0)),
    ) + 1
    if (
        can_arm_pressure
        and target_layers < current_layers
    ):
        result = {
            **base,
            "revision": revision,
            "status": "armed_for_memory_pressure",
            "residency": None,
            "pack": None,
            "kv": None,
            "pressure": arm_result,
        }
        if request_id is not None:
            verifier._relaytts_active_request_id = request_id
        return result

    residency_result = None
    kv_result = None
    # A previous request may end with high generator KV and low verifier
    # residency. Reclaim KV first so restoring the next request's initial
    # resident prefix cannot transiently exceed device capacity.
    if new_request and target_kv != current_kv:
        if hasattr(generator, "reset_prefix_cache"):
            generator.reset_prefix_cache()
        kv_result = generator.set_kv_memory_limit(
            target_kv, revision=revision
        )
        if kv_result.get("status") != "applied":
            raise RuntimeError(f"Relay KV reset failed: {kv_result}")
    if target_layers != current_layers:
        residency_result = verifier.set_resident_prefix_layers(
            target_layers, revision=revision
        )
    pack_result = None
    if target_pack != current_pack:
        pack_result = verifier.set_pack_token_limit(target_pack, revision=revision)
    if target_kv != current_kv and kv_result is None:
        kv_result = generator.set_kv_memory_limit(target_kv, revision=revision)
        if kv_result.get("status") != "applied":
            raise RuntimeError(f"Relay KV transition failed: {kv_result}")
    result = {
        **base,
        "revision": revision,
        "status": "applied",
        "residency": residency_result,
        "pack": pack_result,
        "kv": kv_result,
    }
    if phase == "generation" and request_id is not None:
        verifier._relaytts_active_request_id = request_id
    return result


def build_verification_round_state(
    round_state: RoundState,
    preparation_metrics: dict[str, Any],
) -> RoundState:
    """Replace verifier estimates with tokenizer-produced batch counts."""
    counts = tuple(
        int(value)
        for value in preparation_metrics["new_tokens_by_parent"]
    )
    if not counts:
        raise ValueError("verification planning requires a non-empty batch")
    full_tokens = int(preparation_metrics["full_tokens"])
    prefix_hits = int(preparation_metrics.get("prefix_hit_tokens", 0))
    if sum(counts) + prefix_hits != full_tokens:
        raise ValueError(
            "verifier token accounting does not match the prepared batch"
        )
    return replace(
        round_state,
        num_parents=len(counts),
        num_candidates=int(preparation_metrics["num_candidates"]),
        verifier_parent_miss_tokens=counts,
        committed_suffix_tokens=0,
        verifier_new_tokens_by_parent=counts,
        verifier_prefix_hit_tokens=prefix_hits,
    )


def score_relay_round(
    verifier: Any,
    generator: Any,
    prompts: Sequence[str],
    completions: Sequence[Sequence[str]],
    *,
    parent_ids: Sequence[Any] | None,
    round_id: int,
    round_state: RoundState | None,
) -> tuple[Any, float, dict[str, Any]]:
    """Prepare once, plan from exact tokens, then execute the same batch."""
    total_started = time.perf_counter()
    pressure_result = getattr(generator, "last_generate_metrics", {}).get(
        "memory_pressure", {}
    )
    pressure_applied = bool(
        pressure_result.get("handled")
        and pressure_result.get("status") == "applied"
    )
    if pressure_applied and hasattr(verifier, "sync_memory_pressure"):
        verifier.sync_memory_pressure(pressure_result)
    prepare_started = time.perf_counter()
    prepared = verifier.prepare_score(
        list(prompts),
        [list(items) for items in completions],
        priority=None,
        parent_ids=list(parent_ids) if parent_ids is not None else None,
    )
    preparation_s = time.perf_counter() - prepare_started
    preparation_metrics = dict(prepared["metrics"])

    verification_state = None
    control_started = time.perf_counter()
    verification_control = {}
    if round_state is not None:
        verification_state = build_verification_round_state(
            round_state, preparation_metrics
        )
        if verifier.config.verifier_vllm_config.get(
            "relaytts_planner_profile"
        ) is not None:
            fixed_v0 = (
                getattr(generator, "last_kv_limit_result", {}).get("status")
                == "fixed_v0"
            )
            verification_control = prepare_relay_round(
                generator,
                verifier,
                round_id,
                round_state=verification_state,
                phase="verification",
                allow_residency_change=pressure_applied or fixed_v0,
            )
    control_s = time.perf_counter() - control_started

    score_started = time.perf_counter()
    scores = verifier.score_prepared(prepared["handle"])
    score_s = time.perf_counter() - score_started
    timing = {
        "preparation_s": preparation_s,
        "control_s": control_s,
        "score_s": score_s,
        "total_s": time.perf_counter() - total_started,
        "preparation": preparation_metrics,
        "verification_control": verification_control,
    }
    if verification_state is not None:
        timing["actual_round_state"] = {
            "num_parents": verification_state.num_parents,
            "num_candidates": verification_state.num_candidates,
            "verifier_new_tokens_by_parent": list(
                verification_state.verifier_new_tokens_by_parent or ()
            ),
            "verifier_prefix_hit_tokens": (
                verification_state.verifier_prefix_hit_tokens
            ),
        }
    return scores, timing["total_s"], timing
