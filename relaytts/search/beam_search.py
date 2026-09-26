#!/usr/bin/env python
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import copy
import logging
import time
from collections import defaultdict
from typing import List, Dict, Any, Optional
import random

import numpy as np
from tqdm import tqdm
from vllm import SamplingParams
import torch.cuda.nvtx as nvtx

from relaytts.config import SearchConfig
from relaytts.models.vllm_wrapper import GeneratorVLLMModelWrapper, VerifierVLLMModelWrapper
from relaytts.search.beam import Beam
from relaytts.search.relay_control import (
    assign_candidate_lineages,
    beam_parent_lineage,
    build_round_state,
    build_candidate_ids,
    build_sampling_seeds,
    prepare_relay_round,
    score_relay_round,
    stable_payload_hash,
)
from relaytts.replay import (
    activate_forced_replay_for_prompts,
    apply_forced_survivor_selection,
    attach_generation_trace,
    capture_generation_call,
    canonical_replay_output,
    canonical_replay_prompts,
    forced_replay_calls_for_round,
    forced_survivor_ids_for_round,
    sampling_params_with_forced_tokens,
    validate_forced_replay_call,
)
from relaytts.search.utils import build_conversation, aggregate_scores, split_string_by_separator, truncate_sentence_by_tokens
from relaytts.search.termination import (
    beam_is_completed as common_beam_is_completed,
    search_round_is_completed,
    is_terminal_reason,
    normalize_stop_reason,
)
from relaytts.search.result_contract import (
    build_search_contract,
    finalize_search_contract,
    recover_pruned_candidates,
)

logger = logging.getLogger(__name__)


def beam_is_completed(beam: Beam, token_length: int) -> bool:
    return common_beam_is_completed(beam, token_length, "\n\n")


def score_beam(
    verifier: VerifierVLLMModelWrapper,
    prompts: List[str],
    completions: List[List[str]],
    tokenizer=None,
    parent_ids=None,
):
    """Score a beam of completions."""
    # Prefix-aware scheduling: assign priorities if enabled
    prefix_priorities = None
    # if getattr(verifier.config, 'prefix_aware_scheduling', False):
    #     tokenized_prompts = [tokenizer.tokenize(p) for p in prompts]
    #     from search.utils import assign_prefix_priorities
    #     prefix_priorities = assign_prefix_priorities(tokenized_prompts)
    #     prefix_priorities = [-p for p in prefix_priorities]
    
    # Score with verifier
    verifier_time = time.time()
    scores = verifier.score(
        prompts,
        completions,
        priority=prefix_priorities,
        parent_ids=parent_ids,
    )
    verifier_time = time.time() - verifier_time
    return scores, verifier_time


def generate_beam(
    templated_convs: List[str],
    lookahead_steps: int,
    generator: GeneratorVLLMModelWrapper,
    sampling_params: SamplingParams,
    beam_width: int = 1,
    tokenizer = None,
    sampling_seeds=None,
    forced_replay_calls=None,
):
    """Optimized async version of generate_beam."""
        
    # Pre-allocate results array for better memory efficiency
    num_convs = len(templated_convs)
    if sampling_seeds is not None and len(sampling_seeds) != num_convs:
        raise ValueError("sampling seeds must match generation prompts")
    gen_results = [
        {
            "index": i,
            "initial_prompt": text,
            "first_step_text": "",
            "lookahead_text": "",
            "stop_reason": None,
            "first_step_stop_reason": None,
            "completion_tokens": 0,
            "generated_tokens": 0,
            "generation_calls": 0,
            "sampling_seed": (
                sampling_seeds[i] if sampling_seeds is not None else None
            ),
        }
        for i, text in enumerate(templated_convs)
        for _ in range(beam_width)
    ]
    replay_calls = []

    # Pre-compute sampling parameters for lookahead
    gen_sampling_params = copy.deepcopy(sampling_params)
    lookahead_sampling_params = copy.deepcopy(sampling_params)
    lookahead_sampling_params.temperature = 0.0  # Greedy for lookahead steps
    
    for i in range(lookahead_steps + 1):
        # Use appropriate sampling parameters
        current_sampling_params = lookahead_sampling_params if i == 1 else gen_sampling_params
            
        # Get all generations that did not finish with EOS
        boundary = sampling_params.stop[0] if sampling_params.stop else None
        current_gen = [
            gen_result
            for gen_result in gen_results
            if not is_terminal_reason(gen_result["stop_reason"], boundary)
        ]
        
        if not current_gen:
            break
            
        gen_prompts = [
            gen_result["initial_prompt"] + gen_result["lookahead_text"]
            for gen_result in current_gen
        ]
        
        # Prefix-aware scheduling: assign priorities if enabled
        prefix_priorities = None
        # if getattr(generator.config, 'prefix_aware_scheduling', False) and len(gen_prompts) >= 256:
        #     tokenized_prompts = [tokenizer.tokenize(p) for p in gen_prompts]
        #     from search.utils import assign_prefix_priorities
        #     prefix_priorities = assign_prefix_priorities(tokenized_prompts)
            # prefix_priorities = [-p for p in prefix_priorities]
        
        # NVTX profiling for generation
        start_time = time.time()
        nvtx.range_push("generate")
        request_sampling_params = current_sampling_params
        if sampling_seeds is not None:
            request_sampling_params = []
            for gen_result in current_gen:
                params = copy.deepcopy(current_sampling_params)
                params.seed = int(gen_result["sampling_seed"] + i * 104_729)
                request_sampling_params.append(params)
        if forced_replay_calls is not None:
            if i >= len(forced_replay_calls):
                raise RuntimeError(f"forced replay has no generation call {i}")
            expected_call = forced_replay_calls[i]
            gen_prompts = canonical_replay_prompts(
                expected_call, gen_prompts
            )
            forced_outputs = expected_call["output_token_ids"]
            if len(forced_outputs) != len(current_gen):
                raise RuntimeError(
                    f"forced replay call {i} has {len(forced_outputs)} "
                    f"requests, search has {len(current_gen)}"
                )
            if not isinstance(request_sampling_params, list):
                request_sampling_params = [
                    copy.deepcopy(request_sampling_params)
                    for _ in current_gen
                ]
            request_sampling_params = [
                sampling_params_with_forced_tokens(params, token_ids)
                for params, token_ids in zip(
                    request_sampling_params, forced_outputs, strict=True
                )
            ]
        llm_outputs = generator.generate(
            gen_prompts,
            sampling_params=request_sampling_params,
            priority=prefix_priorities,
        )
        captured_call = capture_generation_call(llm_outputs)
        if forced_replay_calls is not None:
            validate_forced_replay_call(
                captured_call, expected_call, call_id=i
            )
        replay_calls.append(captured_call)
        nvtx.range_pop()
        end_time = time.time()

        # Process results more efficiently
        for output_index, (gen_result, output) in enumerate(zip(
            current_gen, llm_outputs
        )):
            gen_text, stop_reason = canonical_replay_output(
                expected_call if forced_replay_calls is not None else None,
                output_index,
                output.outputs[0].text,
                output.outputs[0].stop_reason,
            )
            stop_reason = normalize_stop_reason(stop_reason, gen_text)
            gen_result["generated_tokens"] += len(output.outputs[0].token_ids)
            gen_result["generation_calls"] += 1
            if i == 0:
                gen_result["first_step_text"] = gen_text
                gen_result["first_step_stop_reason"] = stop_reason
                gen_result["completion_tokens"] = len(output.outputs[0].token_ids) 

            gen_result["lookahead_text"] = gen_result["lookahead_text"] + gen_text
            gen_result["stop_reason"] = stop_reason
        
    # Convert to beam format more efficiently
    outputs = []
    counter = 0
    for i in range(num_convs):
        next_texts = []
        stop_reasons = []
        lookahead_texts = []
        completion_tokens = []
        generated_tokens = 0
        for _ in range(beam_width):
            gen_result = gen_results[counter]
            next_texts.append(gen_result["first_step_text"])
            lookahead_texts.append(gen_result["lookahead_text"])
            stop_reasons.append(gen_result["first_step_stop_reason"])
            completion_tokens.append(gen_result["completion_tokens"])
            generated_tokens += gen_result["generated_tokens"]
            counter += 1

        beam_result = Beam(
            prompt=templated_convs[i],
            index=i,
            current_text="",
            next_texts=next_texts,
            lookahead_texts=lookahead_texts,
            stop_reasons=stop_reasons,
            best_scores=[0.0],
            all_scores=[],
            previous_text=None,
            pruned=False,
            history=[],
            completion_tokens=completion_tokens,
            generated_tokens=generated_tokens,
        )
        outputs.append(beam_result)

    if forced_replay_calls is not None and len(replay_calls) != len(
        forced_replay_calls
    ):
        raise RuntimeError(
            "search consumed a different number of forced replay calls"
        )
    attach_generation_trace(generator, replay_calls)
    generator.last_generate_metrics = {
        **getattr(generator, "last_generate_metrics", {}),
        "generated_tokens": sum(
            len(token_ids)
            for call in replay_calls
            for token_ids in call["output_token_ids"]
        ),
        "generation_calls": len(replay_calls),
    }
    return outputs, end_time - start_time

def _beam_search(
    batch_of_prompts: List[str], 
    search_config: SearchConfig, 
    generator: GeneratorVLLMModelWrapper, 
    verifier: VerifierVLLMModelWrapper,
) -> List[Beam]:
    """beam search implementation with optimizations."""
    activate_forced_replay_for_prompts(batch_of_prompts)
    
    # Pre-compute sampling parameters to avoid repeated creation
    base_sampling_params = SamplingParams(
        temperature=search_config.temperature,
        max_tokens=search_config.max_tokens,
        top_p=search_config.top_p,
        stop=[search_config.stop],
        include_stop_str_in_output=True,
        n=1,
    )
    
    final_sampling_params = SamplingParams(
        temperature=search_config.temperature,
        max_tokens=search_config.max_tokens,
        top_p=search_config.top_p,
        n=1,
    )

    # Initialize beams more efficiently
    beams: List[Beam] = []
    for prompt in batch_of_prompts:
        for i in range(search_config.n):
            beams.append(
                Beam(
                    prompt=prompt,
                    index=i,
                    current_text="",
                    next_texts=None,
                    lookahead_texts=None,
                    pruned=False,
                    completed=False,
                    stop_reasons=None,
                    history=[],
                    best_scores=[],
                    all_scores=[],
                    previous_text=None,
                    completion_tokens=0,
                    total_completion_tokens=0,
                    completion_time=0.0,
                )
            )

    completed_beams: List[Beam] = []
    total_generator_latency_s = 0  # Total generator latency for the entire search
    total_verifier_latency_s = 0   # Total verifier latency for the entire search
    n_generator_latency_s = 0      # Generator latency for collecting n completions
    n_verifier_latency_s = 0       # Verifier latency for collecting n completions
    total_generated_tokens = 0
    n_completion_tokens = 0
    extended_tokens_list = []
    round_metrics = []
    
    # Pre-compute tokenizer to avoid repeated calls
    tokenizer = generator.get_tokenizer()
    
    # Get the prompt token number length
    conv = build_conversation(batch_of_prompts[0], "", search_config.system_prompt)
    conv_str = tokenizer.apply_chat_template(conv, 
                                             add_generation_prompt=True, 
                                             continue_final_message=False, tokenize=True)
    prompt_token_length = len(conv_str)

    logger.info("Starting beam search iterations")
    for i in tqdm(range(search_config.num_iterations), desc="Beam search iterations"):
        round_started = time.perf_counter()
        relay_control = {}
        gen_time = 0.0
        if i == 0:
            active_beams = [b for b in beams if not b.pruned]
        else:
            active_beams = [b for b in active_beams if not b.pruned]
        # active_beams = sorted(active_beams, key=lambda b: aggregate_scores(b.all_scores, search_config.agg_strategy))
        if (len(completed_beams) >= search_config.n or len(active_beams) == 0) and n_generator_latency_s == 0:
            n_generator_latency_s = total_generator_latency_s
            n_verifier_latency_s = total_verifier_latency_s
            n_completion_tokens = sum(
                beam.total_completion_tokens
                for beam in completed_beams[:search_config.n]
            )
            logger.info(f"Reached target n: {len(completed_beams)} completed beams after {n_generator_latency_s + n_verifier_latency_s:.2f}s, {n_completion_tokens} total tokens")

        # A finite search can exhaust all live paths before it has collected n
        # candidates.  Return an explicit incomplete contract instead of
        # dividing by zero while trying to duplicate an empty beam pool.
        if not active_beams:
            completed_beams = recover_pruned_candidates(
                completed_beams,
                beams,
                requested_n=search_config.n,
                completion_time=total_generator_latency_s + total_verifier_latency_s,
            )
            logger.warning(
                "Beam search exhausted active candidates with %d/%d completed",
                len(completed_beams),
                search_config.n,
            )
            break
        
        # Optimize beam duplication logic
        if len(active_beams) != search_config.n:
            repeats = (search_config.n // len(active_beams))
            
            # Candidate identities include their parent and position, so replay
            # must preserve the same prefix-aware expansion order as capture.
            # The canonical trace fixes prompts and generated tokens separately.
            if getattr(generator.config, 'prefix_aware_scheduling', False):
                final_beams = []
                remainder = search_config.n % len(active_beams)

                for x, beam in reversed(list(enumerate(active_beams))):
                    repeats_for_this_beam = repeats + (1 if x < remainder else 0)
                    duplicates = []
                    for _ in range(repeats_for_this_beam-1):
                        duplicate = copy.deepcopy(beam)
                        if beam.future_texts:
                            last_text = truncate_sentence_by_tokens(beam.future_texts[-1][0], tokenizer)
                            duplicate.future_texts[-1] = (last_text, False)
                        duplicates.append(duplicate)
                    final_beams.extend([beam] + duplicates)
                active_beams = final_beams
            else:
                # Original logic: place duplicates at the end
                extended_active_beams = [
                    copy.deepcopy(b) for b in (active_beams * repeats)
                ]
                for b in extended_active_beams:
                    if b.future_texts:
                        last_text = truncate_sentence_by_tokens(b.future_texts[-1][0], tokenizer)
                        b.future_texts[-1] = (last_text, False)
                active_beams = (active_beams + extended_active_beams)[:search_config.n]
            
            if len(active_beams) != search_config.n:
                raise ValueError(
                    f"Expected {search_config.n} active beams, but got {len(active_beams)}"
                )

        round_state = None
        if verifier.config.verifier_vllm_config.get(
            "relaytts_planner_profile"
        ) is not None:
            round_state = build_round_state(
                active_beams,
                tokenizer,
                prompt_token_length,
                search_config,
                generator,
                i,
                "beam_search",
            )
        relay_control = prepare_relay_round(
            generator, verifier, i, round_state=round_state
        )
        round_candidate_ids = build_candidate_ids(active_beams, i)
        
        # For spec beam extension, we need to add the future texts to the current text
        extended_beams = 0
        extended_tokens = []
        for beam in active_beams:
            if len(beam.future_texts) > 0:
                extended_beams += 1
                next_text, is_finished_this_step = beam.future_texts[0]
                if i == search_config.num_iterations - 1:
                    while beam.future_texts:
                        next_text, _ = beam.future_texts.pop(0)
                        num_tokens = len(tokenizer.encode(next_text))
                        beam.completion_tokens = num_tokens
                        beam.total_completion_tokens += beam.completion_tokens
                        beam.current_text += next_text
                        extended_tokens.append(num_tokens)
                    beam.skipped_this_step = beam.completed
                elif is_finished_this_step:
                    beam.skipped_this_step = True
                else: 
                    num_tokens = len(tokenizer.encode(next_text))
                    beam.completion_tokens = num_tokens
                    beam.total_completion_tokens += beam.completion_tokens
                    beam.current_text += next_text
                    beam.future_texts.pop(0)
                    extended_tokens.append(num_tokens)

        # Use appropriate sampling parameters
        current_sampling_params = final_sampling_params if i == search_config.num_iterations - 1 else base_sampling_params

        # Build conversations more efficiently
        gen_results = []
        convs = [
            build_conversation(b.prompt, b.current_text, search_config.system_prompt)
            for b in active_beams if not b.skipped_this_step
        ]
        add_generation_prompt = i == 0
        continue_final_message = i > 0

        if convs:
            # Apply chat template once
            if hasattr(search_config, 'custom_chat_template') and search_config.custom_chat_template is not None:
                tokenizer.chat_template = search_config.custom_chat_template
            templated_convs = tokenizer.apply_chat_template(
                convs,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                tokenize=False,
            )
            
            lookahead = 0 if i == search_config.num_iterations - 1 else search_config.lookahead
            
            gen_results, gen_time = generate_beam(
                    templated_convs,
                    lookahead,
                    generator,
                    current_sampling_params,
                    tokenizer=tokenizer,
                    sampling_seeds=build_sampling_seeds(
                        active_beams, generator, i
                    ),
                    forced_replay_calls=forced_replay_calls_for_round(i),
                )
            total_generator_latency_s += gen_time
            total_generated_tokens += sum(
                beam.generated_tokens for beam in gen_results
            )

        # Process generation results more efficiently
        prompts, completions, score_parent_ids = [], [], []
        score_row_for_beam = []
        skipped_beams = 0 
        verified_beams = 0
        counter = 0
        for beam in active_beams:
            # Handle skipped beams (using future texts)
            skipped_this_step = beam.skipped_this_step
            if skipped_this_step and i < search_config.num_iterations - 1:
                next_text, _ = beam.future_texts.pop(0)
                beam.current_text += next_text
                num_tokens = len(tokenizer.encode(next_text))
                beam.completion_tokens = num_tokens
                beam.total_completion_tokens += beam.completion_tokens
                beam.history.append("")
                beam.skipped_this_step = False
                is_completed = beam.completed
                skipped_beams += 1
                extended_tokens.append(num_tokens)
            else:
                # Handle regular beams (using generation results)
                gen_result = gen_results[counter]
                counter += 1
                is_completed = search_round_is_completed(
                    gen_result,
                    prompt_token_length + len(
                        tokenizer.encode(beam.current_text + gen_result.next_texts[0])
                    ),
                    search_config.stop,
                    round_id=i,
                    num_iterations=search_config.num_iterations,
                )
                if i == search_config.num_iterations - 1:
                    current_text = gen_result.next_texts[0]
                    future_texts = []
                else:
                    current_text, future_texts, _ = split_string_by_separator(
                        gen_result.next_texts[0], search_config.stop
                    )
                # current_text = gen_result.next_texts[0]
                # future_texts = []
                beam.future_texts = future_texts
                beam.next_texts = gen_result.next_texts
                beam.stop_reasons = gen_result.stop_reasons
                beam.lookahead_texts = gen_result.lookahead_texts
                num_tokens = len(tokenizer.encode(current_text))
                beam.completion_tokens = num_tokens
                beam.total_completion_tokens += beam.completion_tokens
                beam.current_text += current_text
                beam.history.append(gen_result.next_texts[0])
            
            # Common completion check
            if is_completed:
                if not beam.completed:
                    beam.completed = True
                    beam.finish_reason = (
                        beam.stop_reasons[0]
                        if beam.stop_reasons and beam.stop_reasons[0] is not None
                        else "empty"
                    )
                    beam.completion_time = total_generator_latency_s + total_verifier_latency_s
                if not beam.future_texts:
                    completed_beams.append(beam)
            
            score_row = None
            if len(beam.all_scores) >= i + 1 and i < search_config.num_iterations - 1:
                verified_beams += 1
            elif beam.future_texts and beam.future_texts[0][1]:
                prompts.append(beam.prompt)
                completions.append([beam.current_text + beam.future_texts[0][0]])
                score_parent_ids.append(
                    (beam.prompt, beam_parent_lineage(beam, i))
                )
                score_row = len(prompts) - 1
            else:
                prompts.append(beam.prompt)
                completions.append([beam.current_text])
                score_parent_ids.append(
                    (beam.prompt, beam_parent_lineage(beam, i))
                )
                score_row = len(prompts) - 1
            score_row_for_beam.append(score_row)
        
        extended_tokens_list.append(extended_tokens)
        
        if prompts:
            scores, verifier_time, verifier_phase = score_relay_round(
                verifier,
                generator,
                prompts,
                completions,
                parent_ids=score_parent_ids,
                round_id=i,
                round_state=round_state,
            )
            total_verifier_latency_s += verifier_time
        else:
            scores = []
            verifier_time = 0.0
            verifier_phase = {}
            verifier_time = 0.0

        round_metric = {
            "round_id": i,
            "num_active_candidates": len(active_beams),
            "num_scored_candidates": len(prompts),
            "generator_s": gen_time,
            "verifier_s": verifier_time,
            "relay_control": {
                "generation": relay_control,
                "verification": verifier_phase.get(
                    "verification_control", {}
                ),
            },
            "verifier_phase": verifier_phase,
            "generator": dict(getattr(generator, "last_generate_metrics", {})),
            "verifier": dict(getattr(verifier, "last_score_metrics", {})),
            "candidate_ids": round_candidate_ids,
            "score_hash": stable_payload_hash(scores),
            "survivor_ids": [],
        }
        round_metric["generator"].update({
            "generated_tokens": sum(beam.generated_tokens for beam in gen_results)
            if convs else 0,
            "generation_calls": len(
                (round_metric["generator"].get("replay_trace") or {}).get(
                    "calls", []
                )
            ),
        })
        round_metrics.append(round_metric)
        assign_candidate_lineages(active_beams, round_candidate_ids)

        # Aggregate scores while consuming only the rows that were actually
        # sent to the verifier.  At the final round some candidates may have
        # already been scored while their lookahead text is drained; reuse
        # those rows rather than indexing an empty score list.
        agg_index = (
            i + 1
            if i < search_config.num_iterations - 1
            else max((len(s[0]) for s in scores if s), default=0)
        )
        agg_scores = []
        used_score_rows = set()
        for beam, score_row in zip(active_beams, score_row_for_beam, strict=True):
            if score_row is not None:
                if score_row >= len(scores):
                    raise RuntimeError(
                        "verifier returned fewer score rows than active beams"
                    )
                score = scores[score_row]
                agg_scores.append(aggregate_scores(score[0][:agg_index], search_config.agg_strategy))
                beam.all_scores = score[0]
                used_score_rows.add(score_row)
            else:
                if len(beam.all_scores) < agg_index:
                    raise RuntimeError(
                        "active beam has no verifier row for the required score prefix"
                    )
                agg_scores.append(aggregate_scores(beam.all_scores[:agg_index], search_config.agg_strategy))
        if used_score_rows != set(range(len(scores))):
            raise RuntimeError(
                "verifier returned score rows that do not map to active beams"
            )

        # The final round is a completion boundary, not another pruning round.
        # Keep every live candidate so the result contains exactly n paths;
        # otherwise a normal max-token completion could silently return only
        # n / beam_width paths.
        if i == search_config.num_iterations - 1:
            round_metric["survivor_ids"] = list(round_candidate_ids)
            finish_time = total_generator_latency_s + total_verifier_latency_s
            for beam in active_beams:
                if not beam.completed:
                    beam.completed = True
                    beam.finish_reason = (
                        beam.stop_reasons[0]
                        if beam.stop_reasons and beam.stop_reasons[0] is not None
                        else "max_iterations"
                    )
                    beam.completion_time = finish_time
                if not beam.future_texts:
                    completed_beams.append(beam)
            round_metric["control_and_selection_s"] = max(
                0.0,
                time.perf_counter() - round_started - gen_time - verifier_time,
            )
            break

        # for beam, score in zip(active_beams, scores, strict=True):
        #     beam.all_scores = score[0]

        # Filter completed beams
        agg_scores = [
            agg_scores[i] for i, b in enumerate(active_beams) if not b.completed
        ]
        remaining_candidate_ids = [
            candidate_id
            for candidate_id, beam in zip(round_candidate_ids, active_beams)
            if not beam.completed
        ]
        active_beams = [b for b in active_beams if not b.completed]

        # Early stopping 
        if len(active_beams) == 0:
            completed_beams = recover_pruned_candidates(
                completed_beams,
                beams,
                requested_n=search_config.n,
                completion_time=total_generator_latency_s + total_verifier_latency_s,
            )
            round_metric["control_and_selection_s"] = max(
                0.0,
                time.perf_counter() - round_started - gen_time - verifier_time,
            )
            logger.info(f"Early exit: {len(active_beams)} active, {len(completed_beams)} completed")
            break
        
        # Prune beams more efficiently
        forced_survivors = apply_forced_survivor_selection(
            remaining_candidate_ids,
            active_beams,
            forced_survivor_ids_for_round(i),
        )
        if forced_survivors is None:
            top_indices = np.argsort(np.array(agg_scores).flatten())[
                -(search_config.n // search_config.beam_width) :
            ]
            for idx, beam in enumerate(active_beams):
                if idx not in top_indices:
                    beam.pruned = True
            round_metric["survivor_ids"] = [
                candidate_id
                for candidate_id, beam in zip(
                    remaining_candidate_ids, active_beams
                )
                if not beam.pruned
            ]
        else:
            round_metric["survivor_ids"] = forced_survivors
        round_metric["control_and_selection_s"] = max(
            0.0,
            time.perf_counter() - round_started - gen_time - verifier_time,
        )
        
        num_steps = [beam.current_text.count("\n\n") for beam in active_beams if not beam.pruned]
        agg_scores_length = [len(beam.all_scores) for beam in active_beams if not beam.pruned]
        stop_reasons = [beam.stop_reasons[0] for beam in active_beams if not beam.pruned]
        logger.info(f"-" * 100)
        logger.info(f"Iteration {i} completed beams: {len(completed_beams)}, skipped beams: {skipped_beams}, extended beams: {extended_beams}, verifier beams: {verified_beams}, total latency: {total_generator_latency_s + total_verifier_latency_s:.2f}s, length of agg_scores: {agg_scores_length}, num_steps: {num_steps}, stop reasons: {stop_reasons}")
        for x, beam in enumerate([b for b in active_beams if not b.pruned]):
            if num_steps[x] != i + 1:
                logger.warning(f"Beam {x} has {num_steps[x]} steps, expected {i + 1}")
                logger.warning(f"Beam {x} current text: {beam.current_text}")
                logger.warning(f"Beam {x} history: {beam.history}, stop reasons: {beam.stop_reasons}")
    completed_beams = recover_pruned_candidates(
        completed_beams,
        beams,
        requested_n=search_config.n,
        completion_time=total_generator_latency_s + total_verifier_latency_s,
    )
    total_num_tokens = total_generated_tokens
    if n_generator_latency_s == 0:
        n_completion_tokens = sum(
            b.total_completion_tokens for b in completed_beams[:search_config.n]
        )
    n_generator_latency_s = total_generator_latency_s if n_generator_latency_s == 0 else n_generator_latency_s
    n_verifier_latency_s = total_verifier_latency_s if n_verifier_latency_s == 0 else n_verifier_latency_s
    # Sort completed beams if requested
    if search_config.sort_completed:
        completed_beams = sorted(
            completed_beams,
            key=lambda b: aggregate_scores(b.all_scores, search_config.agg_strategy),
            reverse=True,
        )

    # Return values unrelated to VLLM metrics
    return completed_beams, total_generator_latency_s, total_verifier_latency_s, n_generator_latency_s, n_verifier_latency_s, total_num_tokens, n_completion_tokens, extended_tokens_list, round_metrics


def beam_search(
    examples: Dict[str, Any], 
    search_config: SearchConfig, 
    generator: GeneratorVLLMModelWrapper, 
    verifier: VerifierVLLMModelWrapper, 
) -> Dict[str, Any]:
    """Optimized async beam search for a batch of examples."""
    problems = examples["problem"]
    assert len(problems) == 1, "batch_of_prompts should be a list of length 1 for now"
    
    # NVTX profiling for entire beam search
    nvtx.range_push("Total")
    completed_beams, total_generator_latency_s, total_verifier_latency_s, n_generator_latency_s, n_verifier_latency_s, total_num_tokens, n_completion_tokens, extended_tokens_list, round_metrics = _beam_search(problems, search_config, generator, verifier)
    nvtx.range_pop()

    # Group results by prompt more efficiently
    grouped_results = defaultdict(list)
    for results in completed_beams:
        grouped_results[results.prompt].append(results)

    # Pre-allocate results dictionary
    results = {
        "completions": [], 
        "pred": [], 
        "completion_tokens": [], 
        "scores": [], 
        "effective_num_tokens": [],
        "total_num_tokens": total_num_tokens,  # total number of tokens generated
        "n_completion_tokens": n_completion_tokens,  # number of tokens generated for n completions
        "total_generator_latency_s": total_generator_latency_s,  # total generator latency for the entire search
        "total_verifier_latency_s": total_verifier_latency_s,    # total verifier latency for the entire search
        "n_generator_latency_s": n_generator_latency_s,          # generator latency for collecting n completions
        "n_verifier_latency_s": n_verifier_latency_s,            # verifier latency for collecting n completions
        "completion_time": [],
        "vllm_metrics": {}, # No VLLM metrics here
        "vllm_metrics_summary": {}, # No VLLM metrics summary here
        "extended_tokens_list": extended_tokens_list,
        "round_metrics": round_metrics,
        "search_contract": build_search_contract(
            requested_n=search_config.n,
            completed_n=len(completed_beams),
            returned_n=0,
            rounds=len(round_metrics),
            generated_tokens=total_num_tokens,
            boundary=search_config.stop,
        ),
    }

    for p in problems:
        beams = grouped_results[p][: search_config.n]
        results["search_contract"]["returned_n"] += len(beams)
        completions = [b.current_text for b in beams]
        agg_scores = [
            aggregate_scores(b.all_scores, search_config.agg_strategy) for b in beams
        ]
        pred = completions[np.argmax(agg_scores)]
        results["pred"].append(pred)
        results["completions"].append(completions)
        results["scores"].append([b.all_scores for b in beams])
        results["completion_tokens"].append([b.completion_tokens for b in beams])
        results["completion_time"].append([b.completion_time for b in beams])
        results["effective_num_tokens"].append([b.total_completion_tokens for b in beams])

    finalize_search_contract(results["search_contract"])
    return results
