from vllm import LLM, SamplingParams
from collections.abc import Sequence
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Optional, Union,
                    cast, overload)
import torch
from collections import deque
from pathlib import Path
import time
from uuid import uuid4

import cloudpickle
from tqdm.auto import tqdm

from vllm.config import (CompilationConfig, ModelDType, TokenizerMode,
                         is_init_field)
from vllm.engine.arg_utils import (EngineArgs, HfOverrides, PoolerConfig,
                                   TaskOption)
from vllm.engine.llm_engine import LLMEngine
from vllm.entrypoints.chat_utils import (ChatCompletionMessageParam,
                                         ChatTemplateContentFormatOption,
                                         apply_hf_chat_template,
                                         apply_mistral_chat_template,
                                         parse_chat_messages,
                                         resolve_chat_template_content_format)
from vllm.entrypoints.score_utils import (_cosine_similarity,
                                          _validate_score_input_lens)
from vllm.entrypoints.utils import _validate_truncation_size
from vllm.inputs import PromptType, SingletonPrompt, TextPrompt, TokensPrompt
from vllm.inputs.parse import parse_and_batch_prompt
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.guided_decoding.guided_fields import (
    GuidedDecodingRequest, LLMGuidedOptions)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.outputs import (ClassificationRequestOutput, EmbeddingRequestOutput,
                          PoolingRequestOutput, RequestOutput,
                          ScoringRequestOutput)
from vllm.pooling_params import PoolingParams
from vllm.prompt_adapter.request import PromptAdapterRequest
from vllm.sampling_params import (GuidedDecodingParams, RequestOutputKind, SamplingParams)
from vllm.transformers_utils.tokenizer import (AnyTokenizer, MistralTokenizer, get_cached_tokenizer)
from vllm.usage.usage_lib import UsageContext
from vllm.utils import Counter, Device, deprecate_kwargs, is_list_of

from .generator_engine import GeneratorLLMEngine
from .generator_engine_v1 import GeneratorLLMEngineV1
from .verifier_engine import VerifierLLMEngine

from .reward_utils import prepare_input, sigmoid

import torch.cuda.nvtx as nvtx

logger = init_logger(__name__)

# Custom synchronous LLM wrapper
class TTSLLM(LLM):
    def __init__(
        self,
        model: str,
        *,
        task: TaskOption = "auto",
        tokenizer: Optional[str] = None,
        tokenizer_mode: TokenizerMode = "auto",
        skip_tokenizer_init: bool = False,
        trust_remote_code: bool = False,
        allowed_local_media_path: str = "",
        tensor_parallel_size: int = 1,
        dtype: ModelDType = "auto",
        quantization: Optional[QuantizationMethods] = None,
        revision: Optional[str] = None,
        tokenizer_revision: Optional[str] = None,
        seed: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        swap_space: float = 4,
        cpu_offload_gb: float = 0,
        enforce_eager: bool = False,
        max_seq_len_to_capture: int = 8192,
        disable_custom_all_reduce: bool = False,
        disable_async_output_proc: bool = False,
        hf_token: Optional[Union[bool, str]] = None,
        hf_overrides: Optional[HfOverrides] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        override_pooler_config: Optional[PoolerConfig] = None,
        compilation_config: Optional[Union[int, dict[str, Any]]] = None,
        # New parameters
        spec_beam_extension: bool = False,
        prefix_aware_scheduling: bool = False,
        relaytts_mode: Optional[str] = None,
        resident_prefix_layers: int = 0,
        relaytts_initial_pack_token_limit: Optional[int] = None,
        **kwargs,
    ) -> None:
        """LLM constructor."""

        if "disable_log_stats" not in kwargs:
            kwargs["disable_log_stats"] = True

        if "worker_cls" in kwargs:
            worker_cls = kwargs["worker_cls"]
            # if the worker_cls is not qualified string name,
            # we serialize it using cloudpickle to avoid pickling issues
            if isinstance(worker_cls, type):
                kwargs["worker_cls"] = cloudpickle.dumps(worker_cls)

        if hf_overrides is None:
            hf_overrides = {}

        if compilation_config is not None:
            if isinstance(compilation_config, int):
                compilation_config_instance = CompilationConfig(
                    level=compilation_config)
            elif isinstance(compilation_config, dict):
                predicate = lambda x: is_init_field(CompilationConfig, x[0])
                compilation_config_instance = CompilationConfig(
                    **dict(filter(predicate, compilation_config.items())))
            else:
                compilation_config_instance = compilation_config
        else:
            compilation_config_instance = CompilationConfig()

        requested_batch_tokens = kwargs.get("max_num_batched_tokens")
        engine_args = EngineArgs(
            model=model,
            task=task,
            tokenizer=tokenizer,
            tokenizer_mode=tokenizer_mode,
            skip_tokenizer_init=skip_tokenizer_init,
            trust_remote_code=trust_remote_code,
            allowed_local_media_path=allowed_local_media_path,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            quantization=quantization,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            swap_space=swap_space,
            cpu_offload_gb=cpu_offload_gb,
            enforce_eager=enforce_eager,
            max_seq_len_to_capture=max_seq_len_to_capture,
            disable_custom_all_reduce=disable_custom_all_reduce,
            disable_async_output_proc=disable_async_output_proc,
            hf_token=hf_token,
            hf_overrides=hf_overrides,
            mm_processor_kwargs=mm_processor_kwargs,
            override_pooler_config=override_pooler_config,
            compilation_config=compilation_config_instance,
            **kwargs,
        )

        # Create the Engine (autoselects V0 vs V1)
        if task == 'generate' or task == 'auto': 
            # Check if we should use V1 engine
            import vllm.envs as envs
            if envs.VLLM_USE_V1 and GeneratorLLMEngineV1 is not None:
                engine_cls = GeneratorLLMEngineV1
                logger.info(f"Using V1 engine with speculative beam extension: {spec_beam_extension}")
            else:
                engine_cls = GeneratorLLMEngine
                logger.info(f"Using V0 engine with speculative beam extension: {spec_beam_extension}")
        else:
            engine_cls = VerifierLLMEngine
            engine_cls.relaytts_pack_token_limit = requested_batch_tokens
        logger.info(f"Prefix-aware scheduling enabled: {prefix_aware_scheduling}")
        self.llm_engine = engine_cls.from_engine_args(
            engine_args=engine_args, usage_context=UsageContext.LLM_CLASS)
        self.relaytts_mode = relaytts_mode
        self.relaytts_residency_revision = -1
        if relaytts_mode is not None and relaytts_mode != "relay":
            raise ValueError(f"unsupported RelayTTS mode: {relaytts_mode}")
        if relaytts_mode == "relay":
            vllm_model = self._get_vllm_model()
            if not hasattr(vllm_model, "enable_weight_relay"):
                raise RuntimeError(
                    "loaded vLLM verifier model does not support weight relay"
                )
            self.relaytts_initialization = vllm_model.enable_weight_relay(
                int(resident_prefix_layers)
            )
            self.relaytts_residency_revision = 0
            if relaytts_initial_pack_token_limit is not None:
                self.set_pack_token_limit(
                    int(relaytts_initial_pack_token_limit), revision=0
                )
        if spec_beam_extension and isinstance(self.llm_engine, (GeneratorLLMEngine, GeneratorLLMEngineV1)):
            self.llm_engine.enable_spec_beam_extension()
        # if prefix_aware_scheduling:
        #     [scheduler.enable_prefix_aware_scheduling() for scheduler in self.llm_engine.scheduler]
        self.engine_class = type(self.llm_engine)

        self.request_counter = Counter()
        self.default_sampling_params: Union[dict[str, Any], None] = None
        self.model_path = model  # Store the model path for score_outputs dispatch

    def _get_vllm_model(self):
        executor = self.llm_engine.model_executor
        worker_wrapper = executor.driver_worker
        worker = getattr(worker_wrapper, "worker", worker_wrapper)
        return worker.model_runner.model

    def runtime_info(self) -> dict[str, Any]:
        """Return the backend and memory contract used by this model worker."""
        backend = (
            "v0" if isinstance(self.llm_engine, GeneratorLLMEngine)
            else "v1" if isinstance(self.llm_engine, GeneratorLLMEngineV1)
            else "verifier_v0"
        )
        info: dict[str, Any] = {
            "backend": backend,
            "engine_class": type(self.llm_engine).__name__,
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated()),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved()),
        }
        if backend in {"v0", "v1"}:
            info["sbe_enabled"] = bool(
                getattr(self.llm_engine, "spec_beam_extension_enabled", False)
            )
        if backend == "v0":
            worker_wrapper = self.llm_engine.model_executor.driver_worker
            worker = getattr(worker_wrapper, "worker", worker_wrapper)
            block_bytes = int(worker.get_cache_block_size_bytes())
            num_blocks = int(self.llm_engine.cache_config.num_gpu_blocks or 0)
            info.update({
                "kv_block_bytes": block_bytes,
                "kv_num_blocks": num_blocks,
                "kv_capacity_bytes": block_bytes * num_blocks,
            })
        return info

    def set_resident_prefix_layers(self, layers: int, *, revision: int):
        if self.relaytts_mode != "relay":
            raise RuntimeError("verifier was not initialized in relay mode")
        result = self._get_vllm_model().set_resident_prefix_layers(
            int(layers), revision=int(revision)
        )
        self.relaytts_residency_revision = max(
            self.relaytts_residency_revision, int(revision)
        )
        return result

    def set_pack_token_limit(self, token_limit: int, *, revision: int):
        token_limit = int(token_limit)
        scheduler_config = self.llm_engine.scheduler_config
        capacity = int(scheduler_config.max_num_encoder_input_tokens)
        if token_limit > capacity:
            raise ValueError(
                f"verifier pack limit {token_limit} exceeds capacity {capacity}"
            )
        previous = int(scheduler_config.max_num_batched_tokens)
        scheduler_config.max_num_batched_tokens = token_limit
        for scheduler in getattr(self.llm_engine, "scheduler", []):
            scheduler.scheduler_config.max_num_batched_tokens = token_limit
        return {
            "applied": token_limit != previous,
            "revision": int(revision),
            "previous_pack_token_limit": previous,
            "pack_token_limit": token_limit,
        }

    def generate_text(self, prompts, **kwargs):
        assert isinstance(self.llm_engine, (GeneratorLLMEngine, GeneratorLLMEngineV1)), "GeneratorLLMEngine or GeneratorLLMEngineV1 is required for generate_text"
        self._reset_scheduler_telemetry()
        request_outputs = self.generate(prompts, **kwargs)
        self.last_generate_metrics = self._scheduler_telemetry()
        return request_outputs

    def _reset_scheduler_telemetry(self):
        reset = getattr(self.llm_engine, "reset_scheduler_telemetry", None)
        if callable(reset):
            reset()
        for scheduler in getattr(self.llm_engine, "scheduler", []):
            if hasattr(scheduler, "reset_telemetry"):
                scheduler.reset_telemetry()

    def _scheduler_telemetry(self):
        snapshot = getattr(
            self.llm_engine, "scheduler_telemetry_snapshot", None
        )
        if callable(snapshot):
            return snapshot()
        snapshots = [
            scheduler.telemetry_snapshot()
            for scheduler in getattr(self.llm_engine, "scheduler", [])
            if hasattr(scheduler, "telemetry_snapshot")
        ]
        if len(snapshots) == 1:
            return snapshots[0]
        return {"virtual_engines": snapshots}

    def _reset_relay_telemetry(self):
        model = self._get_vllm_model()
        reset = getattr(model, "reset_relay_telemetry", None)
        if callable(reset):
            reset()

    def _relay_telemetry(self):
        model = self._get_vllm_model()
        snapshot = getattr(model, "relay_telemetry_snapshot", None)
        return snapshot() if callable(snapshot) else {"enabled": False}

    def reset_benchmark_state(
        self,
        *,
        resident_prefix_layers: int | None = None,
        pack_token_limit: int | None = None,
        revision: int = 0,
    ):
        """Clear request-local state after warmup while keeping kernels warm."""
        result = {"status": "reset"}
        if hasattr(self, "reset_prefix_cache"):
            result["prefix_cache"] = self.reset_prefix_cache()
        self._reset_scheduler_telemetry()
        self._reset_relay_telemetry()
        getattr(self, "_prepared_score_batches", {}).clear()
        if self.relaytts_mode == "relay" and resident_prefix_layers is not None:
            result["residency"] = self.set_resident_prefix_layers(
                int(resident_prefix_layers), revision=int(revision)
            )
        if pack_token_limit is not None:
            result["pack"] = self.set_pack_token_limit(
                int(pack_token_limit), revision=int(revision)
            )
        return result

    def _validate_and_add_requests(
        self,
        prompts: Union[PromptType, Sequence[PromptType]],
        params: Union[SamplingParams, Sequence[SamplingParams], PoolingParams,
                      Sequence[PoolingParams]],
        *,
        use_tqdm: Union[bool, Callable[..., tqdm]] = True,
        lora_request: Optional[Union[Sequence[LoRARequest], LoRARequest]],
        prompt_adapter_request: Optional[PromptAdapterRequest],
        tokenization_kwargs: Optional[dict[str, Any]] = None,
        guided_options: Optional[GuidedDecodingRequest] = None,
        priority: Optional[list[int]] = None,
    ) -> None:
        if priority is not None:
            # For V1 engine, priority handling might be different
            if hasattr(self.llm_engine, 'scheduler'):
                for scheduler in self.llm_engine.scheduler:
                    scheduler.scheduler_config.policy = "priority"
        super()._validate_and_add_requests(
            prompts=prompts,
            params=params,
            use_tqdm=use_tqdm,
            lora_request=lora_request,
            prompt_adapter_request=prompt_adapter_request,
            guided_options=guided_options,
            tokenization_kwargs=tokenization_kwargs,
            priority=priority)
        if priority is not None and hasattr(self.llm_engine, 'scheduler'):
            for scheduler in self.llm_engine.scheduler:
                # sort the requests by priority
                requests = scheduler.waiting
                scheduler.waiting = deque(sorted(requests, key=lambda x: x.priority))
    
    def encode(
        self,
        prompts: Union[Union[PromptType, Sequence[PromptType]],
                       Optional[Union[str, list[str]]]] = None,
        pooling_params: Optional[Union[PoolingParams,
                                       Sequence[PoolingParams]]] = None,
        prompt_token_ids: Optional[Union[list[int], list[list[int]]]] = None,
        truncate_prompt_tokens: Optional[int] = None,
        use_tqdm: Union[bool, Callable[..., tqdm]] = True,
        lora_request: Optional[Union[list[LoRARequest], LoRARequest]] = None,
        prompt_adapter_request: Optional[PromptAdapterRequest] = None,
        priority: Optional[list[int]] = None,
    ) -> list[PoolingRequestOutput]:
        runner_type = self.llm_engine.model_config.runner_type
        if runner_type != "pooling":
            messages = ["LLM.encode() is only supported for pooling models."]

            supported_runner_types = self.llm_engine.model_config \
                .supported_runner_types
            if "pooling" in supported_runner_types:
                messages.append(
                    "Your model supports the 'pooling' runner, but is "
                    f"currently initialized for the '{runner_type}' runner. "
                    "Please initialize vLLM using `--task embed`, "
                    "`--task classify`, `--task score` etc.")

            raise ValueError(" ".join(messages))

        if prompt_token_ids is not None:
            parsed_prompts = self._convert_v1_inputs(
                prompts=cast(Optional[Union[str, list[str]]], prompts),
                prompt_token_ids=prompt_token_ids,
            )
        else:
            parsed_prompts = cast(Union[PromptType, Sequence[PromptType]],
                                  prompts)

        if pooling_params is None:
            # Use default pooling params.
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, PoolingParams):
            pooling_params.verify(self.llm_engine.model_config)
        else:
            for pooling_param in pooling_params:
                pooling_param.verify(self.llm_engine.model_config)

        tokenization_kwargs: dict[str, Any] = {}
        _validate_truncation_size(self.llm_engine.model_config.max_model_len,
                                  truncate_prompt_tokens, tokenization_kwargs)

        self._validate_and_add_requests(
            prompts=parsed_prompts,
            params=pooling_params,
            use_tqdm=use_tqdm,
            lora_request=lora_request,
            tokenization_kwargs=tokenization_kwargs,
            prompt_adapter_request=prompt_adapter_request,
            priority=priority,
        )

        outputs = self._run_engine(use_tqdm=use_tqdm)
        return self.engine_class.validate_outputs(outputs,
                                                  PoolingRequestOutput)


    def score_outputs(self, questions, outputs, system_prompt, **kwargs):
        """Prepare and score through the same path used by two-phase search."""
        prepared = self.prepare_score_outputs(
            questions, outputs, system_prompt, **kwargs
        )
        return self.score_prepared_outputs(prepared["handle"])

    def prepare_score_outputs(
        self, questions, outputs, system_prompt, **kwargs
    ):
        """Tokenize a verifier batch once and retain it for later execution."""
        started = time.perf_counter()
        model_name = Path(self.model_path).name
        if self.model_path == "peiyi9979/math-shepherd-mistral-7b-prm" or model_name == "math-shepherd-mistral-7b-prm":
            batch = self._prepare_outputs_math_shepherd(
                questions, outputs, system_prompt, **kwargs
            )
        elif self.model_path in [
            "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
            "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B"
        ] or model_name in [
            "Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
            "Skywork-o1-Open-PRM-Qwen-2.5-7B",
        ]:
            batch = self._prepare_outputs_skywork(
                questions, outputs, system_prompt, **kwargs
            )
        else:
            raise NotImplementedError(f"score_outputs not implemented for model_path: {self.model_path}")

        parent_ids = batch.pop("parent_ids")
        input_token_counts = [len(values) for values in batch["input_ids"]]
        parent_token_counts = []
        parent_positions = {}
        for parent_id, token_count in zip(
            parent_ids, input_token_counts, strict=True
        ):
            try:
                position = parent_positions[parent_id]
            except KeyError:
                position = len(parent_token_counts)
                parent_positions[parent_id] = position
                parent_token_counts.append(0)
            parent_token_counts[position] += token_count
        metrics = {
            "num_candidates": len(input_token_counts),
            "full_tokens": sum(input_token_counts),
            "input_token_counts": input_token_counts,
            # Verifier prefix caching is disabled in the fair production
            # configs, so every tokenizer-produced token is a cache miss.
            "prefix_hit_tokens": 0,
            "new_tokens_by_parent": parent_token_counts,
            "num_parent_groups": len(parent_token_counts),
            "prefix_lookup": "disabled",
            "preparation_s": time.perf_counter() - started,
        }
        handle = uuid4().hex
        batches = getattr(self, "_prepared_score_batches", None)
        if batches is None:
            batches = {}
            self._prepared_score_batches = batches
        batches[handle] = (batch, metrics)
        return {"handle": handle, "metrics": dict(metrics)}

    def score_prepared_outputs(self, handle):
        batches = getattr(self, "_prepared_score_batches", {})
        try:
            batch, metrics = batches.pop(handle)
        except KeyError as exc:
            raise KeyError(f"unknown or consumed score handle: {handle}") from exc
        self.last_score_metrics = dict(metrics)
        self._reset_scheduler_telemetry()
        self._reset_relay_telemetry()
        if batch["kind"] == "math_shepherd":
            request_outputs = self.encode(batch["prompts"], **batch["kwargs"])
            scores = (
                [[output.outputs.data[:, 0].tolist()] for output in request_outputs]
                if batch["prompts"]
                else []
            )
        elif batch["kind"] == "skywork":
            rewards = self.encode(batch["prompts"])
            scores = self._skywork_scores(
                rewards, batch["reward_flags"], batch["boundaries"]
            )
        else:
            raise ValueError(f"unknown prepared score kind: {batch['kind']}")
        self.last_score_metrics["scheduler"] = self._scheduler_telemetry()
        self.last_score_metrics["relay"] = self._relay_telemetry()
        return scores

    def _prepare_outputs_math_shepherd(
        self, questions, outputs, system_prompt, **kwargs
    ):
        parent_ids = kwargs.pop("parent_ids", None)
        inputs_for_prm = []
        flat_parent_ids = []
        tokenizer = self.get_tokenizer()
        if parent_ids is None:
            parent_ids = list(range(len(questions)))
        for question, output, parent_id in zip(
            questions, outputs, parent_ids, strict=True
        ):
            prompt = system_prompt + "\n" + question + "\n"
            special_outputs = [o.replace("\n\n", " ки\n\n") for o in output]
            special_outputs = [
                o + " ки" if o[-2:] != "\n\n" else o for o in special_outputs
            ]
            special_outputs = [f"{prompt} {o}" for o in special_outputs]
            special_outputs = [TokensPrompt(prompt_token_ids=tokenizer.encode(o, truncation=True, max_length=4096)) for o in special_outputs]
            inputs_for_prm.extend(special_outputs)
            flat_parent_ids.extend([parent_id] * len(output))
        return {
            "kind": "math_shepherd",
            "prompts": inputs_for_prm,
            "input_ids": [item["prompt_token_ids"] for item in inputs_for_prm],
            "parent_ids": flat_parent_ids,
            "kwargs": kwargs,
        }

    def _prepare_outputs_skywork(self, questions, outputs, _, **kwargs):
        parent_ids = kwargs.pop("parent_ids", None)
        tokenizer = self.get_tokenizer()
        flat_input_ids = []
        flat_reward_flags = []
        flat_parent_ids = []
        boundaries = []  # (num_outputs for each question)
        if parent_ids is None:
            parent_ids = list(range(len(questions)))
        for question, output, parent_id in zip(
            questions, outputs, parent_ids, strict=True
        ):
            processed_data = [prepare_input(question, o, tokenizer=tokenizer, step_token="\n\n") for o in output]
            input_ids, steps, reward_flags = zip(*processed_data)
            flat_input_ids.extend(input_ids)
            flat_reward_flags.extend(reward_flags)
            flat_parent_ids.extend([parent_id] * len(output))
            boundaries.append(len(output))
        prompts = [TokensPrompt(prompt_token_ids=input_id) for input_id in flat_input_ids]
        return {
            "kind": "skywork",
            "prompts": prompts,
            "input_ids": flat_input_ids,
            "reward_flags": flat_reward_flags,
            "boundaries": boundaries,
            "parent_ids": flat_parent_ids,
        }

    @staticmethod
    def _skywork_scores(rewards, flat_reward_flags, boundaries):
        all_scores = []
        idx = 0
        for num_outputs in boundaries:
            step_rewards = []
            for _ in range(num_outputs):
                reward = rewards[idx]
                reward_flag = flat_reward_flags[idx]
                reward_embedding = reward.outputs.data.tolist()
                step_reward = []
                for i, flag in enumerate(reward_flag):
                    if flag == 1:
                        step_reward.append(sigmoid(reward_embedding[i][0]))
                step_rewards.append(step_reward)
                idx += 1
            all_scores.append(step_rewards)
        return all_scores
