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

import os
import re
# Reward models require V0. Generator workers may opt into V1 for kvcached.
os.environ.setdefault("VLLM_USE_V1", "0")
import logging
import multiprocessing as mp
from multiprocessing.connection import Connection, wait
import pickle
import signal
import traceback
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
import time
import torch
from vllm import SamplingParams

from relaytts.config import FastTTSConfig
from .tts_llm import TTSLLM

logger = logging.getLogger(__name__)


def _set_parent_death_signal() -> None:
    """Make a model worker terminate when its benchmark parent disappears."""
    if os.name != "posix":
        return
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        libc.prctl(1, signal.SIGTERM, 0, 0, 0)  # PR_SET_PDEATHSIG
    except (AttributeError, OSError):
        # The process-group cleanup remains the fallback on non-Linux hosts.
        logger.debug("Unable to set PR_SET_PDEATHSIG", exc_info=True)


def _descendant_pids(root_pid: int) -> list[int]:
    """Return live descendants without requiring an optional psutil package."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            status = Path(f"/proc/{entry}/status").read_text()
            match = re.search(r"^PPid:\s+(\d+)$", status, re.MULTILINE)
            if match is not None:
                children.setdefault(int(match.group(1)), []).append(int(entry))
        except (FileNotFoundError, PermissionError):
            continue
    result: list[int] = []
    pending = [int(root_pid)]
    while pending:
        parent = pending.pop()
        for child in children.get(parent, ()):
            result.append(child)
            pending.append(child)
    return result


def _signal_descendants(root_pid: int, sig: int) -> None:
    for child_pid in reversed(_descendant_pids(root_pid)):
        try:
            os.kill(child_pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _shutdown_vllm_engine(model: Any) -> None:
    """Close vLLM resources across V0 and V1 engine implementations."""
    engine = getattr(model, "llm_engine", None)
    if engine is None:
        return
    shutdown = getattr(engine, "shutdown", None)
    if callable(shutdown):
        shutdown()
        return
    # vLLM V1 exposes the lifecycle on the EngineCore client rather than on
    # LLMEngine itself. Without this call EngineCore survives its frontend.
    core = getattr(engine, "engine_core", None)
    shutdown = getattr(core, "shutdown", None)
    if callable(shutdown):
        shutdown()
        return
    executor = getattr(engine, "model_executor", None)
    shutdown = getattr(executor, "shutdown", None)
    if callable(shutdown):
        shutdown()


def _configure_sleep_backup_memory(
    enable_sleep_mode: bool,
    cumem_module: Any | None = None,
) -> bool:
    """Use pageable CPU backups when pinned offload exceeds MEMLOCK."""
    use_pinned = os.getenv(
        "RELAYTTS_OFFLOAD_PIN_MEMORY", "1"
    ).lower() not in ("0", "false", "no")
    if not enable_sleep_mode or use_pinned:
        return False
    if cumem_module is None:
        import vllm.device_allocator.cumem as cumem_module
    cumem_module.is_pin_memory_available = lambda: False
    return True


class BaseVLLMModelWrapper(ABC):
    """Base class for VLLM model wrappers."""
    
    def __init__(
        self,
        config: FastTTSConfig,
        enable_sleep_mode: bool = False,
        pressure_conn: Connection | None = None,
    ):
        self.config = config
        self.enable_sleep_mode = enable_sleep_mode
        self.pressure_conn = pressure_conn
        self.runtime_info: Dict[str, Any] = {}
            
        # Initialize model
        self.model = None
        self.process = None
        self._initialize_model()
        
    def _initialize_model(self):
        """Initialize the VLLM model."""
        if self.model_type == "generator":
            logger.info(f"Initializing {self.model_type} model: {self.config.generator_vllm_config['model']}")
        elif self.model_type == "verifier":
            logger.info(f"Initializing {self.model_type} model: {self.config.verifier_vllm_config['model']}")

        # If sleep mode is enabled, use a separate process
        # if self.enable_sleep_mode:
        self._initialize_model_in_process()
        # else:
            # self._initialize_model_direct()
        
    def _initialize_model_direct(self):
        """Initialize model directly in current process."""
        model_kwargs = self._get_model_kwargs()
        try:
            self.model = TTSLLM(**model_kwargs)
        except Exception as e:
            raise e
        logger.info(f"{self.model_type.capitalize()} model initialized successfully")
        
    def _initialize_model_in_process(self):
        """Initialize model in a separate process to avoid sleep mode conflicts."""
        # Use an explicit spawn context before creating either the pipe or the
        # process. Creating a Process under the default fork context and only
        # changing the global method afterwards leaves the first CUDA worker
        # forked from a process that already imported torch/vLLM.
        context = mp.get_context("spawn")
        self.parent_conn, child_conn = context.Pipe()
        self.process = context.Process(
            target=self._model_process_worker,
            args=(
                child_conn,
                self._get_model_kwargs(),
                self.model_type,
                self.pressure_conn,
            ),
        )
        previous_v1 = os.environ.get("VLLM_USE_V1")
        use_v1 = os.getenv("VLLM_USE_V1", "0").lower() in ("true", "1")
        os.environ["VLLM_USE_V1"] = "1" if use_v1 else "0"
        try:
            self.process.start()
            result = self._recv_worker("initialize")
            if result.get("error") or result.get("status") != "initialized":
                raise RuntimeError(
                    f"Failed to initialize {self.model_type} model: "
                    f"{result.get('error', result)}"
                )
            self.runtime_info = dict(result.get("runtime_info", {}))
        except BaseException:
            # Initialization failures are especially expensive for RelayTTS:
            # the child may already hold a full verifier CPU truth. Reap it
            # here so a retry cannot accumulate another copy.
            self._dispose_worker()
            raise
        finally:
            if previous_v1 is None:
                os.environ.pop("VLLM_USE_V1", None)
            else:
                os.environ["VLLM_USE_V1"] = previous_v1
        
        logger.info(f"{self.model_type.capitalize()} model initialized successfully in separate process")
        
    def _model_process_worker(
        self, conn, model_kwargs, model_type, pressure_conn=None
    ):
        """Worker process for model initialization and inference."""
        _set_parent_death_signal()
        model = None
        tokenizer = None
        try:
            import pycuda.driver as cuda

            pid = os.getpid()
            # Each process gets its own, separate CUDA context.
            current_context = cuda.Context.get_current()
            print(
                f"✅ Process PID: {pid}  |  "
                f"CUDA Context Object: {current_context}"
            )
            
            # vLLM 0.9.2 reward pooling is supported by V0 only. kvcached's
            # elastic KV integration targets V1, so only the generator opts in.
            use_v1 = os.getenv("VLLM_USE_V1", "0").lower() in ("true", "1")
            os.environ["VLLM_USE_V1"] = "1" if use_v1 else "0"
            enable_sleep_mode = model_kwargs.get('enable_sleep_mode', False)
            if _configure_sleep_backup_memory(enable_sleep_mode):
                logger.info(
                    "Using pageable CPU memory for vLLM sleep backups"
                )

            custom_relay_executor = bool(
                model_kwargs.pop("relaytts_custom_executor", False)
            )
            if (
                model_type == "verifier"
                and model_kwargs.get("task") == "classify"
                and not custom_relay_executor
            ):
                from vllm.model_executor.models import ModelRegistry

                ModelRegistry.register_model(
                    "MathShepherdForSequenceClassification",
                    "relaytts.models.math_shepherd_vllm:"
                    "MathShepherdForSequenceClassification",
                )
            if (
                model_type == "verifier"
                and model_kwargs.get("hf_overrides", {}).get(
                    "architectures"
                ) == ["SkyworkQwen2ForRewardModel"]
            ):
                from vllm.model_executor.models import ModelRegistry

                ModelRegistry.register_model(
                    "SkyworkQwen2ForRewardModel",
                    "relaytts.models.skywork_qwen_vllm:"
                    "SkyworkQwen2ForRewardModel",
                )
            
            if custom_relay_executor:
                from relaytts.verifier import RelayedVerifierAdapter

                model = RelayedVerifierAdapter(**model_kwargs)
            else:
                model = TTSLLM(**model_kwargs)
            tokenizer = model.get_tokenizer()

            pressure_state = {"armed": None, "last": None}
            if model_type == "generator" and pressure_conn is not None:
                from kvcached.pressure import set_memory_pressure_handler

                def recover_memory_pressure(error):
                    plan = pressure_state.pop("armed", None)
                    if plan is None:
                        return {"handled": False, "status": "not_armed"}
                    started = time.perf_counter()
                    result = {
                        "handled": False,
                        "status": "failed",
                        "revision": int(plan["revision"]),
                        "resident_prefix_layers": int(
                            plan["resident_prefix_layers"]
                        ),
                        "generator_kv_limit_bytes": int(
                            plan["generator_kv_limit_bytes"]
                        ),
                        "trigger": str(error),
                    }
                    try:
                        pressure_conn.send({
                            "action": "set_resident_prefix_layers",
                            "layers": result["resident_prefix_layers"],
                            "revision": result["revision"],
                        })
                        if not pressure_conn.poll(30.0):
                            raise TimeoutError(
                                "verifier pressure transition timed out"
                            )
                        verifier_result = pressure_conn.recv()
                        if verifier_result.get("error"):
                            raise RuntimeError(verifier_result["error"])
                        result["residency"] = verifier_result["result"]

                        from kvcached.control import set_instance_memory_limit

                        kv_result = set_instance_memory_limit(
                            result["generator_kv_limit_bytes"],
                            revision=result["revision"],
                        )
                        if kv_result.get("status") != "applied":
                            raise RuntimeError(
                                f"generator KV transition failed: {kv_result}"
                            )
                        result.update({
                            "handled": True,
                            "status": "applied",
                            "kv": kv_result,
                        })
                    except Exception as transition_error:
                        result["error"] = repr(transition_error)
                    result["transition_seconds"] = (
                        time.perf_counter() - started
                    )
                    pressure_state["last"] = result
                    return result

                set_memory_pressure_handler(recover_memory_pressure)
            
            if enable_sleep_mode:
                model.sleep()
            runtime_info = (
                model.runtime_info() if hasattr(model, "runtime_info") else {}
            )
            conn.send({
                'status': 'initialized',
                'runtime_info': runtime_info,
            })
            
            # Keep the process alive and handle requests
            while True:
                try:
                    ready = (
                        wait((conn, pressure_conn))
                        if model_type == "verifier" and pressure_conn is not None
                        else (conn,)
                    )
                    source = ready[0]
                    request = source.recv()
                    if source is pressure_conn:
                        try:
                            if request.get("action") != "set_resident_prefix_layers":
                                raise ValueError(
                                    "unsupported pressure control action"
                                )
                            result = model.set_resident_prefix_layers(
                                int(request["layers"]),
                                revision=int(request["revision"]),
                            )
                            source.send({"result": result})
                        except Exception as pressure_error:
                            source.send({
                                "error": (
                                    f"{pressure_error}\n"
                                    f"{traceback.format_exc()}"
                                )
                            })
                        continue
                    if request.get('action') == 'shutdown':
                        break
                    elif request.get('action') == 'generate':
                        if enable_sleep_mode:
                            # Enhanced memory management for wake up
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()  # Ensure all operations complete
                            model.wake_up()
                        result = model.generate_text(
                            request['prompts'], 
                            **request.get('kwargs', {})
                        )
                        if enable_sleep_mode:
                            model.sleep()
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()
                        generate_metrics = dict(getattr(
                            model, 'last_generate_metrics', {}
                        ))
                        pressure_result = pressure_state.pop("last", None)
                        if pressure_result is not None:
                            generate_metrics["memory_pressure"] = pressure_result
                        elif pressure_state.get("armed") is not None:
                            generate_metrics["memory_pressure"] = {
                                "handled": False,
                                "status": "not_triggered",
                            }
                        pressure_state["armed"] = None
                        conn.send({
                            'result': result,
                            'generate_metrics': generate_metrics,
                        })
                    elif request.get('action') == 'arm_memory_pressure':
                        pressure_state["armed"] = dict(request["plan"])
                        pressure_state["last"] = None
                        conn.send({"status": "armed"})
                    elif request.get('action') == 'score':
                        if enable_sleep_mode:
                            # Enhanced memory management for wake up
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()
                            model.wake_up()
                        result = model.score_outputs(
                            request['questions'], 
                            request['outputs'], 
                            request.get('system_prompt', ''),
                            **request.get('kwargs', {})
                        )
                        if enable_sleep_mode:
                            model.sleep()
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()
                        conn.send({
                            'result': result,
                            'score_metrics': getattr(model, 'last_score_metrics', {}),
                        })
                    elif request.get('action') == 'prepare_score':
                        result = model.prepare_score_outputs(
                            request['questions'],
                            request['outputs'],
                            request.get('system_prompt', ''),
                            **request.get('kwargs', {})
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'score_prepared':
                        if enable_sleep_mode:
                            model.wake_up()
                        result = model.score_prepared_outputs(
                            request['handle']
                        )
                        if enable_sleep_mode:
                            model.sleep()
                        conn.send({
                            'result': result,
                            'score_metrics': getattr(
                                model, 'last_score_metrics', {}
                            ),
                        })
                    elif request.get('action') == 'set_kv_memory_limit':
                        from kvcached.control import set_instance_memory_limit
                        result = set_instance_memory_limit(
                            request['limit_bytes'],
                            revision=request['revision'],
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'reset_prefix_cache':
                        result = model.reset_prefix_cache()
                        conn.send({'result': result})
                    elif request.get('action') == 'reset_benchmark_state':
                        pressure_state["armed"] = None
                        pressure_state["last"] = None
                        kwargs = request.get("kwargs", {})
                        if hasattr(model, "reset_benchmark_state"):
                            result = model.reset_benchmark_state(**kwargs)
                        elif model_type == "generator" and hasattr(
                            model, "reset_prefix_cache"
                        ):
                            result = {
                                "status": "reset",
                                "prefix_cache": model.reset_prefix_cache(),
                            }
                        else:
                            result = {"status": "reset"}
                        conn.send({'result': result})
                    elif request.get('action') == 'set_resident_prefix_layers':
                        if not hasattr(model, 'set_resident_prefix_layers'):
                            raise RuntimeError(
                                "verifier does not support residency transitions"
                            )
                        result = model.set_resident_prefix_layers(
                            int(request['layers']),
                            revision=int(request['revision']),
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'set_pack_token_limit':
                        if not hasattr(model, 'set_pack_token_limit'):
                            raise RuntimeError(
                                "verifier does not support pack transitions"
                            )
                        result = model.set_pack_token_limit(
                            int(request['token_limit']),
                            revision=int(request['revision']),
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'get_tokenizer_info':
                        # Send basic tokenizer info
                        tokenizer_info = {
                            'name': getattr(tokenizer, 'name_or_path', 'unknown'),
                            'vocab_size': getattr(tokenizer, 'vocab_size', 0)
                        }
                        conn.send({'tokenizer_info': tokenizer_info})
                    elif request.get('action') == 'apply_chat_template':
                        result = tokenizer.apply_chat_template(
                            request['conversations'],
                            add_generation_prompt=request.get('add_generation_prompt', True),
                            continue_final_message=request.get('continue_final_message', False),
                            tokenize=request.get('tokenize', False)
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'tokenize':
                        tokens = tokenizer.tokenize(request['text'])
                        conn.send({'tokens': tokens})
                    elif request.get('action') == 'encode':
                        token_ids = tokenizer.encode(request['text'])
                        conn.send({'token_ids': token_ids})
                    elif request.get('action') == 'decode':
                        text = tokenizer.decode(request['token_ids'])
                        conn.send({'text': text})
                except EOFError:
                    break
                    
        except Exception as e:
            try:
                conn.send({'error': f"{e}\n{traceback.format_exc()}"})
            except (BrokenPipeError, EOFError, OSError):
                logger.debug("Parent disappeared while reporting worker error")
        finally:
            # vLLM V1 owns an EngineCore process. Explicitly shut it down;
            # relying on object finalizers leaves that child orphaned when a
            # benchmark is interrupted between configurations.
            if model is not None:
                try:
                    _shutdown_vllm_engine(model)
                except Exception:
                    logger.warning("Error shutting down vLLM engine", exc_info=True)
            try:
                from kvcached.integration.vllm.interfaces import shutdown_kvcached

                shutdown_kvcached()
            except (ImportError, RuntimeError, OSError):
                logger.debug("kvcached shutdown skipped", exc_info=True)
            del tokenizer
            del model
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception:
                    logger.debug("CUDA cleanup failed during worker exit", exc_info=True)
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    dist.destroy_process_group()
            except Exception:
                logger.debug(
                    "Distributed process-group cleanup failed", exc_info=True
                )
            try:
                conn.close()
            except (OSError, EOFError):
                pass
            # This is a dedicated CUDA worker.  After explicit vLLM and
            # distributed teardown, normal CPython finalization may revisit
            # vLLM's pluggable allocator (notably after V0 sleep/offload) and
            # attempt to free pointers owned by a different allocator.  That
            # produces a late abort after a successful benchmark and can make
            # the runner mistake cleanup failure for a usable process.  The
            # parent owns retries and descendant reaping, so terminate this
            # worker without running Python-level CUDA finalizers.
            os._exit(0)
        
    @property
    @abstractmethod
    def model_type(self) -> str:
        """Return the model type (generator or verifier)."""
        pass
        
    @abstractmethod
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model initialization arguments."""
        pass
        
    def get_tokenizer(self):
        """Get the tokenizer from the model."""
        if self.process:
            # For process-based models, we need to get tokenizer info through the process
            # Since we can't directly access the tokenizer, we'll create a simple wrapper
            # that can handle basic tokenization needs
            return ProcessTokenizerWrapper(self)
        return self.model.get_tokenizer()
        
    def get_tokenizer_info(self):
        """Get tokenizer information for process-based models."""
        if self.process:
            self.parent_conn.send({'action': 'get_tokenizer_info'})
            result = self._recv_worker("get_tokenizer_info")
            return result.get('tokenizer_info')
        return None
        
    def wake_up(self):
        """Wake up the model if it's in sleep mode."""
        if self.process:
            # Send wake up command to process
            self.parent_conn.send({'action': 'wake_up'})
            _ = self._recv_worker("wake_up")
        elif self.model and hasattr(self.model, 'wake_up'):
            self.model.wake_up()
            
    def sleep(self):
        """Put the model to sleep to save memory."""
        if self.process:
            # Send sleep command to process
            self.parent_conn.send({'action': 'sleep'})
            _ = self._recv_worker("sleep")
        elif self.model and hasattr(self.model, 'sleep'):
            self.model.sleep()
            
    def shutdown(self):
        """Shutdown the model gracefully."""
        if self.process:
            try:
                # Send shutdown command to process
                self.parent_conn.send({'action': 'shutdown'})
                self.process.join(timeout=10)  # Add timeout
            except (BrokenPipeError, EOFError):
                # Process may have already terminated
                pass
            finally:
                self._dispose_worker()
        elif self.model:
            del self.model
            self.model = None
        logger.info(f"{self.model_type.capitalize()} model shutdown complete")

    def _dispose_worker(self) -> None:
        """Terminate/reap a worker and close its IPC endpoint exactly once."""
        process = self.process
        if process is not None:
            try:
                started = getattr(process, "_popen", None) is not None
                if started:
                    _signal_descendants(process.pid, signal.SIGTERM)
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)
                    _signal_descendants(process.pid, signal.SIGKILL)
                    if process.is_alive():
                        # A vLLM/CUDA teardown can ignore SIGTERM while blocked
                        # in a driver call. Do not leave that process holding
                        # model weights or shared-memory handles across retries.
                        process.kill()
                        process.join(timeout=5)
            finally:
                try:
                    process.close()
                except (AssertionError, ValueError):
                    pass
                self.process = None
        parent_conn = getattr(self, "parent_conn", None)
        if parent_conn is not None:
            try:
                parent_conn.close()
            finally:
                self.parent_conn = None
        pressure_conn = getattr(self, "pressure_conn", None)
        if pressure_conn is not None:
            try:
                pressure_conn.close()
            finally:
                self.pressure_conn = None

    def _worker_transport_error(self, action: str, error: Exception) -> RuntimeError:
        process = self.process
        if process is not None:
            process.join(timeout=0)
        pid = process.pid if process is not None else None
        exitcode = process.exitcode if process is not None else None
        return RuntimeError(
            f"{self.model_type} worker transport failed during {action}: "
            f"pid={pid}, exitcode={exitcode}, error={error!r}"
        )

    def _recv_worker(self, action: str, poll_seconds: float = 1.0) -> dict:
        """Receive a worker response without hanging after child death."""
        while True:
            if self.parent_conn.poll(poll_seconds):
                return self.parent_conn.recv()
            process = self.process
            if process is None:
                raise self._worker_transport_error(
                    action, EOFError("worker process reference is gone")
                )
            if not process.is_alive():
                process.join(timeout=0)
                raise self._worker_transport_error(
                    action,
                    EOFError(
                        f"worker exited with code {process.exitcode}"
                    ),
                )


class GeneratorVLLMModelWrapper(BaseVLLMModelWrapper):
    """VLLM model wrapper for generator models."""

    def __init__(
        self,
        config: FastTTSConfig,
        enable_sleep_mode: bool = False,
        pressure_conn: Connection | None = None,
    ) -> None:
        configured_limit = config.generator_vllm_config.get(
            "relaytts_initial_kv_limit_bytes"
        )
        self._initial_kv_limit_bytes = (
            int(configured_limit) if configured_limit is not None else None
        )
        self.initial_kv_limit_result: Dict[str, Any] = {}
        self.last_kv_limit_result: Dict[str, Any] = {}
        self.kv_limit_revision = 0
        super().__init__(config, enable_sleep_mode, pressure_conn)
        backend = self.runtime_info.get("backend")
        required_backend = os.getenv("RELAYTTS_REQUIRE_BACKEND")
        if required_backend and backend != required_backend:
            raise RuntimeError(
                f"generator backend is {backend!r}, required {required_backend!r}"
            )
        if config.spec_beam_extension and not self.runtime_info.get(
            "sbe_enabled", False
        ):
            raise RuntimeError("SBE was requested but is not active in the generator")
        if backend == "v0" and configured_limit is None:
            capacity = int(self.runtime_info.get("kv_capacity_bytes", 0))
            if capacity <= 0:
                raise RuntimeError("V0 generator did not report a KV capacity")
            self.last_kv_limit_result = {
                "status": "fixed_v0",
                "limit_bytes": capacity,
                "mapped_bytes": 0,
                "footprint_bytes": int(
                    self.runtime_info.get("cuda_reserved_bytes", 0)
                ),
                "revision": 0,
            }
        if backend == "v0" and configured_limit is not None:
            raise RuntimeError(
                "V0 uses its measured fixed KV capacity; remove "
                "relaytts_initial_kv_limit_bytes from the configuration"
            )
        if configured_limit is not None:
            self.initial_kv_limit_result = self.set_kv_memory_limit(
                int(configured_limit), revision=1
            )
            self.last_kv_limit_result = dict(self.initial_kv_limit_result)
            self.kv_limit_revision = 1
            status = self.initial_kv_limit_result.get("status")
            if status != "applied":
                raise RuntimeError(
                    "initial generator KV limit was not applied: "
                    f"{self.initial_kv_limit_result}"
                )
            logger.info(
                "Initial generator KV limit applied: %s",
                self.initial_kv_limit_result,
            )
    
    @property
    def model_type(self) -> str:
        return "generator"
        
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model initialization arguments for generator."""
        generator_config = dict(self.config.generator_vllm_config)
        generator_config.pop("relaytts_initial_kv_limit_bytes", None)
        generator_config.pop("relaytts_kv_limit_schedule_bytes", None)
        generator_config.pop("relaytts_step_token_tiers", None)
        return {
            **generator_config,
            "enable_sleep_mode": self.enable_sleep_mode,
            "spec_beam_extension": self.config.spec_beam_extension,
            "prefix_aware_scheduling": self.config.prefix_aware_scheduling,
        }

    def generate(self, prompts: List[str], **kwargs) -> List[Dict[str, Any]]:
        if self.process:
            # Send generate request to process
            self.parent_conn.send({
                'action': 'generate',
                'prompts': prompts,
                'kwargs': kwargs
            })
            result = self._recv_worker("generate")
            if result.get('error'):
                raise RuntimeError(f"Failed to generate: {result['error']}")
            self.last_generate_metrics = result.get('generate_metrics', {})
            pressure_result = self.last_generate_metrics.get("memory_pressure")
            if pressure_result and pressure_result.get("kv"):
                self.last_kv_limit_result = dict(pressure_result["kv"])
                self.kv_limit_revision = max(
                    self.kv_limit_revision,
                    int(pressure_result.get("revision", 0)),
                )
            if self.last_kv_limit_result:
                self.last_generate_metrics["kv_limit_control"] = dict(
                    self.last_kv_limit_result
                )
            return result['result']
        else:
            results = self.model.generate_text(prompts, **kwargs)
            self.last_generate_metrics = getattr(
                self.model, 'last_generate_metrics', {}
            )
            logger.info(f"Generator model generated {len(results)} results")
            return results

    def set_kv_memory_limit(self, limit_bytes: int, revision: int) -> Dict[str, Any]:
        """Apply a kvcached limit inside the process that owns the KV pools."""
        if self.runtime_info.get("backend") == "v0":
            current = int(self.last_kv_limit_result.get("limit_bytes", 0))
            if int(limit_bytes) != current:
                raise RuntimeError(
                    "vLLM V0 KV capacity is fixed after initialization"
                )
            return dict(self.last_kv_limit_result)
        if not self.process:
            from kvcached.control import set_instance_memory_limit
            result = set_instance_memory_limit(limit_bytes, revision=revision)
            self.last_kv_limit_result = dict(result)
            self.kv_limit_revision = max(self.kv_limit_revision, int(revision))
            return result
        self.parent_conn.send({
            'action': 'set_kv_memory_limit',
            'limit_bytes': int(limit_bytes),
            'revision': int(revision),
        })
        result = self._recv_worker("set_kv_memory_limit")
        if result.get('error'):
            raise RuntimeError(f"Failed to set generator KV limit: {result['error']}")
        self.last_kv_limit_result = dict(result['result'])
        self.kv_limit_revision = max(self.kv_limit_revision, int(revision))
        return result['result']

    def reset_prefix_cache(self) -> Any:
        """Release generator prefix blocks between independent requests."""
        if not self.process:
            return self.model.reset_prefix_cache()
        self.parent_conn.send({'action': 'reset_prefix_cache'})
        result = self._recv_worker("reset_prefix_cache")
        if result.get('error'):
            raise RuntimeError(
                f"Failed to reset generator prefix cache: {result['error']}"
            )
        return result.get('result')

    def reset_benchmark_state(self) -> Dict[str, Any]:
        if self.process:
            self.parent_conn.send({
                "action": "reset_benchmark_state",
                "kwargs": {},
            })
            response = self._recv_worker("reset_generator_state")
            if response.get("error"):
                raise RuntimeError(
                    f"Failed to reset generator state: {response['error']}"
                )
            result = dict(response.get("result", {}))
        else:
            result = dict(self.model.reset_benchmark_state())
        if self._initial_kv_limit_bytes is not None:
            revision = self.kv_limit_revision + 1
            result["kv"] = self.set_kv_memory_limit(
                self._initial_kv_limit_bytes, revision=revision
            )
        self.last_generate_metrics = {}
        return result

    def arm_memory_pressure(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Arm one RelayTTS transition for the next generate call."""
        if self.pressure_conn is None:
            return {"status": "unavailable", "reason": "no_pressure_channel"}
        if not self.process:
            raise RuntimeError("direct generator pressure control is unsupported")
        self.parent_conn.send({
            "action": "arm_memory_pressure",
            "plan": {
                "resident_prefix_layers": int(
                    plan["resident_prefix_layers"]
                ),
                "generator_kv_limit_bytes": int(
                    plan["generator_kv_limit_bytes"]
                ),
                "revision": int(plan["revision"]),
            },
        })
        result = self._recv_worker("arm_memory_pressure")
        if result.get("error"):
            raise RuntimeError(
                f"Failed to arm memory pressure: {result['error']}"
            )
        return result


class VerifierVLLMModelWrapper(BaseVLLMModelWrapper):
    """VLLM model wrapper for verifier models."""

    def __init__(self, *args, **kwargs) -> None:
        config = kwargs.get("config") or args[0]
        verifier_config = config.verifier_vllm_config
        self._initial_resident_prefix_layers = int(
            verifier_config.get("resident_prefix_layers", 0)
        )
        self._initial_pack_token_limit = int(
            verifier_config.get("max_num_batched_tokens", 0)
        )
        self._relaytts_control_revision = 0
        super().__init__(*args, **kwargs)
    
    @property
    def model_type(self) -> str:
        return "verifier"

    @property
    def resident_prefix_layers(self) -> Optional[int]:
        if self.config.verifier_vllm_config.get("relaytts_mode") != "relay":
            return None
        return int(self.config.verifier_vllm_config.get(
            "resident_prefix_layers", 0
        ))
        
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model initialization arguments for verifier."""
        verifier_name = os.path.basename(self.config.verifier_vllm_config["model"])
        verifier_config = dict(self.config.verifier_vllm_config)
        relaytts_mode = verifier_config.pop("relaytts_mode", None)
        relaytts_executor = verifier_config.pop("relaytts_executor", None)
        verifier_config.pop("relaytts_resident_schedule", None)
        pack_schedule = verifier_config.pop("relaytts_pack_schedule", None)
        verifier_config.pop("relaytts_planner_profile", None)
        verifier_config.pop("relaytts_freeze_round0_plan", None)
        verifier_config.pop("relaytts_gpu_memory_cap_bytes", None)
        verifier_config.pop("relaytts_planner_pack_token_tiers", None)
        resident_prefix_layers = verifier_config.pop(
            "resident_prefix_layers", 0
        )
        if relaytts_executor is not None and relaytts_executor != "parent_kv":
            raise ValueError(
                f"unsupported RelayTTS verifier executor: {relaytts_executor}"
            )
        if relaytts_executor == "parent_kv":
            if relaytts_mode != "relay":
                raise ValueError("parent-KV executor requires relay mode")
            return {
                **verifier_config,
                "relaytts_custom_executor": True,
                "resident_prefix_layers": resident_prefix_layers,
                "enable_sleep_mode": self.enable_sleep_mode,
            }
        is_math_shepherd = verifier_name == "math-shepherd-mistral-7b-prm"
        is_skywork_qwen = (
            verifier_name == "Skywork-o1-Open-PRM-Qwen-2.5-1.5B"
        )
        override_pooler_config = None
        task = "reward"
        if is_math_shepherd:
            # In vLLM 0.9.2, task="reward" exposes raw hidden states. Using
            # returned_token_ids=[648, 387] would therefore slice hidden
            # dimensions rather than the '+'/'-' vocabulary logits. Convert
            # the causal LM head to the equivalent one-logit classifier so
            # sigmoid(score) exactly matches softmax([logit('+'), logit('-')]).
            hf_overrides = dict(verifier_config.pop("hf_overrides", {}))
            hf_overrides.update({
                "architectures": [
                    "MathShepherdForSequenceClassification"
                ],
                "classifier_from_token": ["▁-", "▁+"],
                "method": "from_2_way_softmax",
            })
            verifier_config["hf_overrides"] = hf_overrides
            override_pooler_config = {
                "pooling_type": "STEP",
                "step_tag_id": 12902,
                "softmax": True,
            }
            task = "classify"
        elif is_skywork_qwen:
            hf_overrides = dict(verifier_config.pop("hf_overrides", {}))
            hf_overrides.update({
                "architectures": ["SkyworkQwen2ForRewardModel"],
            })
            verifier_config["hf_overrides"] = hf_overrides
        initial_pack_limit = None
        if relaytts_mode == "relay":
            initial_pack_limit = int(
                verifier_config.get("max_num_batched_tokens", 0)
            )
            if pack_schedule:
                # Profile the vLLM runner for the largest planned pack while
                # keeping the round-zero scheduler limit unchanged.
                verifier_config["max_num_batched_tokens"] = max(
                    initial_pack_limit,
                    *(int(limit) for limit in pack_schedule),
                )
        model_kwargs = {
            **verifier_config,
            "enable_sleep_mode": self.enable_sleep_mode,
            "prefix_aware_scheduling": self.config.prefix_aware_scheduling,
            "task": task,
            "override_pooler_config": override_pooler_config,
        }
        if relaytts_mode == "relay":
            model_kwargs.update({
                "relaytts_mode": "relay",
                "resident_prefix_layers": resident_prefix_layers,
                "relaytts_initial_pack_token_limit": initial_pack_limit,
            })
        return model_kwargs

    def set_resident_prefix_layers(
        self,
        layers: int,
        *,
        revision: int,
    ) -> Dict[str, Any]:
        if not self.process:
            result = self.model.set_resident_prefix_layers(
                layers,
                revision=revision,
            )
            actual_layers = int(result.get(
                "resident_prefix_layers", layers
            ))
            self.config.verifier_vllm_config["resident_prefix_layers"] = (
                actual_layers
            )
            self._relaytts_control_revision = max(
                self._relaytts_control_revision, int(revision)
            )
            return result
        self.parent_conn.send({
            'action': 'set_resident_prefix_layers',
            'layers': int(layers),
            'revision': int(revision),
        })
        result = self._recv_worker("set_resident_prefix_layers")
        if result.get('error'):
            raise RuntimeError(
                f"Failed to set verifier residency: {result['error']}"
            )
        actual_layers = int(result["result"].get(
            "resident_prefix_layers", layers
        ))
        self.config.verifier_vllm_config["resident_prefix_layers"] = (
            actual_layers
        )
        self._relaytts_control_revision = max(
            self._relaytts_control_revision, int(revision)
        )
        return result['result']

    def sync_memory_pressure(self, pressure_result: Dict[str, Any]) -> None:
        """Mirror a transition already applied through the worker channel."""
        if not pressure_result.get("residency"):
            return
        self.config.verifier_vllm_config["resident_prefix_layers"] = int(
            pressure_result["resident_prefix_layers"]
        )
        self._relaytts_control_revision = max(
            self._relaytts_control_revision,
            int(pressure_result.get("revision", 0)),
        )

    def set_pack_token_limit(
        self,
        token_limit: int,
        *,
        revision: int,
    ) -> Dict[str, Any]:
        if not self.process:
            result = self.model.set_pack_token_limit(
                token_limit,
                revision=revision,
            )
            self.config.verifier_vllm_config["max_num_batched_tokens"] = int(
                token_limit
            )
            self._relaytts_control_revision = max(
                self._relaytts_control_revision, int(revision)
            )
            return result
        self.parent_conn.send({
            'action': 'set_pack_token_limit',
            'token_limit': int(token_limit),
            'revision': int(revision),
        })
        result = self._recv_worker("set_pack_token_limit")
        if result.get('error'):
            raise RuntimeError(
                f"Failed to set verifier pack limit: {result['error']}"
            )
        self.config.verifier_vllm_config["max_num_batched_tokens"] = int(
            token_limit
        )
        self._relaytts_control_revision = max(
            self._relaytts_control_revision, int(revision)
        )
        return result['result']

    def reset_benchmark_state(self) -> Dict[str, Any]:
        revision = self._relaytts_control_revision + 1
        kwargs = {}
        if self.config.verifier_vllm_config.get("relaytts_mode") == "relay":
            online = bool(
                self.config.verifier_vllm_config.get(
                    "relaytts_planner_profile"
                )
            )
            kwargs = {
                # Online warmup establishes the first safe plan and warms any
                # resident copies. Preserve that allocation while clearing all
                # request-local caches; restoring the YAML bootstrap state
                # would immediately undo the warmup and force a huge H2D reload.
                "resident_prefix_layers": (
                    int(self.resident_prefix_layers)
                    if online
                    else self._initial_resident_prefix_layers
                ),
                "pack_token_limit": (
                    int(self.config.verifier_vllm_config[
                        "max_num_batched_tokens"
                    ])
                    if online
                    else self._initial_pack_token_limit
                ),
                "revision": revision,
            }
        if self.process:
            self.parent_conn.send({
                "action": "reset_benchmark_state",
                "kwargs": kwargs,
            })
            response = self._recv_worker("reset_verifier_state")
            if response.get("error"):
                raise RuntimeError(
                    f"Failed to reset verifier state: {response['error']}"
                )
            result = dict(response.get("result", {}))
        else:
            result = dict(self.model.reset_benchmark_state(**kwargs))
        if kwargs:
            self.config.verifier_vllm_config["resident_prefix_layers"] = int(
                kwargs["resident_prefix_layers"]
            )
            self.config.verifier_vllm_config["max_num_batched_tokens"] = int(
                kwargs["pack_token_limit"]
            )
        self._relaytts_control_revision = revision
        for attribute in (
            "_relaytts_active_request_id",
            "_relaytts_frozen_round0_plan",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)
        self.last_score_metrics = {}
        return result

    def score(self, questions: List[str], outputs: List[List[str]], **kwargs) -> List[List[float]]:
        prepared = self.prepare_score(questions, outputs, **kwargs)
        return self.score_prepared(prepared['handle'])

    def prepare_score(
        self,
        questions: List[str],
        outputs: List[List[str]],
        **kwargs,
    ) -> Dict[str, Any]:
        if self.process:
            try:
                self.parent_conn.send({
                    'action': 'prepare_score',
                    'questions': questions,
                    'outputs': outputs,
                    'system_prompt': self.config.system_prompt,
                    'kwargs': kwargs,
                })
                result = self._recv_worker("prepare_score")
            except (BrokenPipeError, EOFError, ConnectionResetError) as error:
                raise self._worker_transport_error(
                    "prepare_score", error
                ) from error
            if result.get('error'):
                raise RuntimeError(
                    f"Failed to prepare score batch: {result['error']}"
                )
            return result['result']
        return self.model.prepare_score_outputs(
            questions, outputs, self.config.system_prompt, **kwargs
        )

    def score_prepared(self, handle: str) -> List[List[float]]:
        if self.process:
            try:
                self.parent_conn.send({
                    'action': 'score_prepared',
                    'handle': handle,
                })
                result = self._recv_worker("score_prepared")
            except (BrokenPipeError, EOFError, ConnectionResetError) as error:
                raise self._worker_transport_error(
                    "score_prepared", error
                ) from error
            if result.get('error'):
                raise RuntimeError(
                    f"Failed to score prepared batch: {result['error']}"
                )
            self.last_score_metrics = result.get('score_metrics', {})
            return result['result']
        scores = self.model.score_prepared_outputs(handle)
        self.last_score_metrics = getattr(
            self.model, 'last_score_metrics', {}
        )
        return scores

class ProcessTokenizerWrapper:
    """Wrapper for tokenizer functionality when using process-based models."""
    
    def __init__(self, owner):
        self.owner = owner
        self.parent_conn = owner.parent_conn
        
    def apply_chat_template(self, conversations, add_generation_prompt=True, continue_final_message=False, tokenize=False):
        """Apply chat template through the process."""
        self.parent_conn.send({
            'action': 'apply_chat_template',
            'conversations': conversations,
            'add_generation_prompt': add_generation_prompt,
            'continue_final_message': continue_final_message,
            'tokenize': tokenize
        })
        result = self.owner._recv_worker("apply_chat_template")
        return result.get('result')
        
    def tokenize(self, text):
        """Tokenize text through the process."""
        self.parent_conn.send({
            'action': 'tokenize',
            'text': text
        })
        result = self.owner._recv_worker("tokenize")
        return result.get('tokens', [])
        
    def encode(self, text):
        """Encode text to token IDs through the process."""
        self.parent_conn.send({
            'action': 'encode',
            'text': text
        })
        result = self.owner._recv_worker("encode")
        return result.get('token_ids', [])
    
    def decode(self, token_ids):
        """Decode token IDs to text through the process."""
        self.parent_conn.send({
            'action': 'decode',
            'token_ids': token_ids
        })
        result = self.owner._recv_worker("decode")
        return result.get('text', '')
