# RelayTTS

RelayTTS implements selection-aware KV-cache residency for test-time search with generator and verifier language models.

## Relation to FastTTS

RelayTTS extends a FastTTS-compatible test-time search baseline. The related paper and artifact are [*FastTTS: Accelerating Test-Time Scaling for Edge LLM Reasoning*](https://doi.org/10.5281/zenodo.17943373) by Mark Cheney. Adapted source files retain their original attribution and license notices. See [NOTICE.md](NOTICE.md) for the license boundaries.

## License

Original code in this repository is licensed under MIT. Files with their own license or copyright notices retain those terms.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Install the pinned PyTorch 2.7.0 / vLLM 0.9.2 stack. Put the checkpoints named below under `models/`:

```text
models/Qwen2.5-Math-1.5B-Instruct
models/Qwen2.5-3B-Instruct
models/Qwen2.5-Math-7B-Instruct
models/Skywork-o1-Open-PRM-Qwen-2.5-1.5B
models/math-shepherd-mistral-7b-prm
```

Provide the workload files under `workloads/`:

```text
aime_2026.parquet
amc12_2025.parquet
math500_60.parquet
```

## Run

```bash
export RELAYTTS_GPU=0
export CUDA_VISIBLE_DEVICES=$RELAYTTS_GPU
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
bash benchmarks/scripts/relaytts/run_final_experiments.sh
```

The matrix and experiment parameters are in `benchmarks/configs/relaytts/`. Generated data, logs, caches, and results stay outside the source tree through `.gitignore`.
