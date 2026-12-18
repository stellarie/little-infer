<div align="center">

# ♡ little-infer ♡

**Small language model training and ternary inference on CPU and Vulkan~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-infer` (≧∀≦)

</div>

> Experimental toolkit. CPU kernels target x86-64 with AVX2, FMA, and F16C. GPU kernels require Vulkan 1.3.

## What is this?

`little-infer` trains and serves tiny decoder language models on consumer CPUs and Vulkan GPUs.

It combines two parts:

- **Python core (`train/`, `data/`, `tokenizer/`, `probe/`).** A PyTorch decoder supporting dense, ternary QAT, MoE, looped layers, FlashMLA, and block-sparse attention. It includes data prep, BPE tokenization, pretraining, SFT, evaluation, and serving.
- **Native submodules (`.gitmodules`).** `gemm/` ([little-gemm](https://github.com/stellarie/little-gemm)) provides AVX2 CPU kernels (`f32`, `q8`, `t2`, grouped MoE). `vulkan/` ([little-vk](https://github.com/stellarie/little-vk)) provides Vulkan 1.3 inference kernels and a device-resident training step.

You train or load a checkpoint, then serve it locally over an OpenAI-compatible HTTP API with one command ♡

Inside [little-stack](https://github.com/stellarie/little-stack), `.gitmodules` registers `gemm/`, `vulkan/`, and `mimi-chess/` ([mimi-chess](https://github.com/stellarie/mimi-chess), a Looped Transformer chess bot trained with the Vulkan backend). Sibling repository [little-ocr](https://github.com/stellarie/little-ocr) reuses `little_t2_gemm` and `little_q8_gemv`.

<p align="center"><img src="docs/architecture.png" alt="Architecture of little-stack and little-infer showing downstream apps little-ocr, mimi-chess, train/serve.py, and probe/bench.py connecting to the Python core modules model.py, train.py, sft.py, backend.py, and vk_step.py, which call the native gemm and vulkan submodules over ctypes and read or write local artifacts tokenizer.json, binary token shards, ckpt.pt, and model.pt." width="860"></p>

## Requirements

- Git, Python `3.12` (`>=3.12,<3.13` for `train/`, `probe/`, `gemm/`, and `vulkan/`; `>=3.11` for `data/`), and `uv`.
- `train/` installs `torch==2.9.1` (ROCm 6.4 index) and `pytorch-triton-rocm` on Linux, or `torch==2.4.1` and `torch-directml==0.2.5.dev240914` on Windows, plus `numpy<2`.
- **For `gemm/` (CPU kernels):** x86-64 with AVX2, FMA, and F16C; CMake and GCC 12 or newer with OpenMP 5.1 (MinGW-w64 UCRT GCC and Ninja on Windows).
- **For `vulkan/` (GPU kernels):** C compiler, CMake 3.20 or newer, Vulkan headers, `glslangValidator` or `glslang` on `PATH`, and a Vulkan 1.3 driver with subgroup size control and `VK_KHR_push_descriptor`.

## Install (｀ω´)ゞ

### 1. Clone with submodules

```bash
git clone --recurse-submodules https://github.com/stellarie/little-infer.git && cd little-infer
```

All three submodules (`gemm/`, `vulkan/`, and `mimi-chess/`) are checked out in place.

### 2. Build the CPU kernels (`gemm/`)

On Linux:

```bash
cmake -S gemm -B gemm/build && cmake --build gemm/build -j
```

On Windows (with MinGW-w64 `bin` on `PATH` and Ninja):

```bash
cmake -S gemm -B gemm/build -G Ninja && cmake --build gemm/build
```

The build writes `gemm/build/liblittle_gemm.so` on Linux or `gemm/build/little_gemm.dll` on Windows.

### 3. Build the Vulkan kernels (`vulkan/`)

On Linux:

```bash
cmake -S vulkan -B vulkan/build && cmake --build vulkan/build -j
```

On Windows (with MinGW-w64 `bin` on `PATH` and Ninja):

```bash
cmake -S vulkan -B vulkan/build -G Ninja && cmake --build vulkan/build
```

The build writes `vulkan/build/liblittle_vk.so` (or `vulkan/build/liblittle_vk.dll` on Windows) plus SPIR-V shaders in `vulkan/build/shaders/`.

### 4. Sync the Python environments

Each folder (`train/`, `data/`, `probe/`) has its own `pyproject.toml`. Sync the ones you need:

```bash
uv sync --project train && uv sync --project data
```

Each `uv run --project <dir>` command then uses its isolated virtual environment.

## Pipeline & CLI

<p align="center"><img src="docs/training-flow.png" alt="End-to-end training and serving pipeline from raw dataset download and cleaning through byte-level BPE tokenization and uint16 shard preparation, pretraining runs F, T, M, or MINI, optional masked SFT with an 80/20 pretraining mix, and final evaluation, t2 export, or local HTTP serving, with dashed arrows linking each stage to its file artifacts." width="860"></p>

### Built-in model runs

Default `Config` in `train/model.py` uses `vocab_size=8192`, `hidden=256`, `n_layers=6`, `n_heads=8`, `n_kv_heads=1`, `ffn=1024`, and `ctx=512`.

| Run | Architecture | Total params | Active params | Allowed `--matmul` |
|---|---|---:|---:|---|
| `F` | Dense fp32 decoder (SwiGLU, RMSNorm, RoPE) | 7,703,808 | 7,703,808 | `gemm`, `torch`, `vk`, `vkstep` |
| `T` | Ternary QAT weights + int8 STE activations | 7,703,808 | 7,703,808 | `torch` only |
| `M` | Top-2 MoE (8 experts, `moe_ffn=512`) | 21,871,872 | 7,716,096 | `gemm`, `torch` |
| `MINI` | `hidden=384`, 8 layers, 2 KV heads, MoE + shared expert | 27,359,616 | 13,203,840 | `gemm`, `torch` |

### Scripts and core modules

| Path | What it does |
|---|---|
| `data/download.py` | Downloads `littlelearner/LittleCurriculum` parquet shards into `data/raw/`. |
| `data/wiki_prep.py` | Downloads and cleans Simple Wikipedia into `uint16` `train.bin` and `val.bin`. |
| `data/wikien_prep.py` | Downloads and prepares English Wikipedia (requires `LITTLE_CORPUS=wikien`). |
| `data/tokenize_shards.py` | Stream-tokenizes parquet shards into flat `uint16` `train.bin` and `val.bin`. |
| `data/chat_prep.py` | Builds 512-token chat `*_ids.bin` and assistant-only `*_mask.bin` from four ungated datasets. |
| `data/eval_basic.py` | Phrase-matching grader library for `data/eval_basic.jsonl`. |
| `tokenizer/train.py` | Trains an 8,192-token byte-level BPE tokenizer (`tokenizer/tokenizer.json`). |
| `train/build_chat_tokenizer.py` | Appends `<\|user\|>`, `<\|assistant\|>`, and `<\|end\|>` to write `tokenizer-chat.json`. |
| `train/train.py` | Pretrains run `F`, `T`, `M`, or `MINI`; writes `ckpt.pt`, `model.pt`, and `log.jsonl`. |
| `train/sft.py` | Runs masked SFT (default 80% chat, 20% pretrain) with an 8,200-row embedding. |
| `train/eval.py` | Computes validation nats/token and bits/byte for `F` or `T` (optional `--samples`). |
| `train/sft_eval.py` | Compares chat and pretraining validation loss for base and SFT checkpoints. |
| `train/serve.py` | Serves a checkpoint over OpenAI-compatible HTTP on `http://127.0.0.1:8092/v1`. |
| `train/export_t2.py` | Quantizes and packs run `T` weights into an `.npz` file (verify with `--check`). |
| `train/model.py` | Library: `Config`, `Decoder`, RoPE, GQA, MoE, looped layers, FlashMLA, and sparse attention. |
| `train/backend.py` | Library: unified inference backends (`torch`, `f32`, `q8`, `t2`, `vk`, `vk-q8`, `vk-t2`). |
| `train/vk_step.py` | Library: `VkStepTrainer` wrapping `little_vk` `TrainStep` and `DeviceAdamW`. |
| `train/chat.py` | Library: embedding resize, logit mask, `KVCache`, and cached decoding helpers. |
| `probe/bench.py` | Standalone Stage 0 driver benchmarking CPU thread counts (1–16) and ROCm. |

### Key `train/train.py` flags

| Flag | Default | Meaning |
|---|---|---|
| `--run` | required | One of `F`, `T`, `M`, `MINI`. |
| `--matmul` | `gemm` | `gemm`, `torch`, `vk` (per-linear GPU), or `vkstep` (full step on Vulkan). |
| `--device` | `cpu` | `cpu` or `gpu` (`gpu` requires `--matmul torch`). |
| `--vkstep-fp16` | off | Enables FP16 mixed precision (`PK_F16`) for `--matmul vkstep` when supported. |
| `--tokens` | `150e6` | Total pretraining token budget. |
| `--batch` / `--micro` | `8` / `4` | Sequences per step and per pass (`--micro` defaults to `--batch` for `vkstep`). |
| `--lr` / `--wd` / `--clip` | `1e-3` / `0.1` / `1.0` | Peak learning rate, weight decay, and gradient norm clip. |
| `--vocab-size` | `8192` | Embedding and output head vocabulary size. |
| `--smoke` | `0` | Runs N steps into `runs/smoke_<run>` when greater than 0. |
| `--resume` | off | Resumes from `ckpt.pt` of the same kind (`vkstep` vs `torch`/`gemm`/`vk`). |
| `--loops` / `--loops-min` | `1` / `0` | Core loop count; if `--loops-min > 0`, samples uniformly per step. |
| `--prelude` / `--coda` | `0` / `0` | Non-looped blocks before and after the looped core. |
| `--loop-inject` / `--loop-norm` | off | Adds prelude output or applies RMSNorm before core loops `r > 0`. |
| `--loop-bptt` | `0` | Backpropagates through only the last `k` core loops (`0` = full BPTT). |
| `--mla-dim` | `0` | FlashMLA latent KV dimension (`0` = standard GQA). |
| `--sparse-topk-blocks` | `0` | DeepSelect top-k prior causal key blocks per query (`0` = dense attention). |
| `--sparse-block-size` | `32` | DeepSelect key block size in tokens. |

### Worked round trip

Prepare data, train a tokenizer, and tokenize two shards:

```bash
uv run --project data python data/download.py 0 1
uv run --project data python tokenizer/train.py --train-shard 0 --eval-shard 1
uv run --project data python data/tokenize_shards.py 0 1
```

Run a 20-step Vulkan smoke pretrain for run `F`, then serve it on CPU with `q8` weights:

```bash
uv run --project train python train/train.py --run F --matmul vkstep --smoke 20
uv run --project train python train/serve.py --run smoke_F --backend gemm --quant q8
```

The server prints `[serve] littlest-smoke_F on http://127.0.0.1:8092/v1 backend=gemm quant=q8`. Query it from another terminal:

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"littlest-smoke_F","messages":[{"role":"user","content":"Once upon a time"}]}'
```

For chat fine-tuning, build the chat tokenizer, prepare the chat mix, and launch SFT:

```bash
uv run --project train python train/build_chat_tokenizer.py
uv run --project data python data/chat_prep.py
uv run --project train python train/sft.py --init train/runs/F/model.pt --matmul vkstep
```

## Safety

`train/serve.py` serves an unauthenticated HTTP API over local loopback. Read these checks before running it:

1. `train/serve.py` binds to `127.0.0.1` only (default port `8092`). It adds no bearer token and no `Origin` header check. Do not expose it past localhost without a reverse proxy.
2. Checkpoints (`ckpt.pt` and `model.pt`) are loaded with default `torch.load` (pickle). Load only checkpoints you generated or trust.

## Limits (´ ˘ `)

- `--matmul vkstep` supports only the dense `n_kv_heads=1` decoder. It rejects ternary weights, MoE, `--mla-dim > 0`, and `--sparse-topk-blocks > 0`.
- `--resume` accepts only a checkpoint from a matching optimizer kind (`vkstep` cannot resume a `torch`, `gemm`, or `vk` checkpoint, and vice versa).
- Run `T` requires `--matmul torch`. Runs `M` and `MINI` require `--matmul gemm` or `torch`.
- `train/chat.py` is an imported helper library, not a standalone CLI. Use `train/serve.py` for chat serving.
- `train/engine.py` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0` when unset. Override it if your ROCm GPU needs another target.

## Configuration

| Setting | Where | Default |
|---|---|---|
| `LITTLE_CORPUS` | environment (`[a-z0-9_]+`) | unset (legacy layout) |
| `LITTLE_RUNS_DIR` | environment | `train/runs/<corpus>` |
| `LITTLE_TOKENS_DIR` | environment | `data/tokens/<corpus>` |
| `LITTLE_GEMM_LIB` | environment | `gemm/build/liblittle_gemm.so` or `little_gemm.dll` |
| `LITTLE_VK_BUILD` | environment | `vulkan/build` |
| `HIP_VISIBLE_DEVICES` | environment (set by CPU runs) | `-1` when `--device cpu` |
| `HSA_OVERRIDE_GFX_VERSION` | environment (`train/engine.py`) | `10.3.0` when unset |

## Develop

Run the test suites for each subproject:

```bash
uv run --project train pytest -c train/pyproject.toml train/tests -q
uv run --project data pytest -c data/pyproject.toml data/tests -q
uv run --project probe pytest probe/tests -q
uv run --project gemm pytest gemm/tests -q
uv run --project vulkan pytest vulkan/tests -q
```

Run the Stage 0 throughput probe:

```bash
uv run --project probe python probe/bench.py --quick
```

## License

No root `LICENSE` file yet. Submodule status: `gemm/` states no license file yet, `vulkan/` specifies no license, and `mimi-chess/` states `MIT © stellarie`. Made with ♡ (๑˃ᴗ˂)ﻭ
