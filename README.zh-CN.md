<div align="center">

# ♡ little-infer ♡

**面向 CPU 与 Vulkan 的轻量级语言模型训练与三值推理工具集~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-infer` (≧∀≦)

</div>

> 实验性工具集。CPU 内核面向支持 AVX2、FMA 和 F16C 的 x86-64 处理器。GPU 内核需要 Vulkan 1.3。

## 这是什么？

`little-infer` 用于在消费级 CPU 与 Vulkan GPU 上训练和部署小型解码器语言模型。

它由两部分组成：

- **Python 核心（`train/`、`data/`、`tokenizer/`、`probe/`）。** 基于 PyTorch 的解码器，支持稠密模型、三值 QAT、MoE、循环层、FlashMLA 与块稀疏注意力，并包含数据准备、BPE 分词、预训练、SFT 微调、评估与本地服务脚本。
- **原生子模块（`.gitmodules`）。** `gemm/`（[little-gemm](https://github.com/stellarie/little-gemm)）提供 AVX2 CPU 内核（`f32`、`q8`、`t2` 与分组 MoE）。`vulkan/`（[little-vk](https://github.com/stellarie/little-vk)）提供 Vulkan 1.3 推理内核与设备常驻训练步。

训练或加载检查点后，一条命令即可启动 OpenAI 兼容的本地 HTTP 服务 ♡

在 [little-stack](https://github.com/stellarie/little-stack) 中，`.gitmodules` 注册了 `gemm/`、`vulkan/` 和 `mimi-chess/`（[mimi-chess](https://github.com/stellarie/mimi-chess)，使用 Vulkan 后端训练的循环 Transformer 象棋引擎）。同级仓库 [little-ocr](https://github.com/stellarie/little-ocr) 复用了 `little_t2_gemm` 与 `little_q8_gemv`。

<p align="center"><img src="docs/architecture.zh-CN.png" alt="little-stack 与 little-infer 架构图：下游应用 little-ocr、mimi-chess、train/serve.py 与 probe/bench.py 连接到 Python 核心模块 model.py、train.py、sft.py、backend.py 与 vk_step.py，核心模块通过 ctypes 调用原生 gemm 与 vulkan 子模块，并读写本地产物 tokenizer.json、二进制词元分片、ckpt.pt 与 model.pt。" width="860"></p>

## 环境要求

- Git、Python `3.12`（`train/`、`probe/`、`gemm/` 与 `vulkan/` 需要 `>=3.12,<3.13`；`data/` 需要 `>=3.11`）以及 `uv`。
- `train/` 在 Linux 上安装 `torch==2.9.1`（ROCm 6.4 源）与 `pytorch-triton-rocm`，在 Windows 上安装 `torch==2.4.1` 与 `torch-directml==0.2.5.dev240914`，并要求 `numpy<2`。
- **`gemm/`（CPU 内核）：** 支持 AVX2、FMA 和 F16C 的 x86-64 CPU；CMake 与支持 OpenMP 5.1 的 GCC 12 及以上版本（Windows 上使用 MinGW-w64 UCRT GCC 与 Ninja）。
- **`vulkan/`（GPU 内核）：** C 编译器、CMake 3.20 及以上版本、Vulkan 头文件、`PATH` 中的 `glslangValidator` 或 `glslang`，以及支持 subgroup size control 与 `VK_KHR_push_descriptor` 的 Vulkan 1.3 驱动。

## 安装 (｀ω´)ゞ

### 1. 克隆仓库并拉取子模块

```bash
git clone --recurse-submodules https://github.com/stellarie/little-infer.git && cd little-infer
```

三个子模块（`gemm/`、`vulkan/` 和 `mimi-chess/`）会自动检出到位。

### 2. 构建 CPU 内核（`gemm/`）

Linux：

```bash
cmake -S gemm -B gemm/build && cmake --build gemm/build -j
```

Windows（需将 MinGW-w64 的 `bin` 目录加入 `PATH`，并安装 Ninja）：

```bash
cmake -S gemm -B gemm/build -G Ninja && cmake --build gemm/build
```

构建完成后会在 Linux 上生成 `gemm/build/liblittle_gemm.so`，在 Windows 上生成 `gemm/build/little_gemm.dll`。

### 3. 构建 Vulkan 内核（`vulkan/`）

Linux：

```bash
cmake -S vulkan -B vulkan/build && cmake --build vulkan/build -j
```

Windows（需将 MinGW-w64 的 `bin` 目录加入 `PATH`，并安装 Ninja）：

```bash
cmake -S vulkan -B vulkan/build -G Ninja && cmake --build vulkan/build
```

构建会生成 `vulkan/build/liblittle_vk.so`（Windows 为 `vulkan/build/liblittle_vk.dll`），并在 `vulkan/build/shaders/` 中输出编译后的 SPIR-V 着色器。

### 4. 同步 Python 环境

`train/`、`data/` 和 `probe/` 各自维护独立的 `pyproject.toml`。按需同步即可：

```bash
uv sync --project train && uv sync --project data
```

之后每条 `uv run --project <dir>` 命令都会运行在对应的独立虚拟环境中。

## 流程与命令行

<p align="center"><img src="docs/training-flow.zh-CN.png" alt="端到端训练与推理流程图：依次展示原始数据集下载清洗、字节级 BPE 分词与 uint16 分片打包、F/T/M/MINI 预训练、可选的 80/20 混合掩码 SFT 微调，以及最终评估、t2 导出或本地 HTTP 服务，并用虚线箭头连接各阶段对应的产物文件。" width="860"></p>

### 内置模型配置

`train/model.py` 中 `Config` 的默认配置为 `vocab_size=8192`、`hidden=256`、`n_layers=6`、`n_heads=8`、`n_kv_heads=1`、`ffn=1024`、`ctx=512`。

| 运行代号 | 结构 | 总参数量 | 激活参数量 | 可用 `--matmul` |
|---|---|---:|---:|---|
| `F` | 稠密 fp32 解码器（SwiGLU、RMSNorm、RoPE） | 7,703,808 | 7,703,808 | `gemm`、`torch`、`vk`、`vkstep` |
| `T` | 三值 QAT 权重 + int8 STE 激活 | 7,703,808 | 7,703,808 | 仅 `torch` |
| `M` | Top-2 MoE（8 专家，`moe_ffn=512`） | 21,871,872 | 7,716,096 | `gemm`、`torch` |
| `MINI` | `hidden=384`、8 层、2 KV 头、MoE + 共享专家 | 27,359,616 | 13,203,840 | `gemm`、`torch` |

### 脚本与核心模块

| 路径 | 作用 |
|---|---|
| `data/download.py` | 下载 `littlelearner/LittleCurriculum` 的 parquet 分片到 `data/raw/`。 |
| `data/wiki_prep.py` | 下载并清洗 Simple Wikipedia，输出 `uint16` 格式的 `train.bin` 与 `val.bin`。 |
| `data/wikien_prep.py` | 下载并准备英文维基百科（需要设置 `LITTLE_CORPUS=wikien`）。 |
| `data/tokenize_shards.py` | 将 parquet 分片流式编码为扁平 `uint16` 格式的 `train.bin` 与 `val.bin`。 |
| `data/chat_prep.py` | 从四个开放对话数据集构建 512 词元宽度的 `*_ids.bin` 与仅掩码助手的 `*_mask.bin`。 |
| `data/eval_basic.py` | 面向 `data/eval_basic.jsonl` 的短语匹配评分库。 |
| `tokenizer/train.py` | 训练词表大小为 8,192 的字节级 BPE 分词器（`tokenizer/tokenizer.json`）。 |
| `train/build_chat_tokenizer.py` | 追加 `<\|user\|>`、`<\|assistant\|>` 与 `<\|end\|>`，生成 `tokenizer-chat.json`。 |
| `train/train.py` | 预训练 `F`、`T`、`M` 或 `MINI`；输出 `ckpt.pt`、`model.pt` 与 `log.jsonl`。 |
| `train/sft.py` | 执行掩码 SFT（默认 80% 对话、20% 预训练），并将嵌入层扩展至 8,200 行。 |
| `train/eval.py` | 计算 `F` 或 `T` 的验证集 nats/token 与 bits/byte（支持 `--samples`）。 |
| `train/sft_eval.py` | 对比基础模型与 SFT 检查点的对话及预训练验证损失。 |
| `train/serve.py` | 在 `http://127.0.0.1:8092/v1` 启动 OpenAI 兼容的 HTTP 服务器。 |
| `train/export_t2.py` | 将 `T` 运行权重量化打包为 `t2` 格式的 `.npz` 文件（可用 `--check` 校验）。 |
| `train/model.py` | 库模块：`Config`、`Decoder`、RoPE、GQA、MoE、循环层、FlashMLA 与稀疏注意力。 |
| `train/backend.py` | 库模块：统一推理后端（`torch`、`f32`、`q8`、`t2`、`vk`、`vk-q8`、`vk-t2`）。 |
| `train/vk_step.py` | 库模块：封装 `little_vk` `TrainStep` 与 `DeviceAdamW` 的 `VkStepTrainer`。 |
| `train/chat.py` | 库模块：嵌入扩展、logits 掩码、`KVCache` 与缓存解码辅助函数。 |
| `probe/bench.py` | 阶段 0 独立探针驱动，用于对比 CPU 线程数（1–16）与 ROCm 吞吐。 |

### `train/train.py` 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--run` | 必填 | 可选 `F`、`T`、`M`、`MINI`。 |
| `--matmul` | `gemm` | `gemm`、`torch`、`vk`（逐层 GPU）或 `vkstep`（整步常驻 Vulkan）。 |
| `--device` | `cpu` | `cpu` 或 `gpu`（`gpu` 需搭配 `--matmul torch`）。 |
| `--vkstep-fp16` | 关闭 | 当设备支持时，为 `--matmul vkstep` 启用 FP16 混合精度（`PK_F16`）。 |
| `--tokens` | `150e6` | 预训练总词元预算。 |
| `--batch` / `--micro` | `8` / `4` | 每步与每次前向的序列数（`vkstep` 下 `--micro` 默认等于 `--batch`）。 |
| `--lr` / `--wd` / `--clip` | `1e-3` / `0.1` / `1.0` | 峰值学习率、权重衰减与梯度范数裁剪阈值。 |
| `--vocab-size` | `8192` | 嵌入层与输出头词表大小。 |
| `--smoke` | `0` | 大于 0 时仅运行 N 步，输出至 `runs/smoke_<run>`。 |
| `--resume` | 关闭 | 从同类型 `ckpt.pt` 续训（`vkstep` 与 `torch`/`gemm`/`vk` 不可混用）。 |
| `--loops` / `--loops-min` | `1` / `0` | 核心循环次数；`--loops-min > 0` 时每步均匀采样。 |
| `--prelude` / `--coda` | `0` / `0` | 循环核心前后的非循环层数。 |
| `--loop-inject` / `--loop-norm` | 关闭 | 在 `r > 0` 的核心循环前注入前序输出或施加 RMSNorm。 |
| `--loop-bptt` | `0` | 仅对最后 `k` 次核心循环反向传播（`0` 表示完整 BPTT）。 |
| `--mla-dim` | `0` | FlashMLA 潜变量 KV 维度（`0` 表示标准 GQA）。 |
| `--sparse-topk-blocks` | `0` | DeepSelect 每个查询选取的前 `k` 个历史因果键块（`0` 表示稠密注意力）。 |
| `--sparse-block-size` | `32` | DeepSelect 键块大小（词元数）。 |

### 完整示例

下载数据、训练分词器并对两个分片进行编码：

```bash
uv run --project data python data/download.py 0 1
uv run --project data python tokenizer/train.py --train-shard 0 --eval-shard 1
uv run --project data python data/tokenize_shards.py 0 1
```

使用 Vulkan 对 `F` 运行执行 20 步冒烟预训练，再以 `q8` 权重在 CPU 上提供服务：

```bash
uv run --project train python train/train.py --run F --matmul vkstep --smoke 20
uv run --project train python train/serve.py --run smoke_F --backend gemm --quant q8
```

终端会打印 `[serve] littlest-smoke_F on http://127.0.0.1:8092/v1 backend=gemm quant=q8`。在另一个终端发起请求：

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"littlest-smoke_F","messages":[{"role":"user","content":"Once upon a time"}]}'
```

如需进行对话微调，请先生成对话分词器、准备对话混合数据，再启动 SFT：

```bash
uv run --project train python train/build_chat_tokenizer.py
uv run --project data python data/chat_prep.py
uv run --project train python train/sft.py --init train/runs/F/model.pt --matmul vkstep
```

## 安全说明

`train/serve.py` 会在本地回环地址暴露无鉴权的 HTTP 接口。运行前请了解以下两点：

1. `train/serve.py` 仅绑定 `127.0.0.1`（默认端口 `8092`），不校验令牌也不检查 `Origin` 请求头。若无反向代理保护，请勿将其暴露到本机之外。
2. 检查点（`ckpt.pt` 与 `model.pt`）使用默认的 `torch.load`（pickle）加载。请仅加载自己生成或完全信任的检查点。

## 已知限制 (´ ˘ `)

- `--matmul vkstep` 仅支持 `n_kv_heads=1` 的稠密解码器，不支持三值权重、MoE、`--mla-dim > 0` 或 `--sparse-topk-blocks > 0`。
- `--resume` 仅能恢复同类型优化器生成的检查点（`vkstep` 与 `torch`/`gemm`/`vk` 之间不能互转续训）。
- `T` 运行必须使用 `--matmul torch`；`M` 与 `MINI` 运行必须使用 `--matmul gemm` 或 `torch`。
- `train/chat.py` 是供导入的辅助库，不是独立 CLI；对话服务请使用 `train/serve.py`。
- `train/engine.py` 在未设置 `HSA_OVERRIDE_GFX_VERSION` 时默认将其设为 `10.3.0`。若你的 ROCm GPU 需要其他目标，请手动覆盖。

## 配置

| 环境变量 | 作用范围 | 默认值 |
|---|---|---|
| `LITTLE_CORPUS` | 环境变量（`[a-z0-9_]+`） | 未设置（默认目录布局） |
| `LITTLE_RUNS_DIR` | 环境变量 | `train/runs/<corpus>` |
| `LITTLE_TOKENS_DIR` | 环境变量 | `data/tokens/<corpus>` |
| `LITTLE_GEMM_LIB` | 环境变量 | `gemm/build/liblittle_gemm.so` 或 `little_gemm.dll` |
| `LITTLE_VK_BUILD` | 环境变量 | `vulkan/build` |
| `HIP_VISIBLE_DEVICES` | 环境变量（CPU 运行时设置） | `--device cpu` 时为 `-1` |
| `HSA_OVERRIDE_GFX_VERSION` | 环境变量（`train/engine.py`） | 未设置时为 `10.3.0` |

## 开发与测试

运行各子项目的测试套件：

```bash
uv run --project train pytest -c train/pyproject.toml train/tests -q
uv run --project data pytest -c data/pyproject.toml data/tests -q
uv run --project probe pytest probe/tests -q
uv run --project gemm pytest gemm/tests -q
uv run --project vulkan pytest vulkan/tests -q
```

运行阶段 0 吞吐基准探针：

```bash
uv run --project probe python probe/bench.py --quick
```

## 许可证

当前根目录尚无 `LICENSE` 文件。各子模块情况：`gemm/` 注明尚无许可证文件，`vulkan/` 未指定许可证，`mimi-chess/` 注明为 `MIT © stellarie`。Made with ♡ (๑˃ᴗ˂)ﻭ
