<div align="center">

# ♡ little-infer ♡

**面向 CPU 與 Vulkan 的輕量級語言模型訓練與三值推論工具組~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-infer` (≧∀≦)

</div>

> 實驗性工具組。CPU 核心鎖定支援 AVX2、FMA 與 F16C 的 x86-64 處理器。GPU 核心需要 Vulkan 1.3。

## 這是什麼？

`little-infer` 用於在消費級 CPU 與 Vulkan GPU 上訓練並提供小型解碼器語言模型服務。

它包含兩個部分：

- **Python 核心（`train/`、`data/`、`tokenizer/`、`probe/`）。** 以 PyTorch 實作的解碼器，支援稠密模型、三值 QAT、MoE、迴圈層、FlashMLA 與區塊稀疏注意力，並涵蓋資料準備、BPE 斷詞、預訓練、SFT 微調、評估與本機服務腳本。
- **原生子模組（`.gitmodules`）。** `gemm/`（[little-gemm](https://github.com/stellarie/little-gemm)）提供 AVX2 CPU 核心（`f32`、`q8`、`t2` 與分組 MoE）。`vulkan/`（[little-vk](https://github.com/stellarie/little-vk)）提供 Vulkan 1.3 推論核心與裝置常駐訓練步。

訓練或載入檢查點後，只需一行指令即可透過 OpenAI 相容的本機 HTTP API 提供服務 ♡

在 [little-stack](https://github.com/stellarie/little-stack) 中，`.gitmodules` 註冊了 `gemm/`、`vulkan/` 與 `mimi-chess/`（[mimi-chess](https://github.com/stellarie/mimi-chess)，使用 Vulkan 後端訓練的迴圈 Transformer 西洋棋引擎）。同層儲存庫 [little-ocr](https://github.com/stellarie/little-ocr) 重用了 `little_t2_gemm` 與 `little_q8_gemv`。

<p align="center"><img src="docs/architecture.zh-TW.png" alt="little-stack 與 little-infer 架構圖：下游應用程式 little-ocr、mimi-chess、train/serve.py 與 probe/bench.py 連線至 Python 核心模組 model.py、train.py、sft.py、backend.py 與 vk_step.py，核心模組透過 ctypes 呼叫原生 gemm 與 vulkan 子模組，並讀寫本機產出檔案 tokenizer.json、二進位詞元分片、ckpt.pt 與 model.pt。" width="860"></p>

## 系統需求

- Git、Python `3.12`（`train/`、`probe/`、`gemm/` 與 `vulkan/` 需要 `>=3.12,<3.13`；`data/` 需要 `>=3.11`）以及 `uv`。
- `train/` 在 Linux 上安裝 `torch==2.9.1`（ROCm 6.4 索引）與 `pytorch-triton-rocm`，在 Windows 上安裝 `torch==2.4.1` 與 `torch-directml==0.2.5.dev240914`，並要求 `numpy<2`。
- **`gemm/`（CPU 核心）：** 支援 AVX2、FMA 與 F16C 的 x86-64 CPU；CMake 與支援 OpenMP 5.1 的 GCC 12 以上版本（Windows 上請使用 MinGW-w64 UCRT GCC 與 Ninja）。
- **`vulkan/`（GPU 核心）：** C 編譯器、CMake 3.20 以上版本、Vulkan 標頭檔、`PATH` 中的 `glslangValidator` 或 `glslang`，以及支援 subgroup size control 與 `VK_KHR_push_descriptor` 的 Vulkan 1.3 驅動程式。

## 安裝 (｀ω´)ゞ

### 1. 複製儲存庫並取得子模組

```bash
git clone --recurse-submodules https://github.com/stellarie/little-infer.git && cd little-infer
```

三個子模組（`gemm/`、`vulkan/` 與 `mimi-chess/`）會一併檢出到位。

### 2. 建置 CPU 核心（`gemm/`）

Linux：

```bash
cmake -S gemm -B gemm/build && cmake --build gemm/build -j
```

Windows（請先將 MinGW-w64 的 `bin` 目錄加入 `PATH`，並安裝 Ninja）：

```bash
cmake -S gemm -B gemm/build -G Ninja && cmake --build gemm/build
```

建置完成後會在 Linux 產出 `gemm/build/liblittle_gemm.so`，在 Windows 產出 `gemm/build/little_gemm.dll`。

### 3. 建置 Vulkan 核心（`vulkan/`）

Linux：

```bash
cmake -S vulkan -B vulkan/build && cmake --build vulkan/build -j
```

Windows（請先將 MinGW-w64 的 `bin` 目錄加入 `PATH`，並安裝 Ninja）：

```bash
cmake -S vulkan -B vulkan/build -G Ninja && cmake --build vulkan/build
```

建置會產出 `vulkan/build/liblittle_vk.so`（Windows 為 `vulkan/build/liblittle_vk.dll`），並在 `vulkan/build/shaders/` 中輸出編譯後的 SPIR-V 著色器。

### 4. 同步 Python 環境

`train/`、`data/` 與 `probe/` 各自維護獨立的 `pyproject.toml`。依需求同步即可：

```bash
uv sync --project train && uv sync --project data
```

之後每道 `uv run --project <dir>` 指令都會在對應的隔離虛擬環境中執行。

## 流程與指令列

<p align="center"><img src="docs/training-flow.zh-TW.png" alt="端到端訓練與推論流程圖：依序呈現原始資料集下載清理、位元組級 BPE 斷詞與 uint16 分片封裝、F/T/M/MINI 預訓練、選用的 80/20 混合遮罩 SFT 微調，以及最終評估、t2 匯出或本機 HTTP 服務，並以虛線箭頭連結各階段對應的產出檔案。" width="860"></p>

### 內建模型設定

`train/model.py` 中 `Config` 的預設值為 `vocab_size=8192`、`hidden=256`、`n_layers=6`、`n_heads=8`、`n_kv_heads=1`、`ffn=1024`、`ctx=512`。

| 執行代號 | 架構 | 總參數量 | 啟用參數量 | 可用 `--matmul` |
|---|---|---:|---:|---|
| `F` | 稠密 fp32 解碼器（SwiGLU、RMSNorm、RoPE） | 7,703,808 | 7,703,808 | `gemm`、`torch`、`vk`、`vkstep` |
| `T` | 三值 QAT 權重 + int8 STE 啟用值 | 7,703,808 | 7,703,808 | 僅 `torch` |
| `M` | Top-2 MoE（8 專家，`moe_ffn=512`） | 21,871,872 | 7,716,096 | `gemm`、`torch` |
| `MINI` | `hidden=384`、8 層、2 KV 頭、MoE + 共享專家 | 27,359,616 | 13,203,840 | `gemm`、`torch` |

### 腳本與核心模組

| 路徑 | 用途 |
|---|---|
| `data/download.py` | 下載 `littlelearner/LittleCurriculum` 的 parquet 分片至 `data/raw/`。 |
| `data/wiki_prep.py` | 下載並清理 Simple Wikipedia，輸出 `uint16` 格式的 `train.bin` 與 `val.bin`。 |
| `data/wikien_prep.py` | 下載並準備英文維基百科（需設定 `LITTLE_CORPUS=wikien`）。 |
| `data/tokenize_shards.py` | 將 parquet 分片串流編碼為平坦 `uint16` 格式的 `train.bin` 與 `val.bin`。 |
| `data/chat_prep.py` | 從四個開放對話資料集建立 512 詞元寬度的 `*_ids.bin` 與僅遮罩助理的 `*_mask.bin`。 |
| `data/eval_basic.py` | 供 `data/eval_basic.jsonl` 使用的片語比對評分函式庫。 |
| `tokenizer/train.py` | 訓練詞彙表大小為 8,192 的位元組級 BPE 斷詞器（`tokenizer/tokenizer.json`）。 |
| `train/build_chat_tokenizer.py` | 附加 `<\|user\|>`、`<\|assistant\|>` 與 `<\|end\|>`，產生 `tokenizer-chat.json`。 |
| `train/train.py` | 預訓練 `F`、`T`、`M` 或 `MINI`；輸出 `ckpt.pt`、`model.pt` 與 `log.jsonl`。 |
| `train/sft.py` | 執行遮罩 SFT（預設 80% 對話、20% 預訓練），並將嵌入層擴充至 8,200 列。 |
| `train/eval.py` | 計算 `F` 或 `T` 的驗證集 nats/token 與 bits/byte（支援 `--samples`）。 |
| `train/sft_eval.py` | 比較基礎模型與 SFT 檢查點的對話及預訓練驗證損失。 |
| `train/serve.py` | 在 `http://127.0.0.1:8092/v1` 啟動 OpenAI 相容的 HTTP 伺服器。 |
| `train/export_t2.py` | 將 `T` 執行權重量化封裝為 `t2` 格式的 `.npz` 檔案（可用 `--check` 驗證）。 |
| `train/model.py` | 函式庫：`Config`、`Decoder`、RoPE、GQA、MoE、迴圈層、FlashMLA 與稀疏注意力。 |
| `train/backend.py` | 函式庫：統一推論後端（`torch`、`f32`、`q8`、`t2`、`vk`、`vk-q8`、`vk-t2`）。 |
| `train/vk_step.py` | 函式庫：封裝 `little_vk` `TrainStep` 與 `DeviceAdamW` 的 `VkStepTrainer`。 |
| `train/chat.py` | 函式庫：嵌入擴充、logits 遮罩、`KVCache` 與快取解碼輔助函式。 |
| `probe/bench.py` | 階段 0 獨立探測器，用於比較 CPU 執行緒數（1–16）與 ROCm 吞吐量。 |

### `train/train.py` 常用參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--run` | 必填 | 可選 `F`、`T`、`M`、`MINI`。 |
| `--matmul` | `gemm` | `gemm`、`torch`、`vk`（逐層 GPU）或 `vkstep`（整步常駐 Vulkan）。 |
| `--device` | `cpu` | `cpu` 或 `gpu`（`gpu` 須搭配 `--matmul torch`）。 |
| `--vkstep-fp16` | 關閉 | 當裝置支援時，為 `--matmul vkstep` 啟用 FP16 混合精度（`PK_F16`）。 |
| `--tokens` | `150e6` | 預訓練總詞元預算。 |
| `--batch` / `--micro` | `8` / `4` | 每步與每次前向的序列數（`vkstep` 下 `--micro` 預設等於 `--batch`）。 |
| `--lr` / `--wd` / `--clip` | `1e-3` / `0.1` / `1.0` | 峰值學習率、權重衰減與梯度範數裁剪上限。 |
| `--vocab-size` | `8192` | 嵌入層與輸出頭詞彙表大小。 |
| `--smoke` | `0` | 大於 0 時僅執行 N 步，輸出至 `runs/smoke_<run>`。 |
| `--resume` | 關閉 | 從相同類型的 `ckpt.pt` 續訓（`vkstep` 與 `torch`/`gemm`/`vk` 不可混用）。 |
| `--loops` / `--loops-min` | `1` / `0` | 核心迴圈次數；`--loops-min > 0` 時每步均勻取樣。 |
| `--prelude` / `--coda` | `0` / `0` | 迴圈核心前後的非迴圈層數。 |
| `--loop-inject` / `--loop-norm` | 關閉 | 在 `r > 0` 的核心迴圈前加入前序輸出或套用 RMSNorm。 |
| `--loop-bptt` | `0` | 僅對最後 `k` 次核心迴圈進行反向傳播（`0` 代表完整 BPTT）。 |
| `--mla-dim` | `0` | FlashMLA 潛在 KV 維度（`0` 代表標準 GQA）。 |
| `--sparse-topk-blocks` | `0` | DeepSelect 每個查詢選取的前 `k` 個歷史因果鍵區塊（`0` 代表稠密注意力）。 |
| `--sparse-block-size` | `32` | DeepSelect 鍵區塊大小（詞元數）。 |

### 完整範例

下載資料、訓練斷詞器並編碼兩個分片：

```bash
uv run --project data python data/download.py 0 1
uv run --project data python tokenizer/train.py --train-shard 0 --eval-shard 1
uv run --project data python data/tokenize_shards.py 0 1
```

使用 Vulkan 對 `F` 執行 20 步冒煙預訓練，再以 `q8` 權重於 CPU 提供服務：

```bash
uv run --project train python train/train.py --run F --matmul vkstep --smoke 20
uv run --project train python train/serve.py --run smoke_F --backend gemm --quant q8
```

終端機會顯示 `[serve] littlest-smoke_F on http://127.0.0.1:8092/v1 backend=gemm quant=q8`。從另一個終端機送出請求：

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"littlest-smoke_F","messages":[{"role":"user","content":"Once upon a time"}]}'
```

若要進行對話微調，請先建立對話斷詞器、準備對話混合資料，再啟動 SFT：

```bash
uv run --project train python train/build_chat_tokenizer.py
uv run --project data python data/chat_prep.py
uv run --project train python train/sft.py --init train/runs/F/model.pt --matmul vkstep
```

## 安全性說明

`train/serve.py` 會透過本機迴環位址提供未經驗證的 HTTP API。執行前請留意以下兩點：

1. `train/serve.py` 僅繫結於 `127.0.0.1`（預設連接埠 `8092`），不驗證權杖也不檢查 `Origin` 標頭。若未搭配反向代理保護，請勿將其暴露至本機以外。
2. 檢查點（`ckpt.pt` 與 `model.pt`）使用預設的 `torch.load`（pickle）載入。請僅載入自行產生或完全信任的檢查點。

## 已知限制 (´ ˘ `)

- `--matmul vkstep` 僅支援 `n_kv_heads=1` 的稠密解碼器，不支援三值權重、MoE、`--mla-dim > 0` 或 `--sparse-topk-blocks > 0`。
- `--resume` 僅能從相同類型最佳化器產生的檢查點續訓（`vkstep` 與 `torch`/`gemm`/`vk` 之間無法互通）。
- `T` 執行必須使用 `--matmul torch`；`M` 與 `MINI` 執行必須使用 `--matmul gemm` 或 `torch`。
- `train/chat.py` 為供匯入的輔助函式庫，而非獨立 CLI；對話服務請使用 `train/serve.py`。
- `train/engine.py` 在未設定 `HSA_OVERRIDE_GFX_VERSION` 時會預設為 `10.3.0`。若你的 ROCm GPU 需要其他目標，請手動覆寫。

## 設定

| 環境變數 | 作用範圍 | 預設值 |
|---|---|---|
| `LITTLE_CORPUS` | 環境變數（`[a-z0-9_]+`） | 未設定（預設目錄結構） |
| `LITTLE_RUNS_DIR` | 環境變數 | `train/runs/<corpus>` |
| `LITTLE_TOKENS_DIR` | 環境變數 | `data/tokens/<corpus>` |
| `LITTLE_GEMM_LIB` | 環境變數 | `gemm/build/liblittle_gemm.so` 或 `little_gemm.dll` |
| `LITTLE_VK_BUILD` | 環境變數 | `vulkan/build` |
| `HIP_VISIBLE_DEVICES` | 環境變數（CPU 執行時設定） | `--device cpu` 時為 `-1` |
| `HSA_OVERRIDE_GFX_VERSION` | 環境變數（`train/engine.py`） | 未設定時為 `10.3.0` |

## 開發與測試

執行各子專案的測試套件：

```bash
uv run --project train pytest -c train/pyproject.toml train/tests -q
uv run --project data pytest -c data/pyproject.toml data/tests -q
uv run --project probe pytest probe/tests -q
uv run --project gemm pytest gemm/tests -q
uv run --project vulkan pytest vulkan/tests -q
```

執行階段 0 吞吐量基準探測器：

```bash
uv run --project probe python probe/bench.py --quick
```

## 授權條款

目前根目錄尚無 `LICENSE` 檔案。各子模組狀態：`gemm/` 註明尚無授權檔案，`vulkan/` 未指定授權條款，`mimi-chess/` 註明為 `MIT © stellarie`。Made with ♡ (๑˃ᴗ˂)ﻭ
