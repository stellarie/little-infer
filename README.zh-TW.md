<div align="center">

# ♡ little-infer ♡

**零 Python、零外部 crate 的 Rust 推論與 Vulkan 訓練引擎~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-infer` (≧∀≦)

</div>

> 實驗性引擎。CPU 核心鎖定支援 AVX2、FMA 與 F16C 的 x86-64 處理器。GPU 訓練需要 Vulkan 1.3。

## 這是什麼？

`little-infer` 是一個獨立的 Rust 引擎，用於在消費級 CPU 與 Vulkan GPU 上訓練並提供小型迴圈解碼器語言模型服務。

它包含兩個部分：

- **Rust 引擎（`src/`）。** 零 Python 且不依賴任何 crates.io 外部 crate。`cargo build --release` 可建置 `398.5 KB` 的精簡 LTO 執行檔，內建緊湊的 `LINF` v1 二進位模型格式（`f32`、`q8`、`t2`）、CPU 解碼基準測試、模型匯出，以及以 `std::net::TcpListener` 實作的 HTTP 伺服器。
- **原生子模組（`.gitmodules`）。** `gemm/`（[little-gemm](https://github.com/stellarie/little-gemm)）提供 AVX2 CPU 核心（`little_gemm`，支援 `f32`、`q8` 與 `t2`）。`vulkan/`（[little-vk](https://github.com/stellarie/little-vk)）提供 Vulkan 1.3 計算著色器與裝置常駐訓練步，並以本機路徑 crate 直接連結。

建置原生核心並編譯單一執行檔後，即可於 `127.0.0.1:8092/v1/chat/completions` 提供 OpenAI 相容的本機 HTTP 介面 ♡

在 [little-stack](https://github.com/stellarie/little-stack) 中，`.gitmodules` 註冊了 `gemm/`、`vulkan/` 與 `mimi-chess/`（[mimi-chess](https://github.com/stellarie/mimi-chess)，使用 `little-vk` 訓練的迴圈 Transformer 西洋棋引擎）。

## 系統需求

- Git 與 Rust 工具鏈（`cargo`，2021 edition）。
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

### 4. 建置 Rust 執行檔

```bash
cargo build --release
```

`cargo build --release` 會直接連結 `gemm/build` 與 `vulkan/`，並在 `target/release/little-infer`（Windows 為 `target/release/little-infer.exe`）產出 `398.5 KB` 的執行檔。

> 在 Windows 上執行 `little-infer.exe` 或 `cargo test` 之前，請先將 `gemm/build` 與 `vulkan/build` 加入 `PATH`，讓系統能載入 `little_gemm.dll` 與 `liblittle_vk.dll`。Linux 上 `build.rs` 會自動設定 `rpath`。

## 指令列與子指令

`little-infer` 提供四個子指令，並輸出結構化 JSON 日誌。

| 子指令 | 參數與預設值 | 用途 |
|---|---|---|
| `serve` | `--addr 127.0.0.1:8092`、`--model <path>`、`--fmt t2\|q8\|f32`、`--loops 2` | 於 `/v1/chat/completions` 提供 OpenAI 相容的 HTTP 服務，載入 `LINF` 模型或隨機種子預設模型。 |
| `train` | `--steps 5`、`--loops 2`、`--vk-root vulkan` | 透過 `little-vk` 執行裝置常駐的 Vulkan 訓練迴圈。 |
| `bench` | `--fmt t2\|q8\|f32`、`--loops 2`、`--tokens 64` | 量測 CPU 解碼吞吐量（`tok_per_sec`）、權重位元組數與峰值記憶體用量。 |
| `export` | `--fmt t2\|q8\|f32`、`--loops 2`、`--out model.linf` | 匯出封裝 `t2`、`q8` 或 `f32` 權重的 `LINF` v1 二進位模型檔案。 |

### 完整範例

匯出 `t2` 三值格式的 `LINF` 模型、執行基準測試並啟動本機伺服器：

```bash
./target/release/little-infer export --fmt t2 --loops 2 --out model.linf
./target/release/little-infer bench --fmt t2 --loops 2 --tokens 64
./target/release/little-infer serve --addr 127.0.0.1:8092 --model model.linf
```

從另一個終端機送出對話補全請求：

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"little-infer","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

執行 Vulkan 訓練驗證：

```bash
./target/release/little-infer train --steps 5 --loops 2 --vk-root vulkan
```

## 安全性說明

`little-infer serve` 會透過本機迴環位址提供未經驗證的 HTTP API。執行前請留意以下兩點：

1. `serve` 預設繫結於 `127.0.0.1:8092`，不驗證權杖也不檢查 `Origin` 標頭。若未搭配反向代理保護，請勿將其暴露至本機以外。
2. `LINF` v1 檔案僅直接解析二進位標頭與數值權重緩衝區，不含 pickle 或程式碼執行，但仍建議只載入可信任的模型檔案。

## 已知限制 (´ ˘ `)

- 在 Windows 上，執行時期必須將 `gemm/build` 與 `vulkan/build` 加入 `PATH` 才能載入 `little_gemm.dll` 與 `liblittle_vk.dll`。
- `serve` 使用精簡的位元組級斷詞器與單執行緒 `std::net::TcpListener` 迴圈，主要供本機測試使用。
- `train` 需要 `--vk-root`（預設 `vulkan/build/shaders/`）下已編譯的 SPIR-V 著色器。

## 開發與測試

執行 Rust 單元與整合測試套件（5/5 通過）：

```bash
cargo test
```

建置精簡版發佈執行檔：

```bash
cargo build --release
```

## 授權條款

目前根目錄尚無 `LICENSE` 檔案。各子模組狀態：`gemm/` 註明尚無授權檔案，`vulkan/` 未指定授權條款，`mimi-chess/` 註明為 `MIT © stellarie`。Made with ♡ (๑˃ᴗ˂)ﻭ
