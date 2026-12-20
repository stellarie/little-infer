<div align="center">

# ♡ little-infer ♡

**Zero-Python, zero-external-crate Rust inference and Vulkan training engine~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-infer` (≧∀≦)

</div>

> Experimental engine. CPU kernels target x86-64 with AVX2, FMA, and F16C. GPU training requires Vulkan 1.3.

## What is this?

`little-infer` is a standalone Rust engine that trains and serves small looped decoder language models on consumer CPUs and Vulkan GPUs.

It combines two parts:

- **Rust engine (`src/`).** Zero Python and zero external crates on crates.io. `cargo build --release` builds a `398.5 KB` stripped LTO binary with a compact `LINF` v1 binary model format (`f32`, `q8`, `t2`), CPU decode benchmarking, model export, and a `std::net::TcpListener` HTTP server.
- **Native submodules (`.gitmodules`).** `gemm/` ([little-gemm](https://github.com/stellarie/little-gemm)) provides AVX2 CPU kernels (`little_gemm` for `f32`, `q8`, and `t2`). `vulkan/` ([little-vk](https://github.com/stellarie/little-vk)) provides Vulkan 1.3 compute shaders and a device-resident training step linked directly as a local path crate.

Build the native kernels, compile one binary, and serve an OpenAI-compatible HTTP endpoint on `127.0.0.1:8092/v1/chat/completions` ♡

Inside [little-stack](https://github.com/stellarie/little-stack), `.gitmodules` registers `gemm/`, `vulkan/`, and `mimi-chess/` ([mimi-chess](https://github.com/stellarie/mimi-chess), a Looped Transformer chess bot trained with `little-vk`).

## Requirements

- Git and Rust toolchain (`cargo`, edition 2021).
- **For `gemm/` (CPU kernels):** x86-64 CPU with AVX2, FMA, and F16C; CMake and GCC 12 or newer with OpenMP 5.1 (MinGW-w64 UCRT GCC and Ninja on Windows).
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

The build writes `vulkan/build/liblittle_vk.so` (or `vulkan/build/liblittle_vk.dll` on Windows) plus compiled SPIR-V shaders in `vulkan/build/shaders/`.

### 4. Build the Rust binary

```bash
cargo build --release
```

`cargo build --release` links `gemm/build` and `vulkan/` directly and writes the `398.5 KB` binary to `target/release/little-infer` (or `target/release/little-infer.exe` on Windows).

> On Windows, add `gemm/build` and `vulkan/build` to `PATH` before running `little-infer.exe` or `cargo test` so Windows can locate `little_gemm.dll` and `liblittle_vk.dll`. On Linux, `build.rs` embeds `rpath` automatically.

## CLI & Subcommands

`little-infer` exposes four subcommands with structured JSON log output.

| Subcommand | Flags and defaults | What it does |
|---|---|---|
| `serve` | `--addr 127.0.0.1:8092`, `--model <path>`, `--fmt t2\|q8\|f32`, `--loops 2` | Serves a `LINF` model (or seeded default model) over OpenAI-compatible HTTP at `/v1/chat/completions`. |
| `train` | `--steps 5`, `--loops 2`, `--vk-root vulkan` | Runs the device-resident Vulkan training loop via `little-vk`. |
| `bench` | `--fmt t2\|q8\|f32`, `--loops 2`, `--tokens 64` | Benchmarks CPU decode throughput (`tok_per_sec`), weight bytes, and peak RSS. |
| `export` | `--fmt t2\|q8\|f32`, `--loops 2`, `--out model.linf` | Writes a `LINF` v1 binary model file with packed `t2`, `q8`, or `f32` weights. |

### Worked round trip

Export a `t2` ternary model in `LINF` format, benchmark it, and start the local server:

```bash
./target/release/little-infer export --fmt t2 --loops 2 --out model.linf
./target/release/little-infer bench --fmt t2 --loops 2 --tokens 64
./target/release/little-infer serve --addr 127.0.0.1:8092 --model model.linf
```

Send a chat completion request from another terminal:

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"little-infer","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

Run a Vulkan training check:

```bash
./target/release/little-infer train --steps 5 --loops 2 --vk-root vulkan
```

## Safety

`little-infer serve` exposes an unauthenticated HTTP API over local loopback. Read these checks before running it:

1. `serve` binds to `127.0.0.1:8092` by default. It adds no bearer token check and no `Origin` header check. Do not expose it past localhost without a reverse proxy.
2. `LINF` v1 files are parsed directly as binary headers and numeric weight buffers without pickle or code execution. Still load only model files you trust.

## Limits (´ ˘ `)

- On Windows, `gemm/build` and `vulkan/build` must be on `PATH` at runtime to load `little_gemm.dll` and `liblittle_vk.dll`.
- `serve` uses a minimal byte-level tokenizer and a single-threaded `std::net::TcpListener` loop intended for local testing.
- `train` requires compiled SPIR-V shaders under `--vk-root` (default `vulkan/build/shaders/`).

## Develop

Run the Rust unit and integration test suite (5/5 pass):

```bash
cargo test
```

Build the stripped release binary:

```bash
cargo build --release
```

## License

No root `LICENSE` file yet. Submodule status: `gemm/` states no license file yet, `vulkan/` specifies no license, and `mimi-chess/` states `MIT © stellarie`. Made with ♡ (๑˃ᴗ˂)ﻭ
