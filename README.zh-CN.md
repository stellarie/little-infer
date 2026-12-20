<div align="center">

# ♡ little-infer ♡

**零 Python、零外部 crate 的 Rust 推理与 Vulkan 训练引擎~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-infer` (≧∀≦)

</div>

> 实验性引擎。CPU 内核面向支持 AVX2、FMA 和 F16C 的 x86-64 处理器。GPU 训练需要 Vulkan 1.3。

## 这是什么？

`little-infer` 是一个独立的 Rust 引擎，用于在消费级 CPU 和 Vulkan GPU 上训练并部署小型循环解码器语言模型。

它由两部分组成：

- **Rust 引擎（`src/`）。** 零 Python 且不依赖任何 crates.io 外部 crate。`cargo build --release` 可编译出 `398.5 KB` 的裁剪版 LTO 二进制文件，内置紧凑的 `LINF` v1 二进制模型格式（`f32`、`q8`、`t2`）、CPU 解码基准测试、模型导出，以及基于 `std::net::TcpListener` 的 HTTP 服务器。
- **原生子模块（`.gitmodules`）。** `gemm/`（[little-gemm](https://github.com/stellarie/little-gemm)）提供 AVX2 CPU 内核（`little_gemm`，支持 `f32`、`q8` 与 `t2`）。`vulkan/`（[little-vk](https://github.com/stellarie/little-vk)）提供 Vulkan 1.3 计算着色器与设备常驻训练步，并作为本地路径 crate 直接链接。

构建原生内核并编译单个二进制文件后，即可在 `127.0.0.1:8092/v1/chat/completions` 启动 OpenAI 兼容的本地 HTTP 接口 ♡

在 [little-stack](https://github.com/stellarie/little-stack) 中，`.gitmodules` 注册了 `gemm/`、`vulkan/` 和 `mimi-chess/`（[mimi-chess](https://github.com/stellarie/mimi-chess)，使用 `little-vk` 训练的循环 Transformer 象棋引擎）。

## 环境要求

- Git 与 Rust 工具链（`cargo`，2021 edition）。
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

### 4. 编译 Rust 二进制文件

```bash
cargo build --release
```

`cargo build --release` 会直接链接 `gemm/build` 与 `vulkan/`，并在 `target/release/little-infer`（Windows 为 `target/release/little-infer.exe`）生成 `398.5 KB` 的可执行文件。

> 在 Windows 上运行 `little-infer.exe` 或 `cargo test` 之前，请先将 `gemm/build` 和 `vulkan/build` 加入 `PATH`，以便系统找到 `little_gemm.dll` 和 `liblittle_vk.dll`。Linux 上 `build.rs` 会自动写入 `rpath`。

## 命令行与子命令

`little-infer` 提供四个子命令，并以结构化 JSON 输出日志。

| 子命令 | 参数与默认值 | 作用 |
|---|---|---|
| `serve` | `--addr 127.0.0.1:8092`、`--model <path>`、`--fmt t2\|q8\|f32`、`--loops 2` | 在 `/v1/chat/completions` 上提供 OpenAI 兼容的 HTTP 服务，加载 `LINF` 模型或随机初始化的默认模型。 |
| `train` | `--steps 5`、`--loops 2`、`--vk-root vulkan` | 通过 `little-vk` 运行设备常驻的 Vulkan 训练循环。 |
| `bench` | `--fmt t2\|q8\|f32`、`--loops 2`、`--tokens 64` | 测试 CPU 解码吞吐（`tok_per_sec`）、权重字节数与峰值内存占用。 |
| `export` | `--fmt t2\|q8\|f32`、`--loops 2`、`--out model.linf` | 导出包含打包 `t2`、`q8` 或 `f32` 权重的 `LINF` v1 二进制模型文件。 |

### 完整示例

导出 `t2` 三值格式的 `LINF` 模型、运行基准测试并启动本地服务器：

```bash
./target/release/little-infer export --fmt t2 --loops 2 --out model.linf
./target/release/little-infer bench --fmt t2 --loops 2 --tokens 64
./target/release/little-infer serve --addr 127.0.0.1:8092 --model model.linf
```

在另一个终端发起对话补全请求：

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"little-infer","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

运行 Vulkan 训练验证：

```bash
./target/release/little-infer train --steps 5 --loops 2 --vk-root vulkan
```

## 安全说明

`little-infer serve` 会在本地回环地址暴露无鉴权的 HTTP 接口。运行前请了解以下两点：

1. `serve` 默认绑定 `127.0.0.1:8092`，不校验令牌也不检查 `Origin` 请求头。若无反向代理保护，请勿将其暴露到本机之外。
2. `LINF` v1 文件仅作为二进制文件头与数值权重缓冲区直接解析，不涉及 pickle 或代码执行，但仍建议仅加载可信的模型文件。

## 已知限制 (´ ˘ `)

- 在 Windows 上，运行时必须将 `gemm/build` 与 `vulkan/build` 加入 `PATH` 才能加载 `little_gemm.dll` 和 `liblittle_vk.dll`。
- `serve` 使用极简的字节级分词器与单线程 `std::net::TcpListener` 循环，主要面向本地测试。
- `train` 需要 `--vk-root`（默认 `vulkan/build/shaders/`）下已编译的 SPIR-V 着色器。

## 开发与测试

运行 Rust 单元与集成测试套件（5/5 通过）：

```bash
cargo test
```

编译裁剪后的发布版二进制文件：

```bash
cargo build --release
```

## 许可证

当前根目录尚无 `LICENSE` 文件。各子模块情况：`gemm/` 注明尚无许可证文件，`vulkan/` 未指定许可证，`mimi-chess/` 注明为 `MIT © stellarie`。Made with ♡ (๑˃ᴗ˂)ﻭ
