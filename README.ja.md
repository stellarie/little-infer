<div align="center">

# ♡ little-infer ♡

**Python 不要・外部 crate ゼロの Rust 推論＆Vulkan 学習エンジン~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-infer` (≧∀≦)

</div>

> 実験的なエンジンです。CPU カーネルは AVX2・FMA・F16C 対応の x86-64 を対象とし、GPU 学習には Vulkan 1.3 が必要です。

## これは何ですか？

`little-infer` は、コンシューマー向け CPU および Vulkan GPU 上で小型ループ型デコーダー言語モデルを学習・配信する独立した Rust エンジンです。

次の 2 つのパートで構成されています。

- **Rust エンジン（`src/`）。** Python 不要かつ crates.io の外部 crate ゼロで動作します。`cargo build --release` により、コンパクトな `LINF` v1 バイナリモデル形式（`f32`、`q8`、`t2`）、CPU デコードベンチマーク、モデルエクスポート、`std::net::TcpListener` ベースの HTTP サーバーを備えた `398.5 KB` のストリップ済み LTO バイナリを生成します。
- **ネイティブサブモジュール（`.gitmodules`）。** `gemm/`（[little-gemm](https://github.com/stellarie/little-gemm)）が AVX2 CPU カーネル（`f32`、`q8`、`t2` 向け `little_gemm`）を提供し、`vulkan/`（[little-vk](https://github.com/stellarie/little-vk)）が Vulkan 1.3 コンピュートシェーダーとデバイス常駐型学習ステップをローカルパス crate として直接リンクします。

ネイティブカーネルをビルドして単一バイナリをコンパイルすれば、`127.0.0.1:8092/v1/chat/completions` で OpenAI 互換のローカル HTTP エンドポイントを配信できます ♡

[little-stack](https://github.com/stellarie/little-stack) 内では、`.gitmodules` に `gemm/`、`vulkan/`、`mimi-chess/`（[mimi-chess](https://github.com/stellarie/mimi-chess)：`little-vk` で学習された Looped Transformer チェスボット）が登録されています。

## 動作要件

- Git および Rust ツールチェーン（`cargo`、edition 2021）。
- **`gemm/`（CPU カーネル）用：** AVX2・FMA・F16C 対応 x86-64 CPU、CMake、OpenMP 5.1 対応の GCC 12 以降（Windows では MinGW-w64 UCRT GCC と Ninja）。
- **`vulkan/`（GPU カーネル）用：** C コンパイラ、CMake 3.20 以降、Vulkan ヘッダー、`PATH` 上の `glslangValidator` または `glslang`、サブグループサイズ制御と `VK_KHR_push_descriptor` に対応した Vulkan 1.3 ドライバー。

## インストール (｀ω´)ゞ

### 1. サブモジュール込みでクローン

```bash
git clone --recurse-submodules https://github.com/stellarie/little-infer.git && cd little-infer
```

3 つのサブモジュール（`gemm/`、`vulkan/`、`mimi-chess/`）がすべて所定の場所にチェックアウトされます。

### 2. CPU カーネル（`gemm/`）のビルド

Linux の場合：

```bash
cmake -S gemm -B gemm/build && cmake --build gemm/build -j
```

Windows の場合（MinGW-w64 の `bin` を `PATH` に通し、Ninja を使用）：

```bash
cmake -S gemm -B gemm/build -G Ninja && cmake --build gemm/build
```

ビルドが完了すると、Linux では `gemm/build/liblittle_gemm.so`、Windows では `gemm/build/little_gemm.dll` が出力されます。

### 3. Vulkan カーネル（`vulkan/`）のビルド

Linux の場合：

```bash
cmake -S vulkan -B vulkan/build && cmake --build vulkan/build -j
```

Windows の場合（MinGW-w64 の `bin` を `PATH` に通し、Ninja を使用）：

```bash
cmake -S vulkan -B vulkan/build -G Ninja && cmake --build vulkan/build
```

ビルドが完了すると、`vulkan/build/liblittle_vk.so`（Windows では `vulkan/build/liblittle_vk.dll`）と `vulkan/build/shaders/` 内のコンパイル済み SPIR-V シェーダーが出力されます。

### 4. Rust バイナリのビルド

```bash
cargo build --release
```

`cargo build --release` は `gemm/build` と `vulkan/` を直接リンクし、`target/release/little-infer`（Windows では `target/release/little-infer.exe`）に `398.5 KB` のバイナリを出力します。

> Windows では、`little-infer.exe` や `cargo test` を実行する前に `gemm/build` と `vulkan/build` を `PATH` に追加してください（`little_gemm.dll` と `liblittle_vk.dll` の読み込みに必要です）。Linux では `build.rs` が自動的に `rpath` を埋め込みます。

## CLI とサブコマンド

`little-infer` は 4 つのサブコマンドを提供し、構造化 JSON ログを出力します。

| サブコマンド | フラグとデフォルト | 機能 |
|---|---|---|
| `serve` | `--addr 127.0.0.1:8092`、`--model <path>`、`--fmt t2\|q8\|f32`、`--loops 2` | `LINF` モデル（またはシード付きデフォルトモデル）を `/v1/chat/completions` の OpenAI 互換 HTTP で配信。 |
| `train` | `--steps 5`、`--loops 2`、`--vk-root vulkan` | `little-vk` 経由でデバイス常駐型の Vulkan 学習ループを実行。 |
| `bench` | `--fmt t2\|q8\|f32`、`--loops 2`、`--tokens 64` | CPU デコードスループット（`tok_per_sec`）、重みバイト数、ピーク RSS を計測。 |
| `export` | `--fmt t2\|q8\|f32`、`--loops 2`、`--out model.linf` | `t2`、`q8`、または `f32` の重みをパックした `LINF` v1 バイナリモデルを書き出し。 |

### 実行例（一連の流れ）

`t2` 3 値モデルを `LINF` 形式でエクスポートし、ベンチマークを実行してローカルサーバーを起動します。

```bash
./target/release/little-infer export --fmt t2 --loops 2 --out model.linf
./target/release/little-infer bench --fmt t2 --loops 2 --tokens 64
./target/release/little-infer serve --addr 127.0.0.1:8092 --model model.linf
```

別ターミナルからチャット補完リクエストを送信します。

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"little-infer","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

Vulkan 学習の動作確認を実行します。

```bash
./target/release/little-infer train --steps 5 --loops 2 --vk-root vulkan
```

## 安全性

`little-infer serve` はローカルループバック上で認証なしの HTTP API を公開します。実行前に以下の点をご確認ください。

1. `serve` はデフォルトで `127.0.0.1:8092` にバインドします。ベアラートークンや `Origin` ヘッダーの検証は行いません。リバースプロキシなしで localhost の外部へ公開しないでください。
2. `LINF` v1 ファイルは pickle やコード実行を伴わず、バイナリヘッダーと数値重みバッファーとして直接解析されますが、信頼できるモデルファイルのみを読み込んでください。

## 制限事項 (´ ˘ `)

- Windows では、`little_gemm.dll` と `liblittle_vk.dll` を読み込むため、実行時に `gemm/build` と `vulkan/build` が `PATH` に含まれている必要があります。
- `serve` はローカル検証向けに設計された最小限のバイトレベルトークナイザーとシングルスレッドの `std::net::TcpListener` ループを使用しています。
- `train` には `--vk-root`（デフォルト `vulkan/build/shaders/`）配下のコンパイル済み SPIR-V シェーダーが必要です。

## 開発

Rust の単体・統合テストスイートを実行します（5/5 通過）。

```bash
cargo test
```

ストリップ済みのリリースバイナリをビルドします。

```bash
cargo build --release
```

## ライセンス

ルート直下の `LICENSE` ファイルはまだありません。サブモジュールの状況：`gemm/` はライセンスファイル未設定、`vulkan/` はライセンス未指定、`mimi-chess/` は `MIT © stellarie` です。Made with ♡ (๑˃ᴗ˂)ﻭ
