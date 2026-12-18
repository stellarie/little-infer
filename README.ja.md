<div align="center">

# ♡ little-infer ♡

**CPU・Vulkan 向けの小型言語モデル学習と 3 値推論ツールキット~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-infer` (≧∀≦)

</div>

> 実験的なツールキットです。CPU カーネルは AVX2・FMA・F16C 対応の x86-64 を対象とし、GPU カーネルには Vulkan 1.3 が必要です。

## これは何ですか？

`little-infer` は、コンシューマー向け CPU および Vulkan GPU 上で小型デコーダー言語モデルを学習・配信するためのツールキットです。

次の 2 つのパートで構成されています。

- **Python コア（`train/`、`data/`、`tokenizer/`、`probe/`）。** 密モデル、3 値 QAT、MoE、ループ層、FlashMLA、ブロックスパースアテンションに対応する PyTorch デコーダーです。データ前処理、BPE トークン化、事前学習、SFT、評価、配信を含みます。
- **ネイティブサブモジュール（`.gitmodules`）。** `gemm/`（[little-gemm](https://github.com/stellarie/little-gemm)）が AVX2 CPU カーネル（`f32`、`q8`、`t2`、グループ化 MoE）を提供し、`vulkan/`（[little-vk](https://github.com/stellarie/little-vk)）が Vulkan 1.3 推論カーネルとデバイス常駐型学習ステップを提供します。

チェックポイントを学習または読み込めば、コマンド 1 つで OpenAI 互換のローカル HTTP API として配信できます ♡

[little-stack](https://github.com/stellarie/little-stack) 内では、`.gitmodules` に `gemm/`、`vulkan/`、`mimi-chess/`（[mimi-chess](https://github.com/stellarie/mimi-chess)：Vulkan バックエンドで学習された Looped Transformer チェスボット）が登録されています。姉妹リポジトリの [little-ocr](https://github.com/stellarie/little-ocr) は `little_t2_gemm` と `little_q8_gemv` を再利用しています。

<p align="center"><img src="docs/architecture.ja.png" alt="little-stack と little-infer のアーキテクチャ図。下流アプリケーションおよびエントリーポイントの little-ocr、mimi-chess、train/serve.py、probe/bench.py が Python コアモジュールの model.py、train.py、sft.py、backend.py、vk_step.py に接続し、それらが ctypes 経由でネイティブサブモジュールの gemm と vulkan を呼び出し、ローカルアーティファクトの tokenizer.json、バイナリトークンシャード、ckpt.pt、model.pt を読み書きする構成を示しています。" width="860"></p>

## 動作要件

- Git、Python `3.12`（`train/`、`probe/`、`gemm/`、`vulkan/` は `>=3.12,<3.13`、`data/` は `>=3.11`）、および `uv`。
- `train/` は、Linux では `torch==2.9.1`（ROCm 6.4 インデックス）と `pytorch-triton-rocm`、Windows では `torch==2.4.1` と `torch-directml==0.2.5.dev240914`、加えて `numpy<2` をインストールします。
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

ビルドが完了すると、`vulkan/build/liblittle_vk.so`（Windows では `vulkan/build/liblittle_vk.dll`）と `vulkan/build/shaders/` 内の SPIR-V シェーダーが出力されます。

### 4. Python 環境の同期

各フォルダー（`train/`、`data/`、`probe/`）には独自の `pyproject.toml` があります。必要な環境を同期してください。

```bash
uv sync --project train && uv sync --project data
```

以降、各 `uv run --project <dir>` コマンドは分離された仮想環境を使用します。

## パイプラインと CLI

<p align="center"><img src="docs/training-flow.ja.png" alt="エンドツーエンドの学習・配信パイプライン図。生データセットのダウンロードとクリーニングから、バイトレベル BPE トークン化と uint16 シャード作成、事前学習（F・T・M・MINI）、80/20 事前学習ミックスによる任意のマスク付き SFT、最終的な評価・t2 エクスポート・ローカル HTTP 配信までの流れと、各ステージのファイルアーティファクトを結ぶ破線矢印を示しています。" width="860"></p>

### 組み込みモデル実行構成

`train/model.py` のデフォルト `Config` は `vocab_size=8192`、`hidden=256`、`n_layers=6`、`n_heads=8`、`n_kv_heads=1`、`ffn=1024`、`ctx=512` です。

| 構成 | アーキテクチャ | 総パラメーター数 | 活性パラメーター数 | 指定可能な `--matmul` |
|---|---|---:|---:|---|
| `F` | 密 fp32 デコーダー（SwiGLU, RMSNorm, RoPE） | 7,703,808 | 7,703,808 | `gemm`, `torch`, `vk`, `vkstep` |
| `T` | 3 値 QAT 重み + int8 STE 活性化 | 7,703,808 | 7,703,808 | `torch` のみ |
| `M` | Top-2 MoE（8 エキスパート、`moe_ffn=512`） | 21,871,872 | 7,716,096 | `gemm`, `torch` |
| `MINI` | `hidden=384`、8 層、2 KV ヘッド、MoE + 共有エキスパート | 27,359,616 | 13,203,840 | `gemm`, `torch` |

### スクリプトとコアモジュール

| パス | 機能 |
|---|---|
| `data/download.py` | `littlelearner/LittleCurriculum` の parquet シャードを `data/raw/` にダウンロード。 |
| `data/wiki_prep.py` | Simple Wikipedia をダウンロード・クリーニングし、`uint16` の `train.bin` / `val.bin` を生成。 |
| `data/wikien_prep.py` | English Wikipedia をダウンロード・前処理（`LITTLE_CORPUS=wikien` が必要）。 |
| `data/tokenize_shards.py` | parquet シャードをストリーミングトークン化し、フラットな `uint16` `train.bin` / `val.bin` を生成。 |
| `data/chat_prep.py` | 4 つの公開データセットから 512 トークンのチャット用 `*_ids.bin` とアシスタント専用 `*_mask.bin` を構築。 |
| `data/eval_basic.py` | `data/eval_basic.jsonl` 向けのフレーズ一致採点ライブラリ。 |
| `tokenizer/train.py` | 8,192 語彙のバイトレベル BPE トークナイザー（`tokenizer/tokenizer.json`）を学習。 |
| `train/build_chat_tokenizer.py` | `<\|user\|>`、`<\|assistant\|>`、`<\|end\|>` を追加して `tokenizer-chat.json` を書き出し。 |
| `train/train.py` | `F`、`T`、`M`、`MINI` の事前学習を実行し、`ckpt.pt`、`model.pt`、`log.jsonl` を出力。 |
| `train/sft.py` | 8,200 行の埋め込みでマスク付き SFT（デフォルト：チャット 80%、事前学習 20%）を実行。 |
| `train/eval.py` | `F` または `T` の検証用 nats/token と bits/byte を計算（任意の `--samples`）。 |
| `train/sft_eval.py` | ベースモデルと SFT チェックポイントのチャット・事前学習検証損失を比較。 |
| `train/serve.py` | チェックポイントを `http://127.0.0.1:8092/v1` の OpenAI 互換 HTTP で配信。 |
| `train/export_t2.py` | 構成 `T` の重みを量子化・パックして `.npz` ファイルに出力（`--check` で検証）。 |
| `train/model.py` | ライブラリ：`Config`、`Decoder`、RoPE、GQA、MoE、ループ層、FlashMLA、スパースアテンション。 |
| `train/backend.py` | ライブラリ：統合推論バックエンド（`torch`、`f32`、`q8`、`t2`、`vk`、`vk-q8`、`vk-t2`）。 |
| `train/vk_step.py` | ライブラリ：`little_vk` の `TrainStep` と `DeviceAdamW` をラップする `VkStepTrainer`。 |
| `train/chat.py` | ライブラリ：埋め込みリサイズ、ロジットマスク、`KVCache`、キャッシュ付きデコードヘルパー。 |
| `probe/bench.py` | CPU スレッド数（1–16）と ROCm を計測する独立した Stage 0 ベンチマークドライバー。 |

### 主な `train/train.py` フラグ

| フラグ | デフォルト | 意味 |
|---|---|---|
| `--run` | 必須 | `F`、`T`、`M`、`MINI` のいずれか。 |
| `--matmul` | `gemm` | `gemm`、`torch`、`vk`（線形層ごとの GPU 実行）、または `vkstep`（Vulkan 上での全ステップ実行）。 |
| `--device` | `cpu` | `cpu` または `gpu`（`gpu` には `--matmul torch` が必要）。 |
| `--vkstep-fp16` | オフ | 対応環境で `--matmul vkstep` の FP16 混合精度（`PK_F16`）を有効化。 |
| `--tokens` | `150e6` | 事前学習の総トークン数。 |
| `--batch` / `--micro` | `8` / `4` | ステップあたりのシーケンス数と 1 パスあたりの数（`vkstep` の `--micro` デフォルトは `--batch`）。 |
| `--lr` / `--wd` / `--clip` | `1e-3` / `0.1` / `1.0` | ピーク学習率、重み減衰、勾配ノルムクリップ。 |
| `--vocab-size` | `8192` | 埋め込みおよび出力ヘッドの語彙サイズ。 |
| `--smoke` | `0` | 0 より大きい場合、`runs/smoke_<run>` に N ステップ実行。 |
| `--resume` | オフ | 同じ種別（`vkstep` と `torch`/`gemm`/`vk`）の `ckpt.pt` から再開。 |
| `--loops` / `--loops-min` | `1` / `0` | コアループ回数。`--loops-min > 0` の場合、ステップごとに一様サンプリング。 |
| `--prelude` / `--coda` | `0` / `0` | ループコア前後に配置する非ループブロック数。 |
| `--loop-inject` / `--loop-norm` | オフ | コアループ `r > 0` の前に prelude 出力を加算、または RMSNorm を適用。 |
| `--loop-bptt` | `0` | 末尾 `k` 回のコアループのみ逆伝播（`0` = 完全 BPTT）。 |
| `--mla-dim` | `0` | FlashMLA 潜在 KV 次元数（`0` = 標準 GQA）。 |
| `--sparse-topk-blocks` | `0` | クエリあたりの DeepSelect top-k 因果キーブロック数（`0` = 密アテンション）。 |
| `--sparse-block-size` | `32` | DeepSelect キーブロックサイズ（トークン単位）。 |

### 実行例（一連の流れ）

データを準備し、トークナイザーを学習して 2 つのシャードをトークン化します。

```bash
uv run --project data python data/download.py 0 1
uv run --project data python tokenizer/train.py --train-shard 0 --eval-shard 1
uv run --project data python data/tokenize_shards.py 0 1
```

構成 `F` で 20 ステップの Vulkan スモーク事前学習を実行し、`q8` 重みを用いて CPU で配信します。

```bash
uv run --project train python train/train.py --run F --matmul vkstep --smoke 20
uv run --project train python train/serve.py --run smoke_F --backend gemm --quant q8
```

サーバーが `[serve] littlest-smoke_F on http://127.0.0.1:8092/v1 backend=gemm quant=q8` と表示したら、別ターミナルからリクエストを送信します。

```bash
curl http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"littlest-smoke_F","messages":[{"role":"user","content":"Once upon a time"}]}'
```

チャット向けのファインチューニングを行うには、チャットトークナイザーを作成し、チャットミックスを準備して SFT を起動します。

```bash
uv run --project train python train/build_chat_tokenizer.py
uv run --project data python data/chat_prep.py
uv run --project train python train/sft.py --init train/runs/F/model.pt --matmul vkstep
```

## 安全性

`train/serve.py` はローカルループバック上で認証なしの HTTP API を公開します。実行前に以下の点をご確認ください。

1. `train/serve.py` は `127.0.0.1` のみにバインドします（デフォルトポート `8092`）。ベアラートークンや `Origin` ヘッダーの検証は行いません。リバースプロキシなしで localhost の外部へ公開しないでください。
2. チェックポイント（`ckpt.pt` および `model.pt`）はデフォルトの `torch.load`（pickle）で読み込まれます。自分で生成した、または信頼できるチェックポイントのみを読み込んでください。

## 制限事項 (´ ˘ `)

- `--matmul vkstep` は密な `n_kv_heads=1` デコーダーのみに対応しています。3 値重み、MoE、`--mla-dim > 0`、`--sparse-topk-blocks > 0` は拒否されます。
- `--resume` はオプティマイザー種別が一致するチェックポイントのみを受け付けます（`vkstep` で `torch` / `gemm` / `vk` のチェックポイントを再開することはできず、逆も同様です）。
- 構成 `T` には `--matmul torch` が必要です。構成 `M` と `MINI` には `--matmul gemm` または `torch` が必要です。
- `train/chat.py` はインポート用のヘルパーライブラリであり、単体 CLI ではありません。チャット配信には `train/serve.py` を使用してください。
- `train/engine.py` は未設定時に `HSA_OVERRIDE_GFX_VERSION=10.3.0` を設定します。お使いの ROCm GPU に別のターゲットが必要な場合は上書きしてください。

## 設定

| 設定項目 | 場所 | デフォルト |
|---|---|---|
| `LITTLE_CORPUS` | 環境変数（`[a-z0-9_]+`） | 未設定（レガシーレイアウト） |
| `LITTLE_RUNS_DIR` | 環境変数 | `train/runs/<corpus>` |
| `LITTLE_TOKENS_DIR` | 環境変数 | `data/tokens/<corpus>` |
| `LITTLE_GEMM_LIB` | 環境変数 | `gemm/build/liblittle_gemm.so` または `little_gemm.dll` |
| `LITTLE_VK_BUILD` | 環境変数 | `vulkan/build` |
| `HIP_VISIBLE_DEVICES` | 環境変数（CPU 実行時に設定） | `--device cpu` 時は `-1` |
| `HSA_OVERRIDE_GFX_VERSION` | 環境変数（`train/engine.py`） | 未設定時は `10.3.0` |

## 開発

各サブプロジェクトのテストスイートを実行します。

```bash
uv run --project train pytest -c train/pyproject.toml train/tests -q
uv run --project data pytest -c data/pyproject.toml data/tests -q
uv run --project probe pytest probe/tests -q
uv run --project gemm pytest gemm/tests -q
uv run --project vulkan pytest vulkan/tests -q
```

Stage 0 のスループットプローブを実行します。

```bash
uv run --project probe python probe/bench.py --quick
```

## ライセンス

ルート直下の `LICENSE` ファイルはまだありません。サブモジュールの状況：`gemm/` はライセンスファイル未設定、`vulkan/` はライセンス未指定、`mimi-chess/` は `MIT © stellarie` です。Made with ♡ (๑˃ᴗ˂)ﻭ
