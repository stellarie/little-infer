"""Tests for the English Wikipedia prep: rebuild, split, budget, and the CLI.

The fixtures are small Parquet files written in tmp_path. No test uses the
network. Tokenizers use vocab 300 so the tests stay fast.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
from tokenizers import Tokenizer

import wikien_prep as w
from split import is_val

DATA = Path(__file__).resolve().parents[1]
EOS = 1
VOCAB = 300
CLI_VOCAB = 270  # one tiny shard cannot support 300 merges
META_KEYS = {
    "dataset", "revision", "dtype", "vocab_size", "special_ids", "doc_separator",
    "filters", "tokenizer_sha256", "limit", "splits", "budget", "shards_used",
    "bytes_per_token", "val_fraction",
}


def chunk_text(art_id: str, k: int) -> str:
    words = " ".join(f"w{art_id}x{k}y{j % 7}" for j in range(20))
    return f"CHUNK{art_id}N{k} {words}"


def article_rows(art_id: str, n_chunks: int = 4, shuffle_seed=None) -> list:
    rows = [(art_id, k, chunk_text(art_id, k)) for k in range(n_chunks)]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    return rows


def expected_text(art_id: str, n_chunks: int = 4) -> str:
    return "\n".join(chunk_text(art_id, k) for k in range(n_chunks))


def write_shard(raw: Path, index: int, rows: list) -> Path:
    (raw / "data").mkdir(parents=True, exist_ok=True)
    path = raw / "data" / f"train-{index:05d}-of-00043-fixture.parquet"
    table = pa.table({
        "id": pa.array([r[0] for r in rows], pa.string()),
        "text": pa.array([r[2] for r in rows], pa.string()),
        "chunk_id": pa.array([r[1] for r in rows], pa.int64()),
    })
    pq.write_table(table, path, row_group_size=7)
    return path


def ids_with(val: bool, n: int, start: int = 0) -> list:
    out, i = [], start
    while len(out) < n:
        if is_val(str(i)) == val:
            out.append(str(i))
        i += 1
    return out


@pytest.fixture
def corpus(tmp_path):
    """Three shards (indices 0, 11, 22) of shuffled-chunk articles."""
    raw = tmp_path / "raw"
    train_ids = ids_with(False, 90)
    val_ids = ids_with(True, 6)
    shuffled = list(train_ids)
    random.Random(1).shuffle(shuffled)
    per = len(shuffled) // 3
    # Each shard opens with two val articles, so an early budget stop keeps val.
    groups = [val_ids[2 * n:2 * n + 2] + shuffled[per * n:per * (n + 1)] for n in range(3)]
    files = []
    for index, group in zip((0, 11, 22), groups):
        rows = [r for i, a in enumerate(group) for r in article_rows(a, 4, shuffle_seed=i)]
        files.append(write_shard(raw, index, rows))
    every = [a for g in groups for a in g]
    return {"raw": raw, "files": files, "train": set(train_ids), "val": set(val_ids),
            "articles": every, "tmp": tmp_path}


@pytest.fixture
def tokenizer_json(corpus):
    texts = (expected_text(a) for a in corpus["articles"])
    out = corpus["tmp"] / "tok" / "tokenizer.json"
    w.train_tokenizer(texts, out, VOCAB)
    return out


def decode_docs(path: Path, tok: Tokenizer) -> dict:
    """Return {article id: text} for every eos-terminated doc in a token file."""
    ids = np.fromfile(path, dtype=np.uint16).tolist()
    docs, cur = {}, []
    for t in ids:
        if t == EOS:
            text = tok.decode(cur)
            docs[text.split()[0].removeprefix("CHUNK").split("N")[0]] = text
            cur = []
        else:
            cur.append(t)
    assert not cur, "file does not end with eos"
    return docs


def test_shard_order_spaces_the_first_shards():
    assert w.SHARD_ORDER[:6] == [0, 11, 22, 33, 1, 12]
    assert sorted(w.SHARD_ORDER) == list(range(43))


def test_rebuild_sorts_shuffled_chunks_per_article(corpus):
    got = dict(w.rebuild_articles(corpus["files"]))
    assert set(got) == set(corpus["articles"])
    for art_id, text in got.items():
        assert text == expected_text(art_id)


def test_rebuild_joins_an_article_split_across_two_shards(tmp_path):
    raw = tmp_path / "raw"
    a = article_rows("100", 6, shuffle_seed=3)
    head = [r for r in a if r[1] < 3]
    tail = [r for r in a if r[1] >= 3]
    first = write_shard(raw, 0, article_rows("50", 3) + head)
    second = write_shard(raw, 1, tail + article_rows("200", 3))
    got = list(w.rebuild_articles([first, second]))
    assert [i for i, _ in got] == ["50", "100", "200"]
    assert dict(got)["100"] == expected_text("100", 6)


def test_rebuild_limit_stops_after_that_many_rows_and_keeps_the_open_article(corpus):
    stats = {}
    got = list(w.rebuild_articles(corpus["files"], limit=6, stats=stats))
    assert stats["rows"] == 6
    assert len(got) == 2
    assert got[1][1].count("\n") == 1  # two chunks of the second article


def test_keep_stores_hashes_not_text_and_drops_duplicates():
    counts = w.new_counts()
    seen = set()
    text = "word " * 60
    assert w.keep(text, seen, counts) is True
    assert w.keep(text, seen, counts) is False
    assert counts["duplicate"] == 1
    assert all(isinstance(x, int) for x in seen)
    assert w.keep("short text", seen, counts) is False
    assert counts["under_50_words"] == 1


def test_tokenizer_keeps_specials_at_ids_0_1_2(tokenizer_json):
    tok = Tokenizer.from_file(str(tokenizer_json))
    assert [tok.token_to_id(s) for s in ("<|bos|>", "<|eos|>", "<|pad|>")] == [0, 1, 2]
    assert tok.get_vocab_size() <= VOCAB


def test_train_articles_skip_val_ids_and_respect_the_byte_cap(corpus):
    all_texts = list(w.cleaned_train_articles(corpus["files"], 10**9))
    assert len(all_texts) == len(corpus["train"])
    assert not any(t.split()[0].removeprefix("CHUNK").split("N")[0] in corpus["val"]
                   for t in all_texts)
    capped = list(w.cleaned_train_articles(corpus["files"], 3000))
    assert 0 < len(capped) < len(all_texts)
    assert sum(len(t.encode()) for t in capped[:-1]) < 3000


def test_no_article_lands_in_both_splits_and_each_follows_the_hash(corpus, tokenizer_json):
    out = corpus["tmp"] / "out"
    w.write_tokens(corpus["files"], tokenizer_json, out, budget=10**12)
    tok = Tokenizer.from_file(str(tokenizer_json))
    train = decode_docs(out / "train.bin", tok)
    val = decode_docs(out / "val.bin", tok)
    assert set(train) == corpus["train"]
    assert set(val) == corpus["val"]
    assert not set(train) & set(val)
    assert all(not is_val(i) for i in train) and all(is_val(i) for i in val)
    for art_id, text in {**train, **val}.items():
        assert text == expected_text(art_id)


def test_budget_stops_early_and_meta_records_provenance(corpus, tokenizer_json):
    out = corpus["tmp"] / "out"
    full = w.write_tokens(corpus["files"], tokenizer_json, corpus["tmp"] / "full",
                          budget=10**12)
    assert full["budget_met"] is False
    assert full["shards_used"] == [p.name for p in corpus["files"]]

    budget = full["train_tokens"] // 4
    meta = w.write_tokens(corpus["files"], tokenizer_json, out, budget=budget, chunk=4)
    assert meta["budget_met"] is True
    assert budget <= meta["train_tokens"] < full["train_tokens"]
    assert meta["shards_used"] == [corpus["files"][0].name]
    on_disk = json.loads((out / "meta.json").read_text())
    assert META_KEYS <= set(on_disk)
    assert on_disk["revision"] == w.REVISION == "b409d5b1d662a2d68ba6191378a0f4be02424b8c"
    assert on_disk["dataset"] == "simple-pretraining/wikipedia_chunked"
    assert on_disk["budget"] == budget
    assert on_disk["val_fraction"] == 0.01
    assert on_disk["train_tokens"] == (out / "train.bin").stat().st_size // 2


def test_bytes_per_token_is_val_utf8_bytes_over_val_tokens_without_eos(corpus, tokenizer_json):
    out = corpus["tmp"] / "out"
    meta = w.write_tokens(corpus["files"], tokenizer_json, out, budget=10**12)
    tok = Tokenizer.from_file(str(tokenizer_json))
    val = decode_docs(out / "val.bin", tok)
    n_bytes = sum(len(t.encode("utf-8")) for t in val.values())
    n_tokens = (out / "val.bin").stat().st_size // 2 - len(val)
    assert meta["bytes_per_token"] == pytest.approx(n_bytes / n_tokens)
    assert meta["val_tokens"] == (out / "val.bin").stat().st_size // 2
    assert not list(out.glob("*.tmp"))


def cli(args, corpus=None, cwd=DATA):
    env = {k: v for k, v in os.environ.items() if k != "LITTLE_CORPUS"}
    if corpus is not None:
        env["LITTLE_CORPUS"] = corpus
    return subprocess.run([sys.executable, str(DATA / "wikien_prep.py"), *map(str, args)],
                          cwd=cwd, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("corpus_env", [None, "", "other"])
def test_cli_refuses_a_corpus_other_than_wikien_and_writes_nothing(corpus, corpus_env):
    out = corpus["tmp"] / "refused"
    tok_out = corpus["tmp"] / "refused_tok" / "tokenizer.json"
    for extra in ([], ["--train-tokenizer"], ["--download-only"]):
        proc = cli(["--raw-dir", corpus["raw"], "--out-dir", out, "--tokenizer-out", tok_out,
                    "--no-download", *extra], corpus_env)
        assert proc.returncode != 0
        assert "refusing to run" in proc.stderr
    assert not out.exists() and not tok_out.parent.exists()


def test_cli_end_to_end_with_limit_rebuilds_articles_in_order(corpus):
    tok_out = corpus["tmp"] / "tok" / "cli_tokenizer.json"
    common = ["--raw-dir", corpus["raw"], "--tokenizer-out", tok_out, "--vocab-size", CLI_VOCAB,
              "--no-download"]
    proc = cli([*common, "--train-tokenizer", "--tokenizer-shards", 1,
                "--tokenizer-cap-mb", 1], "wikien")
    assert proc.returncode == 0, proc.stderr
    out = corpus["tmp"] / "cli_out"
    proc = cli([*common, "--out-dir", out, "--limit", 2000, "--budget", 1e9], "wikien")
    assert proc.returncode == 0, proc.stderr
    meta = json.loads((out / "meta.json").read_text())
    assert meta["limit"] == 2000 and META_KEYS <= set(meta)
    assert meta["shards_used"] == [p.name for p in corpus["files"]]
    tok = Tokenizer.from_file(str(tok_out))
    docs = {**decode_docs(out / "train.bin", tok), **decode_docs(out / "val.bin", tok)}
    assert set(docs) == set(corpus["articles"])
    assert all(text == expected_text(i) for i, text in docs.items())
    assert meta["tokenizer_sha256"] == __import__("hashlib").sha256(
        tok_out.read_bytes()).hexdigest()


def test_cli_stops_when_a_small_budget_is_met(corpus):
    tok_out = corpus["tmp"] / "tok" / "t.json"
    common = ["--raw-dir", corpus["raw"], "--tokenizer-out", tok_out, "--vocab-size", CLI_VOCAB,
              "--no-download"]
    assert cli([*common, "--train-tokenizer", "--tokenizer-shards", 1], "wikien").returncode == 0
    out = corpus["tmp"] / "o"
    proc = cli([*common, "--out-dir", out, "--budget", 500,
                "--chunk", 4], "wikien")
    assert proc.returncode == 0, proc.stderr
    meta = json.loads((out / "meta.json").read_text())
    assert meta["budget"] == 500 and meta["budget_met"] is True
    assert meta["shards_used"] == [corpus["files"][0].name]


def test_cli_asks_for_a_tokenizer_before_writing_tokens(corpus):
    proc = cli(["--raw-dir", corpus["raw"], "--out-dir", corpus["tmp"] / "o",
                "--tokenizer-out", corpus["tmp"] / "none.json", "--no-download"], "wikien")
    assert proc.returncode != 0 and "--train-tokenizer" in proc.stderr
    assert not (corpus["tmp"] / "o").exists()


def test_download_pins_the_revision_and_skips_present_files(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(repo, **kwargs):
        calls.append((repo, kwargs))
        write_shard(Path(kwargs["local_dir"]), 11, article_rows("1"))

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    path = w.download_shard(tmp_path, 11)
    assert len(calls) == 1
    repo, kwargs = calls[0]
    assert repo == "simple-pretraining/wikipedia_chunked"
    assert kwargs["revision"] == w.REVISION
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["allow_patterns"] == ["data/train-00011-of-00043-*.parquet"]
    assert w.download_shard(tmp_path, 11) == path
    assert len(calls) == 1  # the present file is not fetched again


def test_missing_val_split_fails_loudly_and_leaves_no_token_files(corpus, tokenizer_json):
    train_only = write_shard(corpus["tmp"] / "tr", 0, [
        r for a in sorted(corpus["train"])[:5] for r in article_rows(a)])
    out = corpus["tmp"] / "novalout"
    with pytest.raises(SystemExit, match="no validation tokens"):
        w.write_tokens([train_only], tokenizer_json, out, budget=10**12)
    assert not list(out.glob("*.bin")) and not list(out.glob("*.tmp"))
    assert not (out / "meta.json").exists()
