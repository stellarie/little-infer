"""check.py must pass on good data and fail loudly on each kind of bad data."""
import hashlib
import json

import numpy as np
import pytest

import check
from split import is_val


def find_ids(n_train: int, n_val: int) -> tuple[list[str], list[str]]:
    train, val, i = [], [], 0
    while len(train) < n_train or len(val) < n_val:
        doc_id = f"<urn:uuid:test-{i}>"
        i += 1
        if is_val(doc_id):
            if len(val) < n_val:
                val.append(doc_id)
        elif len(train) < n_train:
            train.append(doc_id)
    return train, val


def write_slice(root, tokenizer_json, train_ids, val_ids, train_extra=(), val_extra=()):
    def tokens(n_docs, extra):
        body = []
        for _ in range(n_docs):
            body += [5, 6, 7, check.EOS]
        return np.array(body + list(extra), dtype=np.uint16)

    train, val = tokens(len(train_ids), train_extra), tokens(len(val_ids), val_extra)
    train.tofile(root / "train.bin")
    val.tofile(root / "val.bin")
    (root / "train_ids.txt").write_text("\n".join(train_ids) + "\n")
    (root / "val_ids.txt").write_text("\n".join(val_ids) + "\n")
    meta = {
        "tokenizer_sha256": hashlib.sha256(tokenizer_json.read_bytes()).hexdigest(),
        "train_tokens": len(train),
        "val_tokens": len(val),
        "train_docs": len(train_ids),
        "val_docs": len(val_ids),
        "train_bin_bytes": train.nbytes,
        "val_bin_bytes": val.nbytes,
        "stray_special_tokens_in_text": 0,
    }
    (root / "meta.json").write_text(json.dumps(meta))
    return meta


@pytest.fixture
def env(tmp_path, monkeypatch):
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    root = tmp_path / "tokens"
    root.mkdir()
    monkeypatch.setattr(check, "TOKENS", root)
    monkeypatch.setattr(check, "TOKENIZER_JSON", tok)
    monkeypatch.setattr(check, "MIN_TRAIN_TOKENS", 100)
    train_ids, val_ids = find_ids(50, 5)
    return root, tok, train_ids, val_ids


def test_good_slice_passes(env):
    root, tok, train_ids, val_ids = env
    write_slice(root, tok, train_ids, val_ids)
    assert check.run() == []


def test_overlap_fails(env):
    root, tok, train_ids, val_ids = env
    write_slice(root, tok, train_ids + [val_ids[0]], val_ids)
    assert any("both train and val" in f for f in check.run())


def test_out_of_vocab_id_fails(env):
    root, tok, train_ids, val_ids = env
    meta = write_slice(root, tok, train_ids, val_ids, train_extra=[8192])
    assert any("max id 8192" in f for f in check.run())
    assert meta["train_tokens"] > 0


def test_size_mismatch_fails(env):
    root, tok, train_ids, val_ids = env
    write_slice(root, tok, train_ids, val_ids)
    with open(root / "train.bin", "ab") as f:
        f.write(b"\x00\x00")
    assert any("size" in f for f in check.run())


def test_shortfall_fails_loudly(env, monkeypatch):
    root, tok, train_ids, val_ids = env
    write_slice(root, tok, train_ids, val_ids)
    monkeypatch.setattr(check, "MIN_TRAIN_TOKENS", 10_000)
    assert any("short by" in f for f in check.run())


def test_tokenizer_change_fails(env):
    root, tok, train_ids, val_ids = env
    write_slice(root, tok, train_ids, val_ids)
    tok.write_text('{"changed": true}')
    assert any("sha256" in f for f in check.run())


def test_missing_file_fails(env):
    root, tok, train_ids, val_ids = env
    write_slice(root, tok, train_ids, val_ids)
    (root / "val.bin").unlink()
    assert any("missing file" in f for f in check.run())


def test_stray_specials_in_one_split_do_not_fail_other_split(env):
    root, tok, train_ids, val_ids = env
    meta = write_slice(root, tok, train_ids, val_ids, train_extra=[check.EOS])
    meta["stray_special_tokens_in_text"] = 1
    (root / "meta.json").write_text(json.dumps(meta))
    assert check.run() == []


def test_excess_eos_beyond_stray_specials_fails(env):
    root, tok, train_ids, val_ids = env
    meta = write_slice(root, tok, train_ids, val_ids, train_extra=[check.EOS, check.EOS])
    meta["stray_special_tokens_in_text"] = 1
    (root / "meta.json").write_text(json.dumps(meta))
    assert any("eos count" in f for f in check.run())
