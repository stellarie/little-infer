"""Tests for the Simple Wikipedia cleaner, the filters, and the token writer.

No network and no parquet read: the tests drive the functions on strings, and
the token writer on the real tokenizer file.
"""
import importlib.util
import sys
import types

import numpy as np
import pytest
from tokenizers import Tokenizer

_injected_pyarrow = False
if importlib.util.find_spec("pyarrow") is None:
    _pa = types.ModuleType("pyarrow")
    _pa.parquet = types.ModuleType("pyarrow.parquet")
    sys.modules.setdefault("pyarrow", _pa)
    sys.modules.setdefault("pyarrow.parquet", _pa.parquet)
    _injected_pyarrow = True

import wiki_prep as w  # noqa: E402
from common import TOKENIZER_JSON, VOCAB_SIZE  # noqa: E402

if _injected_pyarrow:
    sys.modules.pop("pyarrow.parquet", None)
    sys.modules.pop("pyarrow", None)


@pytest.fixture(scope="module")
def tok():
    t = Tokenizer.from_file(str(TOKENIZER_JSON))
    assert t.get_vocab_size() == VOCAB_SIZE
    return t


def test_clean_drops_markup_lines_and_counts_them():
    text = "First line of prose.\n| row || cell\n== Heading ==\n* bullet\nLast line."
    cleaned, counts = w.clean_article(text)
    assert cleaned == "First line of prose.\nLast line."
    assert counts["markup_lines"] == 3


def test_clean_unwraps_links_and_removes_refs_and_comments():
    text = ('See [[The Marriage of Figaro (play)|the play]] today.'
            '<ref name="a">x</ref> End.<!-- hidden -->')
    cleaned, counts = w.clean_article(text)
    assert cleaned == "See the play today. End."
    assert counts["links"] == 1
    assert counts["refs"] == 1
    assert counts["comments"] == 1


def test_clean_collapses_spaces_and_keeps_paragraphs():
    cleaned, counts = w.clean_article("A  line\u00a0with   spaces.\n\n\nSecond paragraph.")
    assert cleaned == "A line with spaces.\nSecond paragraph."
    assert counts["markup_lines"] == 0


def test_clean_keeps_a_plain_wiki_untouched():
    text = "Pope Shenouda III was the 117th Pope of Alexandria.\nHe died in 2012."
    cleaned, counts = w.clean_article(text)
    assert cleaned == text
    assert counts["refs"] == counts["links"] == counts["markup_lines"] == 0


def test_keep_applies_word_filter_then_duplicate():
    counts = {k: 0 for k in w.COUNTERS}
    seen = set()
    assert w.keep("word " * 49, seen, counts) is False
    assert counts["under_50_words"] == 1
    assert w.keep("word " * 50, seen, counts) is True
    assert w.keep("word " * 50, seen, counts) is False
    assert counts["duplicate"] == 1
    assert w.keep("   ", seen, counts) is False
    assert counts["empty"] == 1
    assert counts["kept"] == 1


def test_append_docs_writes_uint16_with_eos_after_each(tok, tmp_path):
    texts = ["Hello world.", "A second article."]
    path = tmp_path / "ids.bin"
    with open(path, "wb") as f:
        n = w.append_docs(tok, texts, f)
    ids = np.fromfile(path, dtype=np.uint16)
    expected = []
    for text in texts:
        expected += tok.encode(text, add_special_tokens=False).ids + [w.EOS]
    assert n == len(ids) == len(expected)
    assert ids.tolist() == expected
    assert ids[-1] == 1


def test_data_files_maps_splits_to_parquet(monkeypatch, tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    names = ["train-00000-of-00001-a.parquet",
             "validation-00000-of-00001-b.parquet",
             "test-00000-of-00001-c.parquet"]
    for name in names:
        (d / name).write_bytes(b"x")
    monkeypatch.setattr(w, "RAW", tmp_path)
    assert [p.name for p in w.data_files("train")] == [names[0]]
    assert [p.name for p in w.data_files("val")] == [names[1]]


def test_article_rows_yield_only_kept_text():
    counts = {k: 0 for k in w.COUNTERS}
    seen = set()
    rows = ["| cell\n" + "prose " * 60, "short prose", "other " * 60]
    kept = []
    for row in rows:
        cleaned, removed = w.clean_article(row)
        for key, value in removed.items():
            counts[key] += value
        if w.keep(cleaned, seen, counts):
            kept.append(cleaned)
    assert len(kept) == 2
    assert counts["under_50_words"] == 1
    assert counts["markup_lines"] == 1


def test_keep_stores_8byte_blake2b_hashes_in_seen():
    counts = {k: 0 for k in w.COUNTERS}
    seen = set()
    article = "word " * 50
    assert w.keep(article, seen, counts) is True
    assert seen == {w.text_hash(article)}
    assert all(isinstance(h, int) for h in seen)


def test_dataset_revision_returns_unknown_when_offline(monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")

    class OfflineApi:
        def dataset_info(self, repo):
            raise OSError("offline")

    fake_hub.HfApi = OfflineApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert w.dataset_revision() == "unknown"
