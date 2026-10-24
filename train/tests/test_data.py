import numpy as np
import pytest

from common import TOKENS
from data import IndexLog, Sampler, chunk_count, gather, index_hash, val_subset


def test_sampler_order_is_fixed_by_seed_and_covers_each_chunk_once():
    a, b = Sampler(1000, 8, seed=7), Sampler(1000, 8, seed=7)
    c = Sampler(1000, 8, seed=8)
    steps = a.steps_available()
    seen = np.concatenate([a.indexes(s) for s in range(steps)])
    assert len(set(seen.tolist())) == len(seen) == steps * 8
    assert all((a.indexes(s) == b.indexes(s)).all() for s in range(steps))
    assert any((a.indexes(s) != c.indexes(s)).any() for s in range(steps))
    with pytest.raises(IndexError):
        a.indexes(steps)


def test_logged_hash_equals_hash_of_the_sampler_order():
    s = Sampler(5000, 8, seed=1234)
    log = IndexLog(100)
    for step in range(120):
        log.add(s.indexes(step))
    assert log.count == 100
    assert log.hexdigest() == index_hash(s, 100)
    assert index_hash(Sampler(5000, 8, seed=1235), 100) != log.hexdigest()


def test_gather_returns_shifted_windows():
    tokens = np.arange(100, dtype=np.uint16)
    b = gather(tokens, [0, 2], ctx=10).numpy()
    assert b.shape == (2, 11)
    np.testing.assert_array_equal(b[0], np.arange(0, 11))
    np.testing.assert_array_equal(b[1], np.arange(20, 31))
    assert chunk_count(100, 10) == 9  # chunk 9 would need token 100


def test_val_subset_is_sorted_unique_and_about_2m_tokens():
    ids = val_subset(12_227)
    assert (np.diff(ids) > 0).all()
    assert ids[0] == 0 and ids[-1] == 12_226
    assert abs(len(ids) * 512 - 2_000_000) < 1000


@pytest.mark.skipif(not (TOKENS / "val.bin").exists(), reason="data/tokens missing")
def test_real_token_files_match_meta():
    from data import meta, open_tokens
    m = meta()
    val = open_tokens("val")
    assert len(val) == m["val_tokens"]
    assert len(open_tokens("train")) == m["train_tokens"]
    batch = gather(val, [0, chunk_count(len(val)) - 1])
    assert int(batch.max()) < m["vocab_size"]
