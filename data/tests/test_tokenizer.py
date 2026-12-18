import pytest
pq = pytest.importorskip("pyarrow.parquet")
from tokenizers import Tokenizer

from common import RAW, SPECIALS, TOKENIZER_JSON, VOCAB_SIZE, shard_name

pytestmark = pytest.mark.skipif(
    not TOKENIZER_JSON.is_file() or not (RAW / shard_name(1)).is_file(),
    reason="tokenizer or shard missing",
)


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_file(str(TOKENIZER_JSON))


@pytest.fixture(scope="module")
def docs():
    pf = pq.ParquetFile(RAW / shard_name(1))
    batch = next(pf.iter_batches(batch_size=20, columns=["text"]))
    return batch.column(0).to_pylist()


def test_vocab_and_specials(tok):
    assert tok.get_vocab_size() == VOCAB_SIZE
    assert [tok.token_to_id(s) for s in SPECIALS] == [0, 1, 2]


def test_round_trip_20_docs(tok, docs):
    assert len(docs) == 20
    for text in docs:
        enc = tok.encode(text, add_special_tokens=False)
        assert tok.decode(enc.ids, skip_special_tokens=False) == text
        assert max(enc.ids) < VOCAB_SIZE


def test_round_trip_non_ascii_and_empty(tok):
    for text in ["", "café — naïve \U0001f600 中文", "a\n\n\tb  c"]:
        ids = tok.encode(text, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == text
