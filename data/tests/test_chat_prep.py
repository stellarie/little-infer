"""Tests for data/chat_prep.py list-format messages and pre-pad template_tokens."""
import importlib.util
import io
import sys
import types

_injected_pyarrow = False
if importlib.util.find_spec("pyarrow") is None:
    pa = types.ModuleType("pyarrow")
    pa.parquet = types.ModuleType("pyarrow.parquet")
    sys.modules.setdefault("pyarrow", pa)
    sys.modules.setdefault("pyarrow.parquet", pa.parquet)
    _injected_pyarrow = True

_orig_path = list(sys.path)
_orig_common = sys.modules.get("common")
import chat_prep  # noqa: E402
sys.path[:] = _orig_path
if _orig_common is None:
    sys.modules.pop("common", None)
else:
    sys.modules["common"] = _orig_common
if _injected_pyarrow:
    sys.modules.pop("pyarrow.parquet", None)
    sys.modules.pop("pyarrow", None)


class FakeEnc:
    def __init__(self, ids):
        self.ids = ids


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return FakeEnc([10 + i for i in range(len(text.split()))])


def test_to_turns_supports_list_format_content():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hi there"}]},
    ]
    turns, reason = chat_prep.to_turns(messages)
    assert reason is None
    assert turns == [("hello world", "hi there")]


def test_prep_split_counts_template_tokens_before_pad(monkeypatch):
    def fake_iter_messages(name, split):
        if name == "smoltalk":
            yield [
                {"role": "user", "content": "one two"},
                {"role": "assistant", "content": "three four five"},
            ]

    monkeypatch.setattr(chat_prep, "iter_messages", fake_iter_messages)
    ids_buf, mask_buf = io.BytesIO(), io.BytesIO()
    counts = {}
    written = chat_prep.prep_split(FakeTok(), "train", set(), counts, ids_buf, mask_buf)
    assert written == 1
    # 2 user + 3 assistant + 4 template specials = 9 tokens (not padded CTX=512).
    assert counts["smoltalk"]["template_tokens"] == 9
    assert counts["smoltalk"]["assistant_tokens"] == 4
    assert len(ids_buf.getvalue()) == chat_prep.CTX * 2
    assert len(mask_buf.getvalue()) == chat_prep.CTX


def test_prep_split_encodes_once_and_buffers_writes(monkeypatch):
    class CountingTok(FakeTok):
        def __init__(self):
            self.calls = 0

        def encode(self, text, add_special_tokens=False):
            self.calls += 1
            return super().encode(text, add_special_tokens=add_special_tokens)

    class CountingBytesIO(io.BytesIO):
        def __init__(self):
            super().__init__()
            self.writes = 0

        def write(self, b):
            self.writes += 1
            return super().write(b)

    def fake_iter_messages(name, split):
        if name == "smoltalk":
            for i in range(5):
                yield [
                    {"role": "user", "content": f"question number {i}"},
                    {"role": "assistant", "content": f"answer number {i}"},
                ]

    monkeypatch.setattr(chat_prep, "iter_messages", fake_iter_messages)
    tok = CountingTok()
    ids_buf, mask_buf = CountingBytesIO(), CountingBytesIO()
    counts = {}
    written = chat_prep.prep_split(tok, "train", set(), counts, ids_buf, mask_buf, buffer_rows=3)
    assert written == 5
    # 5 single-turn conversations -> 2 encodes each (10 total, not 20).
    assert tok.calls == 10
    # 5 rows with buffer_rows=3 -> 2 flushes (3 + 2).
    assert ids_buf.writes == 2
    assert mask_buf.writes == 2
    assert len(ids_buf.getvalue()) == 5 * chat_prep.CTX * 2
    assert len(mask_buf.getvalue()) == 5 * chat_prep.CTX
