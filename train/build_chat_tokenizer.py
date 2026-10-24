"""Build tokenizer/tokenizer-chat.json from tokenizer.json.

Three chat tokens go after the base vocabulary, so ids 0 to 8191 keep their
meaning and the run F tokenization stays valid. tokenizer.json is only read.

    uv run --project train python train/build_chat_tokenizer.py
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chatformat as fmt  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

WANT = {fmt.USER_ID: "<|user|>", fmt.ASSISTANT_ID: "<|assistant|>", fmt.END_ID: "<|end|>"}


def base_vocab(tok) -> dict:
    return {i: tok.id_to_token(i) for i in range(tok.get_vocab_size())}


def build(src: Path = fmt.TOKENIZER_JSON, dst: Path = fmt.TOKENIZER_CHAT_JSON) -> dict:
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(src))
    n_base = tok.get_vocab_size()
    if n_base != 8192:
        raise SystemExit(f"base vocabulary is {n_base}, expected 8192")
    before = base_vocab(tok)
    tok.add_special_tokens(fmt.CHAT_SPECIALS)
    for i, s in WANT.items():
        if tok.token_to_id(s) != i:
            raise SystemExit(f"{s} got id {tok.token_to_id(s)}, expected {i}")
    if tok.get_vocab_size() != fmt.MASKED_FROM:
        raise SystemExit(f"chat vocabulary is {tok.get_vocab_size()}, expected {fmt.MASKED_FROM}")
    for i, s in before.items():
        if tok.id_to_token(i) != s:
            raise SystemExit(f"base id {i} changed: {s!r} -> {tok.id_to_token(i)!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(dst))

    check = Tokenizer.from_file(str(dst))
    sample = "<|user|>Hi!<|end|><|assistant|>Hello.<|end|>"
    ids = check.encode(sample, add_special_tokens=False).ids
    if check.decode(ids, skip_special_tokens=False) != sample:
        raise SystemExit(f"round trip failed: {ids}")
    if hashlib.sha256(src.read_bytes()).hexdigest() != src_sha:
        raise SystemExit("tokenizer.json changed")
    return {"src": str(src), "src_sha256": src_sha, "dst": str(dst),
            "dst_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
            "base_vocab": n_base, "chat_vocab": check.get_vocab_size(),
            "ids": {s: check.token_to_id(s) for s in fmt.CHAT_SPECIALS},
            "sample_ids": ids}


def main():
    print(json.dumps(build(), indent=2))


if __name__ == "__main__":
    main()
