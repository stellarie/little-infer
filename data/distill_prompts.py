"""Build the distill prompt pool: short, non-code, child-level questions.

The pool is the input of teacher generation. Each kept prompt is one JSON line:

    {"id": "9c1f0b3a7d22", "source": "seed", "prompt": "What color is the sky?"}

The id is the first 12 hex characters of the SHA-256 hash of the prompt text.
A resumed generation run therefore skips an answered prompt by content, not by
position, and a regenerated pool keeps the same ids for the same prompts.

Sources, in this order:
1. ``data/distill_seed.txt``, 300 hand-written child questions.
2. The first user turn of every row of the chat train split in ``data/raw/chat``.
   The split rule is the one in ``data/chat_prep.py``: files named ``train`` and
   the dolly stable-hash split, so the prompt pool and the chat token set agree.

Drops: empty prompts, requests for code, roleplay and act-as prompts, and
prompts over 32 tokens of the chat tokenizer. Seeds keep the 64-token limit.
Exact duplicates are dropped, keeping the seed name as the source.

Order: every seed first, then questions and statements at four to one, so
questions fill at least 80 percent of any run while the questions last.

    uv run --project data python data/distill_prompts.py

The chat tokenizer is ``tokenizer/tokenizer-chat.json``, or
``tokenizer/name/tokenizer-chat.json`` under ``LITTLE_CORPUS=name``.

``chat_prep`` is imported inside ``iter_chat_prompts`` because it pulls in
``train/chatformat.py``, which imports a module named ``common``. Under pytest
that name is ``data/common.py``, so the import must stay out of module load.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

from common import TOKENIZER_CHAT_JSON

DATA = Path(__file__).resolve().parent
SEED_TXT = DATA / "distill_seed.txt"
OUT = DATA / "raw" / "distill" / "prompts.jsonl"
MAX_TOKENS = 64
MAX_TOKENS_CHAT = 32
QUESTION_SHARE = 0.8
SHUFFLE_SEED = 20261021
CODE_TERMS = ("code", "coding", "codes", "function", "functions", "python",
              "script", "scripts", "sql", "program", "programs", "programming")
ROLEPLAY_RE = re.compile(
    r"\b(?:act as|pretend|role\s*play|roleplay|you are a)\b", re.IGNORECASE)


def normalize(text: str) -> str:
    """One line, single spaces. The teacher sees this text, not the raw row."""
    return " ".join((text or "").split())


def is_code_request(text: str) -> bool:
    """True for a prompt that asks for code, a program, or a SQL query."""
    if "`" in text:
        return True
    words = [w.strip(".,!?;:()[]\"'") for w in text.lower().split()]
    return any(w in CODE_TERMS for w in words)


def is_roleplay(text: str) -> bool:
    """True for a prompt that asks the model to act as somebody else."""
    return bool(ROLEPLAY_RE.search(text))


def is_question(text: str) -> bool:
    """True for a prompt that ends in a question mark."""
    return text.rstrip().endswith("?")


def prompt_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOKENIZER_CHAT_JSON))


def count_tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def review_prompt(tok, text: str, max_tokens: int = MAX_TOKENS):
    """Return ``(keep, reason)`` for one normalized prompt."""
    if not text:
        return False, "empty"
    if is_code_request(text):
        return False, "code"
    if is_roleplay(text):
        return False, "roleplay"
    if count_tokens(tok, text) > max_tokens:
        return False, "long"
    return True, None


def load_seeds(path: Path = SEED_TXT) -> list:
    """Lines of the seed file. Blank lines and ``#`` comment lines are ignored."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = normalize(line)
        if text and not text.startswith("#"):
            out.append(text)
    return out


def message_text(m: dict) -> str:
    """The text of one chat message. Content is a string or a list of parts."""
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") for p in c
                     if isinstance(p, dict) and p.get("type") == "text")
    return (c or "").strip()


def first_user_text(messages) -> str:
    """The first user turn of one chat row, or an empty string."""
    for m in messages:
        if (m.get("role") or "") == "user":
            return normalize(message_text(m))
    return ""


def iter_chat_prompts(names=None):
    """Yield ``(dataset, prompt)`` for the first user turn of each train row."""
    import chat_prep
    for name in (names or chat_prep.ORDER):
        for messages in chat_prep.iter_messages(name, "train"):
            yield name, first_user_text(messages)


def order_records(records, seed: int = SHUFFLE_SEED,
                  question_share: float = QUESTION_SHARE) -> list:
    """All seeds first, then questions and statements at 4 to 1.

    The Thread of 2026-10-22 asks for two things: every seed question at the head
    of the order, and questions filling at least 80 percent of a run. Four
    questions for every statement holds that share for every prefix while the
    questions last; the leftovers of whichever group runs out follow at the end.
    """
    rng = random.Random(seed)
    seeds = [r for r in records if r["source"] == "seed"]
    questions = [r for r in records if r["source"] != "seed" and is_question(r["prompt"])]
    statements = [r for r in records if r["source"] != "seed" and not is_question(r["prompt"])]
    for group in (seeds, questions, statements):
        rng.shuffle(group)
    per_question = max(1, round(question_share / (1.0 - question_share)))
    tail, qi, si = [], 0, 0
    while qi < len(questions) or si < len(statements):
        for _ in range(per_question):
            if qi < len(questions):
                tail.append(questions[qi])
                qi += 1
        if si < len(statements):
            tail.append(statements[si])
            si += 1
    return seeds + tail


def build_pool(seeds, chat, tok, seed: int = SHUFFLE_SEED, max_tokens: int = MAX_TOKENS,
               max_tokens_chat: int = MAX_TOKENS_CHAT):
    """Filter, dedupe and order. Returns ``(records, counts)``.

    ``seeds`` is a list of prompt strings. ``chat`` yields ``(dataset, prompt)``.
    Seeds come first, so a seed keeps its source name when a chat row repeats it.
    Seeds keep the 64-token limit; chat rows must fit 32 tokens.
    """
    counts = {"seed_lines": len(seeds), "seed_kept": 0, "chat_rows": 0,
              "chat_kept": 0, "dropped_empty": 0, "dropped_code": 0,
              "dropped_roleplay": 0, "dropped_long": 0, "dropped_duplicate": 0,
              "kept": 0, "by_source": {}}
    seen, records = set(), []

    def take(source, text, is_seed):
        limit = max_tokens if is_seed else max_tokens_chat
        keep, reason = review_prompt(tok, text, limit)
        if not keep:
            counts[f"dropped_{reason}"] += 1
            return
        if text.lower() in seen:
            counts["dropped_duplicate"] += 1
            return
        seen.add(text.lower())
        records.append({"id": prompt_id(text), "source": source, "prompt": text})
        counts["kept"] += 1
        if is_seed:
            counts["seed_kept"] += 1
        else:
            counts["chat_kept"] += 1
        counts["by_source"][source] = counts["by_source"].get(source, 0) + 1

    for text in seeds:
        take("seed", text, True)
    for name, text in chat:
        counts["chat_rows"] += 1
        take(name, text, False)
    ordered = order_records(records, seed)
    questions = sum(1 for r in ordered if is_question(r["prompt"]))
    counts["questions_kept"] = questions
    counts["question_share"] = round(questions / max(1, len(ordered)), 3)
    head = ordered[:12000]
    counts["question_share_first_12000"] = round(
        sum(1 for r in head if is_question(r["prompt"])) / max(1, len(head)), 3)
    return ordered, counts


def write_prompts(records, path: Path = OUT):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=Path, default=SEED_TXT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="token limit for the seed questions")
    ap.add_argument("--max-tokens-chat", type=int, default=MAX_TOKENS_CHAT,
                    help="token limit for chat prompts")
    ap.add_argument("--shuffle-seed", type=int, default=SHUFFLE_SEED)
    ap.add_argument("--limit-chat", type=int, default=0,
                    help="scan at most this many chat rows per dataset; 0 scans all")
    args = ap.parse_args()

    tok = load_tokenizer()
    seeds = load_seeds(args.seeds)
    if not seeds:
        sys.exit(f"no seeds at {args.seeds}")
    print(f"seeds: {len(seeds)}", flush=True)

    def chat_rows():
        from chat_prep import ORDER, iter_messages
        for name in ORDER:
            t0, n = time.perf_counter(), 0
            for messages in iter_messages(name, "train"):
                n += 1
                if args.limit_chat and n > args.limit_chat:
                    break
                yield name, first_user_text(messages)
            print(f"chat {name}: {n} rows in {time.perf_counter() - t0:.0f}s", flush=True)

    records, counts = build_pool(seeds, chat_rows(), tok, args.shuffle_seed,
                                 args.max_tokens, args.max_tokens_chat)
    counts["shuffle_seed"] = args.shuffle_seed
    counts["max_tokens"] = args.max_tokens
    counts["max_tokens_chat"] = args.max_tokens_chat
    counts["tokenizer"] = str(TOKENIZER_CHAT_JSON)
    written = write_prompts(records, args.out)
    counts["written"] = written
    print(json.dumps(counts, indent=2), flush=True)
    print(f"wrote {written} prompts to {args.out}", flush=True)


if __name__ == "__main__":
    main()
