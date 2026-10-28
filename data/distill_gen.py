"""Ask the teacher model for one short answer per prompt, and filter the answer.

The teacher is Momo through a llama.cpp OpenAI-compatible endpoint. Requests
send ``chat_template_kwargs.enable_thinking = false``, so no reasoning text is
requested.

An R1 teacher ignores that switch and always writes ``<think>...</think>`` before
the answer. ``strip_think`` removes the block before the filters run. The answer
row keeps the teacher text under ``raw``, so a filter change can rerun without
new requests. For an R1 teacher pass ``--max-tokens 1024``, and start the server
with ``--reasoning-format none`` so the think text stays in ``content``. A server
that returns ``reasoning_content`` apart is joined back into one ``raw`` string.

Every result is appended to the answers file as soon as it arrives, one JSON
line per prompt. A crash loses at most the request in flight. A restart reads
the file and requests only the prompts whose id is not in it yet.

The answer filter drops an answer for the first reason that applies:

    think      a think block that never closes (the reply ran out of tokens)
    empty      no text
    long       more than 80 words
    backtick   contains a backtick
    hash       contains #
    list       a bullet or a numbered marker at the start of a line
    url        contains http://, https://, or www.
    refusal    starts with "I can't", "I cannot", or "As an AI"
    persona    names the teacher or the reader after the persona: Momo, imouto, Onii-chan, persona
    kaomoji    a tilde, an emoticon face, or a decorative symbol
    non_ascii  more than 10 percent of the characters are not ASCII

Rejected answers stay in the file with ``kept: false`` and a ``reason``, so the
drop counts are reproducible and a restart does not pay for them twice.

    uv run --project data python data/distill_gen.py --fake --limit 5
    uv run --project data python data/distill_gen.py --limit 200
    uv run --project data python data/distill_gen.py --exclude-answers OLD_ANSWERS.jsonl

``--exclude-answers PATH`` skips every prompt id that PATH holds, kept or
dropped. Repeat it for more files. Those ids are never sent to the teacher.

``--fake`` replaces the network with canned answers. It is for tests and for a
pipeline check with the GPU resting. ``--fake-answer TEXT`` replaces the canned
answers with the given text; repeat it for more than one.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent
PROMPTS = DATA / "raw" / "distill" / "prompts.jsonl"
ANSWERS = DATA / "raw" / "distill" / "answers.jsonl"

SYSTEM = ("Answer like a kind teacher talking to a 7-year-old. Use simple "
          "English. Use 1 to 3 short sentences. No lists, no code, no markdown.")
MAX_WORDS = 80
MAX_NON_ASCII = 0.10
DEFAULT_BASE_URL = "http://127.0.0.1:8091"
DEFAULT_MODEL = "momo"

LIST_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s", re.MULTILINE)
URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
PERSONA_RE = re.compile(r"\bon[i]+\s*-?\s*chan\b|\bmomo\b|\bimouto\b|\bpersona\b", re.IGNORECASE)
KAOMOJI_RE = re.compile(r"[~^☆★♪♥♡✧\u30fb\uff5e]|\([^()\s]{0,10}[\^_][^()\s]{0,10}\)")
WEB_CLAIM_RE = re.compile(
    r"\b(?:i will|i'll|let me|let us|we will|let's)\b[^.!?]*?"
    r"\b(?:search|look up|look it up|check online|check the web|"
    r"use a computer|use the internet|find out online|look online)\b",
    re.IGNORECASE)
REFUSALS = ("i can't", "i cannot", "as an ai")
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

DEFAULT_FAKE = (
    "The sky is blue because sunlight is scattered by the air.",
    "A cow says moo.",
    "Two plus two is four.",
)


def non_ascii_share(text: str) -> float:
    return sum(1 for ch in text if ord(ch) > 127) / max(1, len(text))


def strip_web_claim(text: str, min_words: int = 6):
    """Remove leading sentences that promise a web search the model cannot make.

    The teacher sometimes opens with "I will look up ..." and then answers
    anyway, or opens with only that sentence. A claim is a bad target for a
    student with no tools, so the leading claim sentences are removed and the
    rest is kept. Returns (text, changed, dropped). An answer is dropped when
    too little text is left to teach anything.
    """
    sentences = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    sentences = [s for s in sentences if s]
    changed = False
    while sentences and WEB_CLAIM_RE.search(sentences[0]):
        sentences.pop(0)
        changed = True
    while sentences and WEB_CLAIM_RE.search(sentences[-1]):
        sentences.pop()
        changed = True
    out = " ".join(sentences).strip()
    dropped = changed and len(out.split()) < min_words
    return out, changed, dropped


def strip_think(text: str):
    """Remove one leading think block. Returns ``(text, closed)``.

    Leading whitespace goes first. ``closed`` is True when the block ends or when
    the text has none. A block that opens and never closes returns ``("", False)``,
    because the reply stopped inside the reasoning and holds no answer.
    """
    body = (text or "").lstrip()
    if not body.startswith(THINK_OPEN):
        return body, True
    end = body.find(THINK_CLOSE)
    if end < 0:
        return "", False
    return body[end + len(THINK_CLOSE):].lstrip(), True


def review_answer(raw: str):
    """Return ``(answer, reason)`` for one teacher reply: the answer is the reply
    without its think block, and the reason is None when the answer is kept."""
    answer, _ = strip_think(raw)
    return answer, filter_answer(raw)


def is_refusal(text: str) -> bool:
    low = text.strip().lower().replace("\u2019", "'")
    return low.startswith(REFUSALS)


def filter_answer(text: str):
    """Return None to keep the answer, or the reason to drop it.

    The text may still hold a leading think block. A block that never closes, or
    a think tag left after the block, gives the reason ``think``.
    """
    text, closed = strip_think(text)
    if not closed or THINK_OPEN in text or THINK_CLOSE in text:
        return "think"
    if not text or not text.strip():
        return "empty"
    if len(text.split()) > MAX_WORDS:
        return "long"
    if "`" in text:
        return "backtick"
    if "#" in text:
        return "hash"
    if LIST_RE.search(text):
        return "list"
    if URL_RE.search(text):
        return "url"
    if is_refusal(text):
        return "refusal"
    if PERSONA_RE.search(text):
        return "persona"
    if KAOMOJI_RE.search(text):
        return "kaomoji"
    if non_ascii_share(text) > MAX_NON_ASCII:
        return "non_ascii"
    return None


class FakeTeacher:
    """Canned answers. ``fail_at=N`` raises on the Nth call, to test a crash."""

    def __init__(self, answers=None, fail_at=None, model="fake"):
        self.answers = list(answers or DEFAULT_FAKE)
        self.fail_at = fail_at
        self.model = model
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt: str) -> dict:
        with self._lock:
            self.calls += 1
            calls = self.calls
        if self.fail_at is not None and calls >= self.fail_at:
            raise RuntimeError(f"fake teacher stopped on call {calls}")
        answer = self.answers[(calls - 1) % len(self.answers)]
        return {"answer": answer, "completion_tokens": len(answer.split()),
                "latency_s": 0.0}


class HttpTeacher:
    """One chat completion per prompt against the llama.cpp server.

    ``complete`` returns the teacher text under ``answer``, think block included.
    A reply with ``reasoning_content`` apart is joined into one think block. An
    empty ``content`` leaves the block open, so the filter reports ``think``.
    """

    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 temperature: float = 0.3, max_tokens: int = 96,
                 timeout: float = 180.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries

    def body(self, prompt: str) -> bytes:
        return json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")

    def complete(self, prompt: str) -> dict:
        url = f"{self.base_url}/v1/chat/completions"
        data = self.body(prompt)
        payload = None
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(url, data=data, method="POST",
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.URLError, OSError, ValueError) as exc:
                if attempt >= self.retries:
                    raise RuntimeError(f"teacher request failed after "
                                       f"{self.retries + 1} attempts: {exc}") from exc
                time.sleep(2.0 * (attempt + 1))
        latency = time.perf_counter() - t0
        message = payload["choices"][0]["message"]
        content = (message.get("content") or "").strip()
        reasoning = (message.get("reasoning_content") or "").strip()
        if not reasoning:
            answer = content
        elif content:
            answer = f"{THINK_OPEN}{reasoning}{THINK_CLOSE}{content}"
        else:
            answer = f"{THINK_OPEN}{reasoning}"
        usage = payload.get("usage") or {}
        return {"answer": answer, "completion_tokens": usage.get("completion_tokens"),
                "latency_s": latency}


def read_jsonl(path: Path) -> list:
    """Rows of a JSONL file. A torn last line from a crash is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def done_ids(path: Path) -> set:
    return {r["id"] for r in read_jsonl(path) if r.get("id")}


def append_jsonl(path: Path, record: dict) -> None:
    """Append one line and flush it to the disk before returning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    newline = ""
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                newline = "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(newline + json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def generate(prompts, answers_path, teacher, limit=None, log=None, log_every=25,
             streams=1, pause_every_s=0.0, pause_s=0.0, max_kept=None,
             clock=time.monotonic, sleep=time.sleep, exclude_ids=()) -> dict:
    """Answer the prompts that are not in the answers file yet.

    With ``streams`` above 1 the prompts run in waves of that size, so that many
    teacher requests are in flight together. Each wave is written before the next
    starts, so a crash keeps every answer that arrived. A rest of ``pause_s``
    seconds follows every ``pause_every_s`` seconds of generation.

    ``max_kept`` stops the run once that many answers are kept. The check runs
    between waves, so the count can pass the target by at most ``streams - 1``.

    ``exclude_ids`` are prompt ids that are never requested. They count as skipped.

    Raises when the teacher fails, after the answers already written are on disk.
    """
    have = done_ids(answers_path) | set(exclude_ids)
    todo = [p for p in prompts if p["id"] not in have]
    skipped = len(prompts) - len(todo)
    if limit:
        todo = todo[:limit]
    streams = max(1, int(streams))
    counts = {"prompts": len(prompts), "skipped": skipped, "attempted": 0,
              "kept": 0, "dropped": 0, "completion_tokens": 0, "request_s": 0.0,
              "streams": streams, "rests": 0, "by_reason": {}, "max_kept": max_kept,
              "hit_max_kept": False}
    per_stream = [{"requests": 0, "tokens": 0, "request_s": 0.0} for _ in range(streams)]
    t0 = clock()
    rest_at = clock()
    done = logged = 0
    with ThreadPoolExecutor(max_workers=streams) as pool:
        for wave_start in range(0, len(todo), streams):
            wave = todo[wave_start:wave_start + streams]
            futures = [pool.submit(teacher.complete, p["prompt"]) for p in wave]
            results, error = [], None
            for fut in futures:
                try:
                    results.append(fut.result())
                except Exception as exc:  # re-raised after this wave is written
                    results.append(None)
                    error = error or exc
            for idx, (p, result) in enumerate(zip(wave, results)):
                if result is None:
                    continue
                answer, reason = review_answer(result["answer"])
                append_jsonl(answers_path, {
                    "id": p["id"],
                    "source": p.get("source"),
                    "prompt": p["prompt"],
                    "answer": answer,
                    "raw": result["answer"],
                    "kept": reason is None,
                    "reason": reason,
                    "completion_tokens": result.get("completion_tokens"),
                    "latency_s": round(float(result.get("latency_s") or 0.0), 3),
                    "teacher": getattr(teacher, "model", None),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                tokens = int(result.get("completion_tokens") or 0)
                latency = float(result.get("latency_s") or 0.0)
                counts["attempted"] += 1
                counts["completion_tokens"] += tokens
                counts["request_s"] += latency
                done += 1
                stream = per_stream[idx]
                stream["requests"] += 1
                stream["tokens"] += tokens
                stream["request_s"] += latency
                if reason is None:
                    counts["kept"] += 1
                else:
                    counts["dropped"] += 1
                    counts["by_reason"][reason] = counts["by_reason"].get(reason, 0) + 1
            if error is not None:
                raise error
            if pause_every_s and clock() - rest_at >= pause_every_s:
                if log:
                    log(f"rest {pause_s:.0f}s after {wave_start + len(wave)} answers")
                sleep(pause_s)
                rest_at = clock()
                counts["rests"] += 1
            stop = bool(max_kept) and counts["kept"] >= max_kept
            end = wave_start + len(wave) >= len(todo) or stop
            if log and (end or done >= logged + log_every):
                logged = done
                rate = (counts["completion_tokens"] / counts["request_s"]
                        if counts["request_s"] else 0.0)
                log(f"{done}/{len(todo)} kept {counts['kept']} dropped "
                    f"{counts['dropped']} {rate:.1f} tok/s")
            if stop:
                counts["hit_max_kept"] = True
                break
    counts["wall_s"] = round(clock() - t0, 1)
    counts["rest_s"] = round(counts["rests"] * pause_s, 1)
    counts["gen_s"] = round(counts["wall_s"] - counts["rest_s"], 1)
    counts["tokens_per_s"] = (round(counts["completion_tokens"] / counts["request_s"], 2)
                              if counts["request_s"] else None)
    counts["wall_tokens_per_s"] = (round(counts["completion_tokens"] / counts["wall_s"], 2)
                                   if counts["wall_s"] else None)
    counts["gen_tokens_per_s"] = (round(counts["completion_tokens"] / counts["gen_s"], 2)
                                  if counts["gen_s"] else None)
    counts["stream_tokens_per_s"] = [
        round(s["tokens"] / s["request_s"], 2) if s["request_s"] else None
        for s in per_stream]
    counts["stream_requests"] = [s["requests"] for s in per_stream]
    counts["answers_file"] = str(answers_path)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, default=PROMPTS)
    ap.add_argument("--answers", "--out", type=Path, default=ANSWERS)
    ap.add_argument("--exclude-answers", type=Path, action="append", default=[],
                    help="skip every prompt id in this answers file; repeatable")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0,
                    help="answer at most this many new prompts; 0 means all")
    ap.add_argument("--max-kept", type=int, default=0,
                    help="stop once this many answers are kept; 0 means no cap")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--streams", type=int, default=1,
                    help="teacher requests in flight together")
    ap.add_argument("--pause-every-min", type=float, default=0.0,
                    help="rest after this many minutes of generation; 0 disables")
    ap.add_argument("--pause-min", type=float, default=5.0, help="rest length")
    ap.add_argument("--fake", action="store_true",
                    help="use canned answers instead of the network")
    ap.add_argument("--fake-answer", action="append", default=[],
                    help="with --fake, answer with this text; repeat for more")
    args = ap.parse_args()

    prompts = read_jsonl(args.prompts)
    if not prompts:
        sys.exit(f"no prompts at {args.prompts}; run data/distill_prompts.py first")
    missing = [p for p in prompts if not p.get("id") or not p.get("prompt")]
    if missing:
        sys.exit(f"{len(missing)} prompt rows have no id or no prompt text")

    if args.fake:
        teacher = FakeTeacher(args.fake_answer or None)
        print(f"teacher: fake, {len(teacher.answers)} canned answers", flush=True)
    else:
        teacher = HttpTeacher(args.base_url, args.model, args.temperature,
                              args.max_tokens, args.timeout, args.retries)
        print(f"teacher: {args.model} at {args.base_url}/v1/chat/completions", flush=True)

    exclude = set()
    for path in args.exclude_answers:
        if not path.exists():
            sys.exit(f"--exclude-answers file not found: {path}")
        exclude |= done_ids(path)
    if args.exclude_answers:
        print(f"excluding {len(exclude)} answered ids from "
              f"{len(args.exclude_answers)} file(s)", flush=True)

    counts = generate(prompts, args.answers, teacher, args.limit or None,
                      log=lambda s: print(s, flush=True), log_every=args.log_every,
                      streams=args.streams,
                      pause_every_s=args.pause_every_min * 60,
                      pause_s=args.pause_min * 60,
                      max_kept=args.max_kept or None, exclude_ids=exclude)
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
