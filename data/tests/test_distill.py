"""Phase A of the distillation pipeline: prompt filter, answer filter, resume.

The tests use a fake tokenizer and a fake teacher. No test opens a socket.
"""
import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import distill_chat_filter as chat_filter
import distill_gen as gen
import distill_prompts as prompts
import distill_tokens as tokmod
DATA = Path(__file__).resolve().parents[1]
TRAIN = DATA.parent / "train"


class WordTok:
    """One token per word, enough to exercise the length filter."""

    def encode(self, text, add_special_tokens=True):
        return SimpleNamespace(ids=list(range(len(text.split()))))


def load_chatformat():
    """Import train/chatformat.py beside a module name that pytest owns.

    chatformat does ``from common import REPO, TOKENIZER_JSON``. In a data test
    run ``common`` is data/common.py, which has no REPO. Save that module, let
    chatformat import train/common.py, then put the data module back.
    """
    if "chatformat" in sys.modules:
        return sys.modules["chatformat"]
    import importlib
    saved = sys.modules.pop("common", None)
    sys.path.insert(0, str(TRAIN))
    try:
        return importlib.import_module("chatformat")
    finally:
        if saved is not None:
            sys.modules["common"] = saved
        else:
            sys.modules.pop("common", None)
        while str(TRAIN) in sys.path:
            sys.path.remove(str(TRAIN))


@pytest.fixture(scope="module")
def fmt():
    return load_chatformat()


def test_code_requests_are_dropped():
    for text in ("Write code for a sort.", "What is a function in math?",
                 "Run this python file please.", "Write a script for me.",
                 "Give me an SQL query.", "Make a program that counts.",
                 "Print `hello`."):
        assert prompts.is_code_request(text), text
    for text in ("What color is the sky?", "How does a seed grow?",
                 "Can you decode this word?"):
        assert not prompts.is_code_request(text), text


def test_prompt_filter_drops_long_prompts_and_keeps_64_words():
    tok = WordTok()
    assert prompts.review_prompt(tok, "word " * 64) == (True, None)
    assert prompts.review_prompt(tok, "word " * 65) == (False, "long")
    assert prompts.review_prompt(tok, "") == (False, "empty")
    assert prompts.review_prompt(tok, "Write code.") == (False, "code")


def test_seed_file_holds_300_unique_prompts_that_pass_the_filters():
    seeds = prompts.load_seeds()
    assert len(seeds) == 300, len(seeds)
    assert len({s.lower() for s in seeds}) == 300
    tok = prompts.load_tokenizer()
    for text in seeds:
        assert prompts.review_prompt(tok, text) == (True, None), text
    assert max(prompts.count_tokens(tok, s) for s in seeds) <= 64


def test_prompt_id_is_a_stable_content_hash():
    text = "What color is the sky?"
    assert prompts.prompt_id(text) == prompts.prompt_id(text)
    assert len(prompts.prompt_id(text)) == 12
    assert prompts.prompt_id(text) != prompts.prompt_id("What color is the sky")


def test_build_pool_dedupes_keeps_the_seed_name_and_shuffles_stably():
    tok = WordTok()
    seeds = ["What color is the sky?", "What does a cow say?"]
    chat = [("smoltalk", f"Tell me thing {i}.") for i in range(10)]
    chat += [("smoltalk", "What color is the sky?"), ("smoltalk", "Write code."),
             ("dolly", "word " * 70)]
    records, counts = prompts.build_pool(seeds, chat, tok, seed=1)

    assert counts["seed_lines"] == 2 and counts["seed_kept"] == 2
    assert counts["chat_rows"] == 13
    assert counts["dropped_code"] == 1 and counts["dropped_long"] == 1
    assert counts["dropped_duplicate"] == 1
    assert counts["chat_kept"] == 10 and counts["kept"] == 12
    assert len({r["id"] for r in records}) == 12
    assert {r["prompt"]: r["source"] for r in records}["What color is the sky?"] == "seed"

    again, _ = prompts.build_pool(seeds, chat, tok, seed=1)
    other, _ = prompts.build_pool(seeds, chat, tok, seed=2)
    assert [r["id"] for r in records] == [r["id"] for r in again]
    assert [r["id"] for r in records] != [r["id"] for r in other]


def test_order_puts_all_seeds_first_then_questions_at_four_to_one():
    records = ([{"id": f"s{i}", "source": "seed", "prompt": f"seed {i}?"} for i in range(5)]
               + [{"id": f"q{i}", "source": "smoltalk", "prompt": f"chat {i}?"}
                  for i in range(20)]
               + [{"id": f"d{i}", "source": "smoltalk", "prompt": f"chat {i}."}
                  for i in range(20)])
    order = prompts.order_records(records, seed=1)
    assert len(order) == 45
    assert {r["id"] for r in order} == {r["id"] for r in records}
    assert [r["source"] for r in order[:5]] == ["seed"] * 5
    tail = order[5:]
    assert [prompts.is_question(r["prompt"]) for r in tail[:10]] == [True] * 4 + [False] + [True] * 4 + [False]
    assert sum(1 for r in tail if prompts.is_question(r["prompt"])) == 20
    assert order == prompts.order_records(records, seed=1)
    assert order != prompts.order_records(records, seed=2)


def test_roleplay_prompts_are_dropped():
    tok = WordTok()
    chat = [("smoltalk", "Pretend you are a pirate and tell me about ships."),
            ("smoltalk", "You are a helpful assistant who books hotels."),
            ("smoltalk", "Act as a chef and plan a dinner."),
            ("smoltalk", "What does a cow say?"),
            ("dolly", "Roleplay a job interview with me.")]
    records, counts = prompts.build_pool([], chat, tok)
    assert counts["dropped_roleplay"] == 4
    assert [r["prompt"] for r in records] == ["What does a cow say?"]


def test_chat_prompts_over_32_tokens_drop_but_seeds_keep_64():
    tok = WordTok()
    seeds = ["word " * 40]
    chat = [("smoltalk", "word " * 32), ("smoltalk", "word " * 33)]
    records, counts = prompts.build_pool(seeds, chat, tok)
    assert counts["seed_kept"] == 1, "a 40-token seed stays, its limit is 64"
    assert counts["dropped_long"] == 1, "a 33-token chat prompt goes"
    assert sum(1 for r in records if r["source"] == "smoltalk") == 1


def test_answer_filter_reports_the_first_reason_that_applies():
    cases = {
        "": "empty",
        "A cow says moo.": None,
        "word " * 81: "long",
        "Use `x`.": "backtick",
        "Title #1": "hash",
        "- one\n- two": "list",
        "1. first": "list",
        "See http://example.com": "url",
        "I can't answer that.": "refusal",
        "I can\u2019t answer that.": "refusal",
        "I cannot help with that.": "refusal",
        "As an AI, I do not know.": "refusal",
        "\u3053\u308c\u306f\u65e5\u672c\u8a9e\u3067\u3059\u3002": "non_ascii",
        "A zebra has stripes. Oniichan might like them!": "persona",
        "I hope you have a good day, Onii-chan!": "persona",
        "Hello oni-chan, let us count.": "persona",
    }
    for text, want in cases.items():
        assert gen.filter_answer(text) == want, text


def test_persona_filter_does_not_touch_other_words():
    assert gen.filter_answer("The onion is a vegetable.") is None
    assert gen.filter_answer("A chan is not a word here.") is None
    assert gen.filter_answer("Onibaba is a story about an ogre.") is None


def test_answer_filter_boundaries():
    assert gen.filter_answer(" ".join(["word"] * 80)) is None
    assert gen.filter_answer(" ".join(["word"] * 81)) == "long"
    assert gen.filter_answer("a" * 18 + "\u00e9\u00e9") is None
    assert gen.filter_answer("a" * 17 + "\u00e9\u00e9") == "non_ascii"


def test_generate_writes_one_line_per_answer_and_skips_finished_ids(tmp_path):
    rows = [{"id": f"p{i}", "source": "seed", "prompt": f"question {i}"} for i in range(4)]
    answers = tmp_path / "answers.jsonl"
    teacher = gen.FakeTeacher(["A cow says moo."])

    first = gen.generate(rows, answers, teacher)
    assert first["attempted"] == 4 and first["kept"] == 4 and first["skipped"] == 0
    lines = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    assert {r["id"] for r in lines} == {r["id"] for r in rows}
    assert all(r["kept"] is True and r["reason"] is None for r in lines)
    assert all("latency_s" in r and "completion_tokens" in r for r in lines)

    second = gen.generate(rows, answers, teacher)
    assert second["attempted"] == 0 and second["skipped"] == 4
    assert len(answers.read_text(encoding="utf-8").splitlines()) == 4


def test_exclude_answers_skips_answered_ids(tmp_path):
    """Ids in an excluded answers file are never sent, kept or dropped."""
    rows = [{"id": f"p{i}", "source": "seed", "prompt": f"question {i}"} for i in range(6)]
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join(json.dumps({"id": i, "kept": k}) for i, k in
                             (("p0", True), ("p2", False), ("p4", True))) + "\n",
                   encoding="utf-8")

    class Spy(gen.FakeTeacher):
        sent = []

        def complete(self, prompt):
            self.sent.append(prompt)
            return super().complete(prompt)

    counts = gen.generate(rows, tmp_path / "new.jsonl", Spy(["A cow says moo."]),
                          exclude_ids=gen.done_ids(old))
    assert sorted(Spy.sent) == ["question 1", "question 3", "question 5"]
    assert counts["skipped"] == 3 and counts["attempted"] == 3

    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"id": "p5"}) + "\n", encoding="utf-8")
    out = tmp_path / "cli.jsonl"
    cmd = [sys.executable, str(DATA / "distill_gen.py"), "--fake", "--prompts", str(prompts_file),
           "--answers", str(out), "--exclude-answers", str(old), "--exclude-answers", str(other)]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DATA.parent))
    assert run.returncode == 0, run.stdout + run.stderr
    ids = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()}
    assert ids == {"p1", "p3"}
    missing = subprocess.run(cmd[:-1] + [str(tmp_path / "nope.jsonl")], capture_output=True,
                             text=True, cwd=str(DATA.parent))
    assert missing.returncode != 0 and "not found" in missing.stdout + missing.stderr


def test_generate_keeps_finished_answers_when_the_teacher_crashes(tmp_path):
    rows = [{"id": f"p{i}", "source": "seed", "prompt": f"question {i}"} for i in range(5)]
    answers = tmp_path / "answers.jsonl"

    with pytest.raises(RuntimeError):
        gen.generate(rows, answers, gen.FakeTeacher(fail_at=3))
    assert len(answers.read_text(encoding="utf-8").splitlines()) == 2
    assert gen.done_ids(answers) == {"p0", "p1"}

    counts = gen.generate(rows, answers, gen.FakeTeacher(["Two plus two is four."]))
    assert counts["skipped"] == 2 and counts["attempted"] == 3
    assert len(answers.read_text(encoding="utf-8").splitlines()) == 5
    assert gen.done_ids(answers) == {r["id"] for r in rows}


def test_generate_records_a_rejected_answer_with_its_reason(tmp_path):
    rows = [{"id": "p0", "prompt": "q"}, {"id": "p1", "prompt": "q2"}]
    answers = tmp_path / "answers.jsonl"
    teacher = gen.FakeTeacher(["Write this:\n- one\n- two", "A cow says moo."])
    counts = gen.generate(rows, answers, teacher)
    assert counts["kept"] == 1 and counts["dropped"] == 1
    assert counts["by_reason"] == {"list": 1}
    records = gen.read_jsonl(answers)
    assert records[0]["kept"] is False and records[0]["reason"] == "list"
    assert records[1]["kept"] is True


def test_a_torn_last_line_does_not_eat_the_next_answer(tmp_path):
    answers = tmp_path / "answers.jsonl"
    answers.write_text('{"id": "torn", "answer": "half', encoding="utf-8")
    gen.generate([{"id": "p0", "prompt": "hi"}], answers, gen.FakeTeacher())
    assert [r["id"] for r in gen.read_jsonl(answers)] == ["p0"]


def test_streams_send_four_requests_at_once(tmp_path):
    """Four streams must be in flight together, not one after another."""
    barrier = threading.Barrier(4, timeout=5)

    class BarrierTeacher:
        model = "barrier"

        def complete(self, prompt):
            barrier.wait()
            return {"answer": "A cow says moo.", "completion_tokens": 5,
                    "latency_s": 0.1}

    rows = [{"id": f"p{i}", "prompt": f"q{i}"} for i in range(8)]
    counts = gen.generate(rows, tmp_path / "a.jsonl", BarrierTeacher(), streams=4)
    assert counts["attempted"] == 8
    assert counts["stream_requests"] == [2, 2, 2, 2]
    assert len({r["id"] for r in gen.read_jsonl(tmp_path / "a.jsonl")}) == 8


def test_streams_keep_written_answers_after_a_crash(tmp_path):
    rows = [{"id": f"p{i}", "prompt": f"q{i}"} for i in range(10)]
    answers = tmp_path / "a.jsonl"
    with pytest.raises(RuntimeError):
        gen.generate(rows, answers, gen.FakeTeacher(fail_at=7), streams=4)
    have = gen.done_ids(answers)
    assert 0 < len(have) < 10
    counts = gen.generate(rows, answers, gen.FakeTeacher(["A cow says moo."]), streams=4)
    assert gen.done_ids(answers) == {r["id"] for r in rows}
    assert counts["skipped"] == len(have)
    assert counts["attempted"] == 10 - len(have)


def test_max_kept_stops_the_run_after_the_wave_that_reaches_it(tmp_path):
    """The kept target stops the loop; the last wave can pass it by streams - 1."""
    rows = [{"id": f"p{i}", "prompt": f"q{i}"} for i in range(40)]
    counts = gen.generate(rows, tmp_path / "a.jsonl", gen.FakeTeacher(),
                          streams=4, max_kept=10)
    assert counts["hit_max_kept"] is True
    assert 10 <= counts["kept"] <= 13
    assert counts["attempted"] == counts["kept"]
    assert counts["max_kept"] == 10
    assert len(gen.read_jsonl(tmp_path / "a.jsonl")) == counts["kept"]


def test_max_kept_zero_answers_every_prompt(tmp_path):
    rows = [{"id": f"p{i}", "prompt": f"q{i}"} for i in range(6)]
    counts = gen.generate(rows, tmp_path / "a.jsonl", gen.FakeTeacher(), streams=2)
    assert counts["attempted"] == 6 and counts["hit_max_kept"] is False


def test_rest_follows_the_scheduled_generation_time(tmp_path):
    now, slept = [0.0], []

    class ClockTeacher:
        model = "clock"

        def complete(self, prompt):
            now[0] += 60.0
            return {"answer": "A cow says moo.", "completion_tokens": 5,
                    "latency_s": 60.0}

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    rows = [{"id": f"p{i}", "prompt": f"q{i}"} for i in range(8)]
    counts = gen.generate(rows, tmp_path / "a.jsonl", ClockTeacher(), streams=2,
                          pause_every_s=150, pause_s=30,
                          clock=lambda: now[0], sleep=sleep)
    assert counts["attempted"] == 8
    assert counts["rests"] == 2 and slept == [30, 30]
    assert counts["rest_s"] == 60 and counts["gen_s"] == 480


def test_kept_pairs_uses_only_kept_answers_in_pool_order():
    rows = [{"id": "a", "prompt": "A?"}, {"id": "b", "prompt": "B?"},
            {"id": "c", "prompt": "C?"}]
    answers = [{"id": "c", "kept": True, "answer": "c answer"},
               {"id": "a", "kept": False, "reason": "long", "answer": "x"},
               {"id": "b", "kept": True, "answer": "b answer"}]
    pairs, clean = tokmod.kept_pairs(rows, answers)
    assert [p["id"] for p in pairs] == ["b", "c"]
    assert clean == {"stripped_web_claim": 0, "dropped_web_claim": 0}
    assert tokmod.reject_counts(answers) == {"long": 1}


def test_val_split_is_a_stable_two_percent():
    assert tokmod.val_fraction("distill") == pytest.approx(0.5616418965887171)
    ids = [f"prompt-{i}" for i in range(4000)]
    val = {i for i in ids if tokmod.is_val(i)}
    train = {i for i in ids if not tokmod.is_val(i)}
    assert 0.012 < len(val) / len(ids) < 0.028
    assert not (val & train)
    assert len(val) + len(train) == len(ids)


def test_token_rows_match_the_chat_template(tmp_path, fmt):
    tok = prompts.load_tokenizer()
    pair = {"id": "one", "source": "seed", "prompt": "What is 2 plus 2?",
            "answer": "It is four."}
    counts = tokmod.write_split([pair], fmt, tok, tmp_path / "ids.bin",
                                tmp_path / "mask.bin")
    assert counts["rows"] == 1 and counts["too_long"] == 0
    ids = np.frombuffer((tmp_path / "ids.bin").read_bytes(), dtype="<u2")
    mask = np.frombuffer((tmp_path / "mask.bin").read_bytes(), dtype="u1")
    assert ids.shape == (512,) and mask.shape == (512,)

    want_ids, want_mask = fmt.example(tok, pair["prompt"], pair["answer"])
    assert ids[:len(want_ids)].tolist() == want_ids
    assert mask[:len(want_ids)].tolist() == want_mask
    assert ids[-1] == fmt.PAD_ID and mask[-1] == 0
    reply_tokens = len(tok.encode(pair["answer"], add_special_tokens=False).ids)
    assert int(mask.sum()) == reply_tokens + 1, "the reply and its <|end|> are targets"
    assert counts["assistant_tokens"] == reply_tokens + 1


def test_token_rows_are_dropped_not_truncated(tmp_path, fmt):
    tok = prompts.load_tokenizer()
    pair = {"id": "long", "prompt": "word " * 40, "answer": "ok " * 400}
    counts = tokmod.write_split([pair], fmt, tok, tmp_path / "ids.bin",
                                tmp_path / "mask.bin")
    assert counts == {"rows": 0, "template_tokens": 0, "assistant_tokens": 0,
                      "too_long": 1}
    assert (tmp_path / "ids.bin").read_bytes() == b""


def test_cli_fake_run_writes_answers_without_network(tmp_path):
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text("\n".join(
        json.dumps({"id": f"p{i}", "source": "seed", "prompt": f"question {i}"})
        for i in range(4)) + "\n", encoding="utf-8")
    answers_file = tmp_path / "answers.jsonl"
    cmd = [sys.executable, str(DATA / "distill_gen.py"), "--fake",
           "--prompts", str(prompts_file), "--answers", str(answers_file),
           "--limit", "3", "--log-every", "2"]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DATA.parent))
    assert run.returncode == 0, run.stdout + run.stderr
    assert len(answers_file.read_text(encoding="utf-8").splitlines()) == 3
    assert '"attempted": 3' in run.stdout

def test_chat_filter_drops_rows_that_ask_for_code(fmt):
    """The DISTILL chat slice keeps the no-code rows and drops the rest."""
    tok = prompts.load_tokenizer()
    rows = [("Write a Python function that adds two numbers.", "def add(a, b): return a + b"),
            ("What color is the sky?", "The sky is blue."),
            ("Use `print` inside a loop.", "print(1)"),
            ("Where do penguins live?", "In cold places near the sea.")]
    ids, mask = [], []
    for user, answer in rows:
        i, m = fmt.pad(*fmt.conversation(tok, [(user, answer)]), 512)
        ids.append(i)
        mask.append(m)
    ids = np.array(ids, dtype=np.uint16).reshape(-1, 512)
    mask = np.array(mask, dtype=np.uint8).reshape(-1, 512)
    kept, dropped, scanned = chat_filter.keep_rows(tok, ids, mask)
    assert scanned == 4 and dropped == 2 and kept == [1, 3]
    assert chat_filter.first_supervised(mask[0]) > 0
    assert "sky" in chat_filter.prompt_of(tok, ids[1], mask[1]).lower()

def test_source_spans_follows_the_order_and_the_kept_counts():
    meta = {"datasets": ["smoltalk", "everyday", "no_robots", "dolly"],
            "train_counts": {"smoltalk": {"kept": 5}, "everyday": {"kept": 0},
                             "no_robots": {"kept": 2}, "dolly": {"kept": 3}}}
    assert chat_filter.source_spans(meta) == {"smoltalk": (0, 5), "everyday": (5, 5),
                                              "no_robots": (5, 7), "dolly": (7, 10)}


def test_keep_rows_excluding_drops_a_span_before_the_code_test(fmt):
    """A dropped source is counted once, so the code count stays comparable."""
    tok = prompts.load_tokenizer()
    rows = [("What color is the sky?", "The sky is blue."),
            ("Write a Python function that adds two numbers.", "def add(a, b): return a + b"),
            ("Where do penguins live?", "In cold places near the sea.")]
    ids, mask = [], []
    for user, answer in rows:
        i, m = fmt.pad(*fmt.conversation(tok, [(user, answer)]), 512)
        ids.append(i)
        mask.append(m)
    ids = np.array(ids, dtype=np.uint16).reshape(-1, 512)
    mask = np.array(mask, dtype=np.uint8).reshape(-1, 512)
    kept, dropped, skipped, scanned = chat_filter.keep_rows_excluding(
        tok, ids, mask, skip=[(0, 2)])
    assert (scanned, skipped, dropped, kept) == (3, 2, 0, [2])


def test_strip_web_claim_keeps_the_answer_and_drops_the_promise():
    text, changed, dropped = gen.strip_web_claim(
        "I will look up the answer for you. The dual of an icosahedron is a dodecahedron.")
    assert changed and not dropped
    assert text == "The dual of an icosahedron is a dodecahedron."

    text, changed, dropped = gen.strip_web_claim(
        "I will search for information about antibiotics to answer you.")
    assert changed and dropped and text == ""

    text, changed, dropped = gen.strip_web_claim("A cow says moo.")
    assert text == "A cow says moo." and not changed and not dropped

    text, changed, dropped = gen.strip_web_claim(
        "Water boils at 100 degrees. I will look it up later.")
    assert changed and dropped and text == "Water boils at 100 degrees."  # 5 words < 6

    text, changed, dropped = gen.strip_web_claim(
        "Water boils at 100 degrees. Air is mostly nitrogen. I will look it up later.")
    assert changed and text == "Water boils at 100 degrees. Air is mostly nitrogen."


def test_kept_pairs_cleans_a_web_claim_and_counts_it():
    prompts = [{"id": "a", "prompt": "What is e?"}, {"id": "b", "prompt": "Hi?"}]
    answers = [
        {"id": "a", "kept": True, "answer": "Let me check online. The number e is about 2.718 and it is used for growth."},
        {"id": "b", "kept": True, "answer": "I will search the web for that."},
    ]
    pairs, clean = tokmod.kept_pairs(prompts, answers)
    assert [p["id"] for p in pairs] == ["a"]
    assert pairs[0]["answer"] == "The number e is about 2.718 and it is used for growth."
    assert clean == {"stripped_web_claim": 1, "dropped_web_claim": 1}

def test_persona_rule_drops_momo_imouto_and_oniichan():
    assert gen.filter_answer("Momo says hello.") == "persona"
    assert gen.filter_answer("I am your imouto.") == "persona"
    assert gen.filter_answer("My persona is kind.") == "persona"
    assert gen.filter_answer("Good night, Onii-chan.") == "persona"
    assert gen.filter_answer("A cow says moo.") is None


def test_kaomoji_rule_drops_tildes_faces_and_symbols():
    assert gen.filter_answer("Have fun ~") == "kaomoji"
    assert gen.filter_answer("Hello (^_^)") == "kaomoji"
    assert gen.filter_answer("A star is bright.") is None
    assert gen.filter_answer("Water boils at (100) degrees.") is None

def test_launch_rewrite_drops_persona_flags_and_sets_the_port():
    import distill_momo_launch as launch
    args = ["/opt/momo/llama-server", "--model", "m.gguf", "--port", "8091",
            "-np", "1", "--jinja", "--chat-template-kwargs", '{"enable_thinking":true}',
            "--chat-template-file", "/opt/momo/templates/chat-momo.jinja", "-ngl", "99"]
    out = launch.rewrite(args, 8093, 4)
    assert "--chat-template-file" not in out and "--chat-template-kwargs" not in out
    assert "chat-momo.jinja" not in out
    assert out[out.index("--port") + 1] == "8093"
    assert out[out.index("-np") + 1] == "4"
    assert "/opt/momo/llama-server" in out and "-ngl" in out


def test_launch_show_command_reads_the_script_in_the_given_directory(tmp_path):
    import distill_momo_launch as launch
    (tmp_path / "start-momo.sh").write_text(
        "echo /opt/momo/llama-server --model /opt/momo/m.gguf --port 8091\n")
    got = launch.show_command(tmp_path)
    assert got == ["/opt/momo/llama-server", "--model", "/opt/momo/m.gguf", "--port", "8091"]


def test_launch_passes_the_backend_to_the_script(tmp_path):
    import distill_momo_launch as launch
    (tmp_path / "start-momo.sh").write_text('echo /opt/momo/llama-server "$@"\n')
    assert launch.show_command(tmp_path, "cpu")[-2:] == ["--backend", "cpu"]
    assert "--backend" not in launch.show_command(tmp_path)


def test_launch_requires_a_momo_directory(monkeypatch):
    monkeypatch.delenv("MOMO_DIR", raising=False)
    r = subprocess.run([sys.executable, str(DATA / "distill_momo_launch.py"), "--dry-run"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "--momo-dir" in r.stderr


R1_REPLY = ("<think>\nThe user asks about the sky. Light scatters in air.\n</think>\n\n"
            "The sky looks blue because air scatters blue light.")


def test_strip_think_removes_one_leading_block_and_keeps_the_answer():
    assert gen.strip_think(R1_REPLY) == (
        "The sky looks blue because air scatters blue light.", True)
    assert gen.strip_think("  \n<think>a</think>Four.") == ("Four.", True)
    assert gen.strip_think("<think></think>Four.") == ("Four.", True)


def test_strip_think_keeps_text_without_a_block():
    assert gen.strip_think("A cow says moo.") == ("A cow says moo.", True)
    assert gen.strip_think("   A cow says moo.") == ("A cow says moo.", True)
    assert gen.strip_think("") == ("", True)
    assert gen.strip_think("Say <think> to start.") == ("Say <think> to start.", True)


def test_strip_think_reports_a_block_that_never_closes():
    assert gen.strip_think("<think>\nI wonder about the sky and") == ("", False)
    assert gen.strip_think("  <think>") == ("", False)


def test_strip_think_removes_only_the_first_block():
    text = "<think>a</think>Four.<think>b</think>"
    assert gen.strip_think(text) == ("Four.<think>b</think>", True)
    assert gen.filter_answer(text) == "think"


def test_unclosed_think_block_is_rejected_with_reason_think():
    assert gen.filter_answer("<think>\nI wonder about the sky and") == "think"
    assert gen.filter_answer("A cow says moo.</think>") == "think"
    assert gen.filter_answer(R1_REPLY) is None
    assert gen.filter_answer("<think>a</think>") == "empty"
    assert gen.review_answer("<think>still thinking") == ("", "think")


def test_generate_strips_think_and_keeps_the_raw_reply(tmp_path):
    rows = [{"id": "p0", "source": "seed", "prompt": "What color is the sky?"}]
    answers = tmp_path / "answers.jsonl"
    counts = gen.generate(rows, answers, gen.FakeTeacher([R1_REPLY]))
    assert counts["kept"] == 1 and counts["dropped"] == 0
    row = gen.read_jsonl(answers)[0]
    assert row["kept"] is True and row["reason"] is None
    assert "<think>" not in row["answer"] and "</think>" not in row["answer"]
    assert row["answer"] == "The sky looks blue because air scatters blue light."
    assert row["raw"] == R1_REPLY


def test_generate_rejects_an_unclosed_think_reply_with_reason_think(tmp_path):
    rows = [{"id": "p0", "prompt": "q"}, {"id": "p1", "prompt": "q2"}]
    answers = tmp_path / "answers.jsonl"
    cut = "<think>\nLet me think about this for a long time and"
    counts = gen.generate(rows, answers, gen.FakeTeacher([cut, R1_REPLY]))
    assert counts["kept"] == 1 and counts["by_reason"] == {"think": 1}
    first, second = gen.read_jsonl(answers)
    assert first["kept"] is False and first["reason"] == "think"
    assert first["answer"] == "" and first["raw"] == cut
    assert second["kept"] is True


def test_kept_r1_answer_reaches_the_token_rows_without_think_text():
    rows = [{"id": "p0", "prompt": "What color is the sky?"}]
    answer, reason = gen.review_answer(R1_REPLY)
    answers = [{"id": "p0", "kept": reason is None, "answer": answer, "raw": R1_REPLY}]
    pairs, _ = tokmod.kept_pairs(rows, answers)
    assert [p["answer"] for p in pairs] == [answer]
    assert "think" not in pairs[0]["answer"]


def test_cli_fake_answer_with_an_r1_reply_writes_a_kept_row(tmp_path):
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        json.dumps({"id": "p0", "source": "seed", "prompt": "question"}) + "\n",
        encoding="utf-8")
    answers_file = tmp_path / "answers.jsonl"
    cmd = [sys.executable, str(DATA / "distill_gen.py"), "--fake",
           "--fake-answer", R1_REPLY, "--prompts", str(prompts_file),
           "--out", str(answers_file)]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DATA.parent))
    assert run.returncode == 0, run.stdout + run.stderr
    row = gen.read_jsonl(answers_file)[0]
    assert row["kept"] is True and "<think>" not in row["answer"]
    assert row["raw"] == R1_REPLY


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_complete(monkeypatch, message):
    payload = {"choices": [{"message": message}], "usage": {"completion_tokens": 7}}
    monkeypatch.setattr(
        gen.urllib.request, "urlopen",
        lambda req, timeout=None: FakeResponse(json.dumps(payload).encode("utf-8")))
    return gen.HttpTeacher(retries=0).complete("What color is the sky?")["answer"]


def test_http_teacher_keeps_think_text_that_stays_in_content(monkeypatch):
    assert http_complete(monkeypatch, {"content": R1_REPLY}) == R1_REPLY


def test_http_teacher_joins_reasoning_content_and_content(monkeypatch):
    raw = http_complete(monkeypatch, {"reasoning_content": "\nLight scatters.\n",
                                      "content": "\n\nBlue light scatters."})
    assert raw == "<think>Light scatters.</think>Blue light scatters."
    assert gen.review_answer(raw) == ("Blue light scatters.", None)


def test_http_teacher_leaves_the_block_open_when_content_is_empty(monkeypatch):
    raw = http_complete(monkeypatch, {"reasoning_content": "Light scat", "content": ""})
    assert raw == "<think>Light scat"
    assert gen.review_answer(raw) == ("", "think")
