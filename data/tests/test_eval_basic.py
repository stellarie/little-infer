"""Tests for the corrected basic eval set and the accepted-answer matcher."""
import json
from pathlib import Path

import eval_basic as eb
import eval_basic_fix as fix

HERE = Path(__file__).resolve().parents[1]
SET = HERE / "eval_basic.jsonl"
V0 = HERE / "eval_basic_v0.jsonl"


def rows(path=SET):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def test_set_passes_its_own_rules():
    found = rows()
    assert fix.check_rows(found) == []
    assert fix.named_checks(found) == []


def test_every_row_carries_accept_and_a_reference():
    for row in rows():
        assert set(row) == {"id", "kind", "prompt", "reference", "accept"}
        assert isinstance(row["accept"], list)
        assert row["reference"].strip()
        assert row["kind"] in fix.KINDS


def test_the_named_rows_are_fixed():
    by_id = {row["id"]: row for row in rows()}
    assert {"red", "yellow"} <= set(by_id["basic-010"]["accept"])
    assert {"eggs", "chicken meat"} <= set(by_id["basic-138"]["accept"])
    assert len(by_id["basic-112"]["accept"]) >= 4
    assert len(by_id["basic-130"]["accept"]) >= 4
    assert "red" not in by_id["basic-019"]["prompt"].lower()
    assert by_id["basic-062"]["kind"] == "general"
    assert by_id["basic-167"]["kind"] == "geography"


def test_sweep_leaks_are_gone():
    by_id = {row["id"]: row for row in rows()}
    assert "black" not in by_id["basic-005"]["prompt"].lower()
    assert "orange" not in by_id["basic-150"]["prompt"].lower()
    assert "hail" not in by_id["basic-083"]["prompt"].lower()


def test_only_the_listed_prompts_changed():
    old = {row["id"]: row for row in rows(V0)}
    new = {row["id"]: row for row in rows()}
    changed = sorted(row_id for row_id in new if new[row_id]["prompt"] != old[row_id]["prompt"])
    assert changed == sorted(fix.PROMPT_FIX)


def test_only_the_listed_kinds_changed():
    old = {row["id"]: row for row in rows(V0)}
    new = {row["id"]: row for row in rows()}
    changed = sorted(row_id for row_id in new if new[row_id]["kind"] != old[row_id]["kind"])
    assert changed == sorted(fix.KIND_FIX)


def test_the_leak_detector_flags_the_old_rows():
    assert fix.leaks("What color is a ripe red pepper?", "Red.", [])
    assert fix.leaks("What color is a ripe blackberry?", "Black.", [])
    assert fix.leaks("What color is a goldfish?", "Orange.", ["gold"]) == ["gold"]


def test_matcher_accepts_alternatives_and_numbers():
    assert eb.matches("It is green.", "Green.", [])
    assert eb.matches("The answer is nine.", "9.", ["nine"])
    assert eb.matches("They need sun, water and air.", "Sunlight, water, and air.",
                      ["sun water air"])
    assert eb.matches("A yellow one.", "Red.", ["yellow"])


def test_matcher_rejects_negation_and_silence():
    assert not eb.matches("It is not red.", "Red.", [])
    assert not eb.matches("I do not know.", "Paris.", [])
    assert not eb.matches("", "Green.", [])


def test_number_words():
    assert eb.num_words(9) == "nine"
    assert eb.num_words(32) == "thirty-two"
    assert eb.num_words(366) == "three hundred sixty-six"
    assert eb.num_words(1000) == "one thousand"
    assert eb.num_words(2024) == "two thousand twenty-four"
    assert eb.num_words(1_000_000) == "1000000"
