"""Rule tests for the phase D failure classifier, without a model or a GPU."""
import distill_failures as df


def test_cut_off_comes_first():
    assert df.classify("The sky is", stopped=False) == "cut off"
    assert df.classify("The sky is blue.", stopped=True) == "review"


def test_format_break_catches_markup():
    assert df.classify("- one\n- two", True) == "format break"
    assert df.classify("Use `x` here.", True) == "format break"
    assert df.classify("# Title", True) == "format break"
    assert df.classify("1. first", True) == "format break"


def test_repetition_catches_loops_but_not_one_sentence():
    assert df.classify("a b c d " * 3, True) == "repetition"
    sentence = "this is a long sentence that repeats itself"
    assert df.classify(sentence + ". " + sentence + ".", True) == "repetition"
    assert df.classify("A cow says moo.", True) == "review"


def test_sample_val_is_stable_and_uses_the_predicate():
    rows = [{"id": f"p{i}", "prompt": f"q{i}"} for i in range(100)]
    is_val = lambda pid: int(pid[1:]) % 5 == 0  # noqa: E731
    a = df.sample_val(rows, 10, 7, is_val)
    b = df.sample_val(rows, 10, 7, is_val)
    assert len(a) == 10
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert all(int(r["id"][1:]) % 5 == 0 for r in a)
    assert df.sample_val(rows, 1000, 7, is_val) == [r for r in rows if int(r["id"][1:]) % 5 == 0]

def test_stopped_early_reads_the_limit_not_a_stop_token():
    """chat.generate never yields a stop id, so a short reply is the only signal."""
    assert df.stopped_early([1, 2, 3], 120) is True
    assert df.stopped_early(list(range(120)), 120) is False
    assert df.stopped_early([], 120) is True

def test_reclassify_recomputes_a_stale_stopped_flag():
    """A rule fix must replay over saved replies without the model."""
    rows = [{"reply": "A cow says moo.", "new_tokens": 5, "stopped": False, "cls": "cut off"},
            {"reply": "- one\n- two", "new_tokens": 120, "stopped": True, "cls": "review"}]
    out = df.reclassify(rows, 120)
    assert out[0]["stopped"] is True and out[0]["cls"] == "review"
    assert out[1]["stopped"] is False and out[1]["cls"] == "cut off"
    assert rows[0]["cls"] == "cut off", "the input rows are not mutated"


def test_build_prompts_from_a_file_keeps_the_reference():
    explicit = [{"prompt": "What is 1 plus 1?", "kind": "math", "reference": "2."}]
    assert df.build_prompts(explicit, []) == [
        {"prompt": "What is 1 plus 1?", "source": "math", "report": False,
         "reference": "2.", "accept": []}]


def test_build_prompts_carries_the_accepted_answers():
    explicit = [{"prompt": "What color is a fire hydrant?", "kind": "color",
                 "reference": "Red.", "accept": ["yellow"]}]
    assert df.build_prompts(explicit, [])[0]["accept"] == ["yellow"]


def test_grade_rows_matches_the_key_and_keeps_hand_labels():
    rows = [
        {"prompt": "p1", "reply": "It is nine.", "reference": "9.", "accept": ["nine"]},
        {"prompt": "p2", "reply": "A yellow one.", "reference": "Red.", "accept": ["yellow"]},
        {"prompt": "p3", "reply": "The sky is green.", "reference": "Blue.", "accept": []},
        {"prompt": "p4", "reply": "I do not know.", "reference": "Paris.", "accept": []},
        {"prompt": "p5", "reply": "A new reply.", "reference": "Red.", "accept": []},
    ]
    hand = {("p3", "The sky is green."): "wrong fact",
            ("p4", "I do not know."): "off topic",
            ("p5", "An old reply."): "correct"}
    df.grade_rows(rows, hand)
    assert [r["cls_semantic"] for r in rows] == [
        "correct", "correct", "wrong fact", "off topic", "review"]


def test_hand_labels_reads_the_saved_class(tmp_path):
    path = tmp_path / "failures.jsonl"
    path.write_text('{"prompt": "p", "reply": "r", "cls_semantic": "wrong fact"}\n',
                    encoding="utf-8")
    assert df.hand_labels(path) == {("p", "r"): "wrong fact"}


def test_build_prompts_without_a_file_puts_the_report_prompts_first():
    sample = [{"prompt": "q1", "source": "dolly"}]
    prompts = df.build_prompts(None, sample)
    assert len(prompts) == len(df.REPORT_PROMPTS) + len(sample)
    assert prompts[0]["report"] is True
    assert prompts[-1] == {"prompt": "q1", "source": "dolly", "report": False}
