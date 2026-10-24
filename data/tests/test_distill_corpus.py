"""LITTLE_CORPUS paths of the chat and distill scripts.

Each script runs in its own subprocess, as it does from the command line, so the
module name ``common`` resolves the way it does in a real run.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1]
ROOT = DATA.parent

# module -> attribute -> path below the repo root, with {c} for the corpus part
EXPECTED = {
    "chat_prep": {"OUT": "data/tokens{c}/chat"},
    "distill_prompts": {"TOKENIZER_CHAT_JSON": "tokenizer{c}/tokenizer-chat.json"},
    "distill_tokens": {"OUT": "data/tokens{c}/distill",
                       "TOKENIZER_CHAT_JSON": "tokenizer{c}/tokenizer-chat.json"},
    "distill_chat_filter": {"CHAT": "data/tokens{c}/chat",
                            "OUT": "data/tokens{c}/distill/chat_keep.npy",
                            "TOKENIZER_CHAT": "tokenizer{c}/tokenizer-chat.json"},
}


def resolve(module: str, names, corpus: str, cwd: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "LITTLE_CORPUS"}
    if corpus:
        env["LITTLE_CORPUS"] = corpus
    code = (f"import json, sys; sys.path.insert(0, {str(DATA)!r}); import {module} as m; "
            f"print(json.dumps({{n: str(getattr(m, n)) for n in {list(names)!r}}}))")
    run = subprocess.run([sys.executable, "-c", code], env=env, cwd=cwd,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module", sorted(EXPECTED))
def test_wikien_paths_sit_under_the_corpus_name(module, tmp_path):
    got = resolve(module, EXPECTED[module], "wikien", tmp_path)
    for name, pattern in EXPECTED[module].items():
        assert Path(got[name]) == ROOT / pattern.format(c="/wikien"), (module, name)


@pytest.mark.parametrize("module", sorted(EXPECTED))
def test_legacy_paths_stay_when_the_variable_is_unset(module, tmp_path):
    got = resolve(module, EXPECTED[module], "", tmp_path)
    for name, pattern in EXPECTED[module].items():
        assert Path(got[name]) == ROOT / pattern.format(c=""), (module, name)


def test_chat_prep_tokenizer_follows_the_corpus(tmp_path):
    for corpus, part in (("wikien", "/wikien"), ("", "")):
        code = ("import sys; sys.path.insert(0, %r); import chat_prep; "
                "print(chat_prep.fmt.TOKENIZER_CHAT_JSON)" % str(DATA))
        env = {k: v for k, v in os.environ.items() if k != "LITTLE_CORPUS"}
        if corpus:
            env["LITTLE_CORPUS"] = corpus
        run = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path,
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        assert Path(run.stdout.strip()) == ROOT / f"tokenizer{part}/tokenizer-chat.json"
