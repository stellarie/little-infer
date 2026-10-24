"""Chat template and prompt truncation for the chat runs.

The chat runs use three tokens appended after the base vocabulary:
8192 ``<|user|>``, 8193 ``<|assistant|>``, 8194 ``<|end|>``. Ids 8195 to 8199 are
unused and their logits are masked. One turn renders as

    <|user|>{text}<|end|><|assistant|>{text}<|end|>

with no system turn. This module does not import torch, so the data preparation
script can use it from the data environment.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import REPO, TOKENIZER_JSON  # noqa: E402

USER_ID, ASSISTANT_ID, END_ID = 8192, 8193, 8194
CHAT_VOCAB = 8200
MASKED_FROM = 8195
PAD_ID, EOS_ID = 2, 1
CHAT_SPECIALS = ["<|user|>", "<|assistant|>", "<|end|>"]
TOKENIZER_CHAT_JSON = REPO / "tokenizer" / "tokenizer-chat.json"


def load_tokenizer(chat: bool = True):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOKENIZER_CHAT_JSON if chat else TOKENIZER_JSON))


def encode(tok, text: str) -> list:
    return tok.encode(text, add_special_tokens=False).ids


def decode(tok, ids) -> str:
    return tok.decode(list(ids), skip_special_tokens=False)


def message_text(m: dict) -> str:
    """The text of one message. Content is a string or a list of parts."""
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") for p in c
                     if isinstance(p, dict) and p.get("type") == "text")
    return (c or "").strip()


def chat_turns(messages) -> list:
    """Pair each user message with the assistant message that follows it.

    System and tool rows are dropped. A user row with no assistant row after it
    becomes a turn with ``None``; those turns render as a prompt ending with the
    assistant opener.
    """
    turns, pending = [], None
    for m in messages:
        role = m.get("role")
        if role == "user":
            if pending is not None:
                turns.append((pending, None))
            pending = message_text(m)
        elif role == "assistant" and pending is not None:
            turns.append((pending, message_text(m)))
            pending = None
    if pending is not None:
        turns.append((pending, None))
    return turns


def render_turn(tok, user: str, assistant=None) -> list:
    """Ids of one turn. A turn without a reply ends at the assistant opener."""
    ids = [USER_ID, *encode(tok, user), END_ID]
    if assistant is None:
        return ids + [ASSISTANT_ID]
    return ids + [ASSISTANT_ID, *encode(tok, assistant), END_ID]


def render(tok, turns) -> list:
    """Ids of a whole conversation. Only the last turn may lack a reply."""
    body = [t for t in turns[:-1] if t[1] is not None]
    ids = []
    for user, assistant in [*body, turns[-1]]:
        ids += render_turn(tok, user, assistant)
    return ids


def chat_prompt(tok, messages) -> list:
    """Prompt ids for generation. The last message should be a user message."""
    turns = chat_turns(messages)
    return render(tok, turns) if turns else []


def truncate_prompt(tok, messages, budget: int) -> list:
    """Prompt ids that fit in ``budget`` tokens.

    Whole old turns are dropped first and the last user turn is kept. When that
    turn alone does not fit, the user text keeps its tail, because a request
    usually ends with the question being asked.
    """
    turns = chat_turns(messages)
    if not turns or budget < 1:
        return []
    while len(turns) > 1 and len(render(tok, turns)) > budget:
        turns.pop(0)
    ids = render(tok, turns)
    if len(ids) <= budget:
        return ids
    room = max(1, budget - 3)
    tail = encode(tok, turns[-1][0])[-room:]
    while len(tail) > 1 and decode(tok, tail).startswith("\ufffd"):
        tail = tail[1:]
    return [USER_ID, *tail, END_ID, ASSISTANT_ID]


def conversation(tok, turns):
    """Ids and loss mask of a whole conversation.

    The mask covers every assistant text and its ``<|end|>``. User tokens and
    the ``<|assistant|>`` openers are context, so they carry mask 0.
    """
    ids, mask = [], []
    for user, assistant in turns:
        u, a = encode(tok, user), encode(tok, assistant)
        ids += [USER_ID, *u, END_ID, ASSISTANT_ID, *a, END_ID]
        mask += [0] * (len(u) + 3) + [1] * (len(a) + 1)
    return ids, mask


def example(tok, user: str, assistant: str):
    """Ids and loss mask of one turn pair."""
    return conversation(tok, [(user, assistant)])


def fit_turns(tok, turns, budget: int):
    """The longest run of whole turn pairs that fits in ``budget`` tokens.

    Returns the kept turns and how many pairs they hold. A pair costs its user
    tokens, its reply tokens, and four template tokens, so no prefix is
    re-encoded here.
    """
    kept, total = [], 0
    for user, assistant in turns:
        if assistant is None:
            continue
        cost = len(encode(tok, user)) + len(encode(tok, assistant)) + 4
        if total + cost > budget:
            break
        kept.append((user, assistant))
        total += cost
    return kept, len(kept)


def pad(ids, mask, ctx: int):
    """Pad one example to ``ctx`` tokens with mask 0, so padding is never a target."""
    if len(ids) > ctx:
        raise ValueError(f"{len(ids)} tokens do not fit in ctx {ctx}")
    n = ctx - len(ids)
    return [*ids, *([PAD_ID] * n)], [*mask, *([0] * n)]
