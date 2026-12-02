"""Match a reply against a reference answer and its accepted alternatives.

The basic eval set grades with this rule: a reply is correct when it states the
reference or any accepted alternative, as a whole phrase of content words.

    matches("It is green.", "Green.", []) -> True
    matches("It is nine.", "9.", ["nine"]) -> True
    matches("It is not red.", "Red.", []) -> False
"""
import re

STOPWORDS = {"a", "an", "the", "and", "or", "to", "of", "in", "on", "at", "for",
             "with", "your", "my", "it", "is", "are", "was", "be", "that", "this",
             "they", "them", "such", "as", "its", "you", "i", "do", "does"}

NEGATIONS = {"not", "no", "never", "n't"}

ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty",
        7: "seventy", 8: "eighty", 9: "ninety"}


def num_words(n: int) -> str:
    """Spell an integer the way a child would say it."""
    if n < 0:
        return str(n)
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return TENS[tens] + ("-" + ONES[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return ONES[hundreds] + " hundred" + (" " + num_words(rest) if rest else "")
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        return num_words(thousands) + " thousand" + (" " + num_words(rest) if rest else "")
    return str(n)


def norm_tokens(text: str) -> list:
    """Lowercase content words: no punctuation, no articles, no filler."""
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9']+", " ", text)
    return [t for t in text.split() if t not in STOPWORDS]


def answer_forms(reference: str, accept) -> list:
    """Every spelling of the correct answer: alternatives, numbers, dialects."""
    raw = [reference] + list(accept or [])
    out = []
    for item in raw:
        for part in re.split(r"\s+or\s+", item):
            part = part.strip().rstrip(".")
            if not part:
                continue
            out.append(part)
            if part.isdigit():
                out.append(num_words(int(part)))
    seen, unique = set(), []
    for item in out:
        key = " ".join(norm_tokens(item))
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _phrase_in(tokens: list, phrase: list) -> bool:
    n = len(phrase)
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] != phrase:
            continue
        if i and tokens[i - 1] in NEGATIONS:
            continue
        if i and tokens[i - 1].endswith("n't"):
            continue
        return True
    return False


def matches(reply: str, reference: str, accept=None) -> bool:
    """True when the reply states the reference or an accepted alternative."""
    tokens = norm_tokens(reply)
    if not tokens:
        return False
    for form in answer_forms(reference, accept):
        phrase = norm_tokens(form)
        if phrase and _phrase_in(tokens, phrase):
            return True
    return False


def score(reply: str, reference: str, accept=None) -> str:
    """``correct`` or ``review``; a human decides wrong fact against off topic."""
    return "correct" if matches(reply, reference, accept) else "review"
