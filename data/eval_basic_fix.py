"""Build the corrected basic eval set from the pre-fix snapshot.

Fixes, from the "Eval set fixes" Thread entry:

    accept        every row carries the alternatives a grader must accept
    region        answers that differ by country, or by the local word for a thing
    leak          a prompt that contains its own answer
    open          a question with many true answers and only one reference
    kind          a label that does not name the subject of the question

Run from the data project:

    uv run --project data python data/eval_basic_fix.py
    uv run --project data python data/eval_basic_fix.py --check
"""
import argparse
import json
import re
import sys
from pathlib import Path

from eval_basic import answer_forms, norm_tokens, num_words

HERE = Path(__file__).resolve().parent
V0 = HERE / "eval_basic_v0.jsonl"
OUT = HERE / "eval_basic.jsonl"

KINDS = {"color", "animal", "math", "time", "weather", "body", "manners",
         "food", "sky", "home", "plant", "jobs", "general", "geography"}

# The answer must be one of the options, so it has to appear in the prompt.
TWO_OPTION = {"basic-057", "basic-058", "basic-147"}

# Prompt rewrites. Each replaces a prompt that contained its own answer:
#   basic-005  "blackberry" carried "black"
#   basic-019  "red pepper" carried "red"
#   basic-150  "oranges" carried "orange"
PROMPT_FIX = {
    "basic-005": ("What color is a ripe eggplant?", "Purple."),
    "basic-019": ("What color is a ripe tomato?", "Red."),
    "basic-083": ("What falls from the sky when the air is very cold?", "Snow."),
    "basic-150": ("What do we call a drink made from lemons?", "Lemonade."),
}

# Kind fixes: the label must name the subject of the question.
KIND_FIX = {
    "basic-061": "general",    # counting table legs is not arithmetic
    "basic-062": "general",    # Thread entry
    "basic-065": "time",       # calendar fact, not arithmetic
    "basic-131": "plant", "basic-132": "plant", "basic-133": "plant",
    "basic-134": "plant", "basic-135": "plant",
    "basic-166": "geography", "basic-167": "geography",  # 167 named in the Thread
    "basic-168": "geography", "basic-169": "geography",
    "basic-181": "jobs", "basic-182": "jobs", "basic-183": "jobs",
    "basic-184": "jobs", "basic-185": "jobs", "basic-186": "jobs",
    "basic-187": "jobs", "basic-188": "jobs",
}

# Accepted alternatives. A row with no true alternative keeps an empty list.
# Region-dependent rows are marked below; the value lists the local answers.
ACCEPT = {
    # region: hydrant colour, crossing-sign colour
    "basic-010": ["red", "yellow"],
    "basic-011": ["yellow", "yellow-green", "green"],
    "basic-014": ["white", "pale yellow", "yellow"],
    "basic-016": ["pale green", "light green", "green"],
    "basic-003": ["orange"],
    # open questions: several true answers, one reference
    "basic-023": ["hoot", "hoo", "whoo"],
    "basic-031": ["fruit", "bananas", "banana", "nuts", "leaves", "insects", "seeds"],
    "basic-032": ["burrows", "burrow", "warrens", "underground", "holes"],
    "basic-033": ["hives", "hive", "beehives", "beehive"],
    "basic-034": ["trees", "bushes", "hedges", "buildings", "cliffs"],
    "basic-036": ["turtle", "snail", "tortoise"],
    "basic-038": ["webs", "web"],
    "basic-077": ["sunrise", "dawn", "sun up"],
    "basic-078": ["sunset", "dusk", "sundown"],
    # region: the local word for the season
    "basic-080": ["autumn", "fall"],
    "basic-081": ["storm", "gale", "hurricane", "cyclone", "tempest", "squall", "tornado"],
    "basic-083": ["snow", "sleet"],
    "basic-084": ["ice crystals", "ice", "snowflakes", "frozen water"],
    "basic-085": ["evaporates", "evaporate", "evaporation", "turns into vapor", "dries up"],
    # region: boots, the local word for wellingtons
    "basic-086": ["boots", "wellies", "wellingtons", "rain boots", "galoshes"],
    "basic-088": ["clear day", "clear", "cloudless"],
    "basic-089": ["cloudy day", "cloudy", "overcast", "grey"],
    "basic-090": ["water drops", "water droplets", "moisture", "droplets"],
    "basic-091": ["lightning", "a lightning strike", "struck by lightning", "the tree could fall"],
    "basic-092": ["hail", "hailstones"],
    "basic-093": ["clouds", "cloud", "rain clouds"],
    "basic-094": ["ice", "frozen"],
    "basic-095": ["water", "melted water"],
    "basic-097": ["bones", "bone", "skeleton"],
    "basic-098": ["hands", "hand"],
    "basic-099": ["nose"],
    "basic-100": ["fingers", "hand", "fingers and hand"],
    "basic-101": ["skull", "head", "skull bone"],
    "basic-102": ["heart"],
    "basic-103": ["cover your mouth", "cover your mouth and nose",
                  "cough into your elbow", "cover it"],
    "basic-104": ["germs", "to remove germs", "to kill germs", "to clean them",
                  "to stop germs", "to keep germs away"],
    "basic-105": ["towel"],
    "basic-106": ["dentist", "see a dentist", "go to the dentist", "visit the dentist",
                  "tell a grown-up"],
    "basic-107": ["dentist"],
    "basic-108": ["toothbrush"],
    "basic-109": ["your body needs water", "it keeps you healthy", "it keeps you hydrated",
                  "your body needs it", "to stay healthy"],
    "basic-110": ["blink", "squint", "close", "shut"],
    "basic-111": ["ears", "ear"],
    # Thread entry: several accepted answers
    "basic-112": ["it gets warm", "your heart beats faster", "you sweat", "you breathe faster",
                  "you get tired", "you get warm",
                  "your heart beats faster and you get warm"],
    # region: bandage or plaster
    "basic-113": ["clean the cut and put a bandage on it", "clean it and put a plaster on it",
                  "wash it and cover it", "put a bandage on it", "put a plaster on it",
                  "clean it"],
    "basic-114": ["sunglasses", "sun glasses"],
    "basic-116": ["excuse me", "pardon me", "excuse me please"],
    "basic-117": ["excuse me", "may i be excused", "may i leave the table"],
    "basic-118": ["nice to meet you", "hello", "hi", "pleased to meet you", "good morning"],
    "basic-119": ["i am fine", "fine thanks", "i am good", "good thanks", "i am well",
                  "well thank you", "fine thank you", "i'm fine"],
    "basic-120": ["sorry", "i am sorry", "i'm sorry", "excuse me"],
    "basic-121": ["thank you", "thanks", "thank you very much"],
    "basic-122": ["listen", "listen to them", "pay attention", "look at them"],
    "basic-123": ["may i borrow this", "may i borrow it", "can i borrow this",
                  "please may i borrow it"],
    "basic-124": ["knock", "knock first", "knock on the door"],
    "basic-125": ["put it back", "put it back where it belongs", "return it",
                  "put it on the shelf", "put it away"],
    # region: bin, trash can, garbage can
    "basic-126": ["bin", "trash", "trash can", "garbage can", "rubbish bin"],
    "basic-127": ["it is fair", "so everyone gets a turn", "to be fair",
                  "everyone gets a turn", "so everyone has a turn"],
    "basic-128": ["good morning", "hello"],
    "basic-129": ["help pick them up", "pick them up", "help them"],
    # Thread entry: several accepted answers
    "basic-130": ["say hello", "play with them", "be friendly", "welcome them",
                  "show them around", "say hello and play with them", "talk to them"],
    "basic-131": ["sunlight water air", "sun water air", "light water and air",
                  "sunlight and water", "carbon dioxide water sunlight", "sunlight water"],
    "basic-136": ["juice", "raisins", "jelly", "jam"],
    "basic-137": ["juice", "pie", "applesauce", "cider", "jam"],
    # Thread entry: eggs or chicken meat
    "basic-138": ["eggs", "chicken meat", "meat"],
    "basic-139": ["milk", "beef"],
    "basic-140": ["snack", "afternoon tea"],
    "basic-141": ["flour", "wheat"],
    "basic-142": ["milk", "curds"],
    "basic-145": ["sugar", "honey", "syrup", "icing sugar"],
    "basic-148": ["yolk"],
    "basic-150": ["lemonade", "lemon juice", "squash"],
    "basic-152": ["light and heat", "light", "heat", "warmth", "energy"],
    "basic-153": ["rock and dust", "rock", "dust", "rocks"],
    "basic-154": ["milky way galaxy", "milky way", "galaxy"],
    "basic-158": ["the earth spinning", "the earth turning", "the rotation of the earth",
                  "the earth spins"],
    "basic-160": ["meteor", "meteorite"],
    "basic-162": ["tiny water drops", "water drops", "water droplets", "droplets of water"],
    "basic-163": ["the sun is on the other side of the earth",
                  "the sun is on the other side", "the earth turned away from the sun"],
    "basic-164": ["gravity", "gravity pulls it down", "because of gravity"],
    "basic-165": ["gravity", "because of gravity", "gravity pulls them down"],
    "basic-166": ["a very high hill", "a high hill", "a large hill", "a tall hill",
                  "hill of rock and earth"],
    "basic-168": ["the shore", "seaside", "shore"],
    "basic-169": ["water that flows toward the sea", "water flowing to the sea",
                  "a stream of water", "flowing water"],
    "basic-170": ["astronomy"],
    # region: heater or radiator
    "basic-173": ["heater", "radiator"],
    "basic-174": ["keeping food cold", "to keep food cold", "keeping food fresh",
                  "storing food cold"],
    "basic-175": ["sitting", "to sit"],
    "basic-176": ["sleeping", "to sleep", "rest"],
    "basic-180": ["letting in light and air", "letting in light", "letting air in",
                  "to let in light", "letting light in"],
    # region: train driver or engineer, fireman, postman, hairdresser
    "basic-181": ["train driver", "engineer", "locomotive engineer"],
    "basic-182": ["firefighter", "fireman", "fire fighter"],
    "basic-183": ["mail carrier", "postman", "mailman", "postal worker"],
    "basic-184": ["farmer"],
    "basic-185": ["vet", "veterinarian"],
    "basic-186": ["mechanic"],
    "basic-187": ["baker"],
    "basic-188": ["barber", "hairdresser", "hair stylist"],
    "basic-189": ["carrying many people", "carrying people", "taking people places",
                  "carrying passengers"],
    "basic-190": ["climbing up", "climbing", "to climb", "reaching high places"],
}

def leaks(prompt: str, reference: str, accept: list) -> list:
    """Answer phrases that the prompt already contains, as tokens or substrings."""
    prompt_tokens = norm_tokens(prompt)
    words = re.sub(r"[^a-z0-9']+", " ", prompt.lower()).split()
    bad = []
    for form in answer_forms(reference, accept):
        toks = norm_tokens(form)
        if not toks:
            continue
        n = len(toks)
        if any(prompt_tokens[i:i + n] == toks for i in range(len(prompt_tokens) - n + 1)):
            bad.append(form)
        elif n == 1 and any(toks[0] in word for word in words):
            bad.append(form)
    return bad


def build(rows: list) -> list:
    out = []
    for row in rows:
        row = dict(row)
        if row["id"] in PROMPT_FIX:
            row["prompt"], row["reference"] = PROMPT_FIX[row["id"]]
        if row["id"] in KIND_FIX:
            row["kind"] = KIND_FIX[row["id"]]
        row["accept"] = list(ACCEPT.get(row["id"], []))
        core = row["reference"].strip().rstrip(".")
        if core.isdigit():
            word = num_words(int(core))
            if word not in row["accept"]:
                row["accept"].append(word)
        out.append(row)
    return out


def check_rows(rows: list) -> list:
    """Return a list of problems. An empty list means the set is valid."""
    problems = []
    ids = [r["id"] for r in rows]
    if len(rows) != 200:
        problems.append(f"row count is {len(rows)}, expected 200")
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    if ids != sorted(ids):
        problems.append("ids are not in order")
    prompts = [r["prompt"] for r in rows]
    if len(set(prompts)) != len(prompts):
        problems.append("duplicate prompts")
    for row in rows:
        if row.get("kind") not in KINDS:
            problems.append(f'{row["id"]}: kind {row.get("kind")!r} is not allowed')
        if not row.get("reference"):
            problems.append(f'{row["id"]}: empty reference')
        if "accept" not in row or not isinstance(row["accept"], list):
            problems.append(f'{row["id"]}: accept is missing or not a list')
            continue
        if row["id"] in TWO_OPTION:
            continue
        bad = leaks(row["prompt"], row["reference"], row["accept"])
        if bad:
            problems.append(f'{row["id"]}: prompt contains its answer: {bad}')
    return problems


def named_checks(rows: list) -> list:
    """The seven rows the Thread entry names, plus the two sweep repairs."""
    by_id = {r["id"]: r for r in rows}
    problems = []
    checks = [
        ("basic-010", lambda r: {"red", "yellow"} <= set(r["accept"]), "accept red and yellow"),
        ("basic-138", lambda r: {"eggs", "chicken meat"} <= set(r["accept"]),
         "accept eggs and chicken meat"),
        ("basic-112", lambda r: len(r["accept"]) >= 4, "several accepted answers"),
        ("basic-130", lambda r: len(r["accept"]) >= 4, "several accepted answers"),
        ("basic-019", lambda r: "red" not in r["prompt"].lower(), "prompt has no answer"),
        ("basic-062", lambda r: r["kind"] == "general", "kind general"),
        ("basic-167", lambda r: r["kind"] == "geography", "kind geography"),
        ("basic-005", lambda r: "black" not in r["prompt"].lower(), "prompt has no answer"),
        ("basic-150", lambda r: "orange" not in r["prompt"].lower(), "prompt has no answer"),
    ]
    for row_id, test, label in checks:
        row = by_id.get(row_id)
        if row is None:
            problems.append(f"{row_id}: missing")
        elif not test(row):
            problems.append(f"{row_id}: {label} failed")
    return problems


def load(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="check the output file only")
    args = ap.parse_args()

    if args.check:
        rows = load(OUT)
        source = "the fixed file"
    else:
        rows = build(load(V0))
        source = "the pre-fix snapshot, rebuilt"

    problems = check_rows(rows) + named_checks(rows)
    if problems:
        print("INVALID")
        for problem in problems:
            print(" -", problem)
        sys.exit(1)

    if not args.check:
        OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf-8")

    kinds = {}
    for row in rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    with_accept = sum(1 for r in rows if r["accept"])
    print(f"rows {len(rows)} from {source}")
    print(f"accept non-empty on {with_accept} rows; total alternatives "
          f"{sum(len(r['accept']) for r in rows)}")
    print("kinds:", ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    print("changed prompts:", ", ".join(sorted(PROMPT_FIX)))
    print("changed kinds:", ", ".join(sorted(KIND_FIX)))
    if not args.check:
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
