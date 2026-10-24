"""Apply hand labels to a phase D failures file and recount the classes.

The matcher in ``data/eval_basic.py`` decides ``correct`` by phrase match only.
Everything else needs a human, so this tool applies a labels file written by
hand and rewrites ``cls_semantic`` in place.

Labels file: one line per row, ``<row number> <label>``, where the row number is
1-based in the failures file and the label is correct, wrong fact, or off topic.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = ("correct", "wrong fact", "off topic")


def read_labels(path):
    labels = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        num, label = line.split(None, 1)
        label = label.strip()
        if label not in LABELS:
            raise SystemExit(f"line {num}: unknown label {label!r}")
        labels[int(num)] = label
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--failures", required=True)
    ap.add_argument("--show", type=int, default=3, help="examples per class")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.failures).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    labels = read_labels(args.labels)
    missing = [i for i in range(1, len(rows) + 1) if i not in labels]
    extra = [i for i in labels if i > len(rows)]
    if missing or extra:
        raise SystemExit(f"labels do not cover the rows: missing {missing[:5]}, extra {extra[:5]}")

    kept = dropped = 0
    for i, row in enumerate(rows, 1):
        matcher = row.get("cls_semantic")
        row["cls_semantic"] = labels[i]
        if matcher == "correct" and labels[i] == "correct":
            kept += 1
        elif matcher == "correct":
            dropped += 1

    Path(args.failures).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    semantic = Counter(row["cls_semantic"] for row in rows)
    print("semantic counts:", dict(semantic))
    print(f"matcher correct kept {kept}, rejected {dropped}")
    for cls in LABELS:
        picks = [row for row in rows if row["cls_semantic"] == cls][: args.show]
        for row in picks:
            print(f"  [{cls}] {row['prompt']} -> {row['reply'][:110]!r}")


if __name__ == "__main__":
    main()
