"""List dataset shard files and sizes from the Hub; print summary stats."""
import json
import re
import sys

from huggingface_hub import HfApi

REPO = "littlelearner/LittleCurriculum"


def main() -> None:
    api = HfApi()
    files = [
        (e.path, e.size)
        for e in api.list_repo_tree(REPO, repo_type="dataset", recursive=True)
        if hasattr(e, "size")
    ]
    shards = sorted((p, s) for p, s in files if re.fullmatch(r"shard_\d+\.parquet", p))
    nums = [int(re.findall(r"\d+", p)[0]) for p, _ in shards]
    sizes = [s for _, s in shards]
    missing = sorted(set(range(max(nums) + 1)) - set(nums))
    out = {
        "other_files": [(p, s) for p, s in files if (p, s) not in shards],
        "shard_count": len(shards),
        "max_index": max(nums),
        "missing_indices": missing,
        "total_bytes": sum(sizes),
        "min_bytes": min(sizes),
        "max_bytes": max(sizes),
        "mean_bytes": sum(sizes) / len(sizes),
        "first5": shards[:5],
    }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
