"""Download LittleCurriculum shards by index into data/raw/."""
import sys

from huggingface_hub import hf_hub_download

from common import RAW, REPO, shard_name, timed


def main(indices: list[int]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for i in indices:
        with timed(f"download {shard_name(i)}"):
            p = hf_hub_download(REPO, shard_name(i), repo_type="dataset", local_dir=RAW)
        print(p, (RAW / shard_name(i)).stat().st_size, flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
