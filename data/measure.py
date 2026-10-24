"""Measure documents, text bytes, and file size of shards (streaming).

Run: uv run --project data python data/measure.py 0 1
"""
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import RAW, shard_name, timed


def measure(i: int) -> dict:
    path = RAW / shard_name(i)
    pf = pq.ParquetFile(path)
    docs = 0
    text_bytes = 0
    for batch in pf.iter_batches(batch_size=8192, columns=["text"]):
        col = batch.column(0)
        docs += len(col)
        text_bytes += int(pc.sum(pc.binary_length(col)).as_py() or 0)
    return {
        "shard": shard_name(i),
        "docs": docs,
        "text_bytes": text_bytes,
        "file_bytes": path.stat().st_size,
        "row_groups": pf.num_row_groups,
    }


if __name__ == "__main__":
    for a in sys.argv[1:]:
        with timed(f"measure {a}"):
            print(measure(int(a)), flush=True)
