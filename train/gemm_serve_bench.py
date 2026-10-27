"""Row-count policy and top-1 agreement of the little_gemm serve path.

``--speed`` times the q8 and t2 kernels of every block matmul shape at several
row counts, with ``deq`` off and on, and prints the row count where the deq
path starts to win. It also prints the GEMM time per decoded token.
``--agreement N`` replays N validation positions through torch and the gemm q8
backend, one token per step, and prints the share of equal argmax tokens.

``--deq`` forces the kernel choice, so the int8 and deq paths can be measured
with the same backend code. The default ``auto`` keeps the backend policy.

Usage:
    LITTLE_CORPUS=wikien uv run --project train python train/gemm_serve_bench.py --run F --speed
    LITTLE_CORPUS=wikien uv run --project train python train/gemm_serve_bench.py --run F --agreement 2000
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

TRAIN = Path(__file__).resolve().parent
ROOT = TRAIN.parent
for p in (str(TRAIN), str(ROOT / "gemm" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import backend as backend_mod
from bench_backend import prompt_ids
from common import CTX
from data import chunk_count, open_tokens, val_subset

ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 512)
CALLS = 50
FORMATS = ("q8", "t2")
SERVE_AGREEMENT_BAR = 0.98


class ForcedDeq:
    """The kernel module with ``deq`` fixed for ``q8_gemm`` and ``t2_gemm``.

    ``act`` picks the q8 activation scales. ``ref`` swaps the q8 kernel for
    the numpy reference, so the quantizer can be judged without the C kernel.
    """

    def __init__(self, lg, deq, act="row", ref=False):
        self._lg, self._deq, self._act, self._ref = lg, deq, act, ref

    def __getattr__(self, name):
        return getattr(self._lg, name)

    def q8_gemm(self, x, wq, ws, k, threads=1, deq=False):
        if self._ref:
            from little_gemm import reference
            fn = reference.q8_gemm_qb_ref if self._act == "blk" else reference.q8_gemm_ref
            return fn(x, wq, ws).astype(np.float32)
        return self._lg.q8_gemm(x, wq, ws, k, threads, deq=self._deq, act=self._act)

    def t2_gemm(self, x, packed, ws, k, threads=1, deq=False):
        return self._lg.t2_gemm(x, packed, ws, k, threads, deq=self._deq)


def load_gemm(run, kind, threads, deq, act="row", ref=False):
    """A gemm backend. ``deq`` is "auto", "on", or "off"."""
    b = backend_mod.load(run, kind, threads)
    if deq != "auto":
        b.lg = ForcedDeq(b.lg, deq == "on", act, ref)
    return b


def median_call_s(fn):
    fn()
    times = []
    for _ in range(CALLS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def time_layer(b, packed, m, deq, act="row"):
    kind, data, _, k = packed
    x = np.random.default_rng(m).standard_normal((m, k)).astype(np.float32)
    if kind == "q8":
        return median_call_s(
            lambda: b.lg.q8_gemm(x, data[0], data[1], k, b.threads, deq=deq, act=act))
    return median_call_s(lambda: b.lg.t2_gemm(x, data[0], data[1], k, b.threads, deq=deq))


def crossover(rows, deq_us, int8_us):
    """Smallest row count where deq is faster, or None."""
    for m, d, i in zip(rows, deq_us, int8_us):
        if d < i:
            return m
    return None


def speed_formats(run, threads, act="row"):
    """Time each format at every row count. Print one table per format."""
    result = {}
    for kind in FORMATS:
        b = backend_mod.load(run, kind, threads)
        layers = [("qkv", b.layers[0]["qkv"]), ("out", b.layers[0]["out"]),
                  ("gate_up", b.layers[0]["gate_up"]), ("down", b.layers[0]["down"])]
        per_layer = {}
        for name, packed in layers:
            per_layer[name] = [(time_layer(b, packed, m, False, act), time_layer(b, packed, m, True))
                               for m in ROWS]
        print(f"\n{kind}: median of {CALLS} calls, threads={threads}, us per call "
              f"(int8 / deq)")
        print("| layer | N x K | " + " | ".join(f"M={m}" for m in ROWS) + " |")
        print("|---|---|" + "---:|" * len(ROWS))
        for name, packed in layers:
            cells = [f"{i * 1e6:.1f} / {d * 1e6:.1f}" for i, d in per_layer[name]]
            print(f"| {name} | {packed[2]}x{packed[3]} | " + " | ".join(cells) + " |")
        block_int8 = [sum(per_layer[n][j][0] for n in per_layer) * 1e6 for j in range(len(ROWS))]
        block_deq = [sum(per_layer[n][j][1] for n in per_layer) * 1e6 for j in range(len(ROWS))]
        print("| block sum | | " + " | ".join(
            f"{i:.1f} / {d:.1f}" for i, d in zip(block_int8, block_deq)) + " |")
        for name, times in per_layer.items():
            where = crossover(ROWS, [d for _, d in times], [i for i, _ in times])
            print(f"{kind} {name}: deq is faster from M={where}")
        cross = crossover(ROWS, block_deq, block_int8)
        print(f"{kind} block sum: deq is faster from M={cross}")
        result[kind] = cross
    return result


def decode_gemm_ms(run, kind, threads, deq, act="row", steps=64):
    """GEMM milliseconds per token over a greedy decode after a 64-token prompt."""
    b = load_gemm(run, kind, threads, deq, act)
    ids = prompt_ids(64, b.cfg.vocab_size)
    nxt = int(np.argmax(b.prefill(ids)))
    b.reset_timers()
    for _ in range(steps):
        nxt = int(np.argmax(b.step(nxt)))
    return 1e3 * b.t_gemm / steps, 1e3 * b.t_forward / steps


def speed(run, threads, deq, act="row"):
    cross = speed_formats(run, threads, act)
    print(f"\nt_gemm per decoded token, 64-token prompt, 64 greedy steps, threads={threads}, "
          f"deq={deq}")
    for kind in FORMATS:
        gemm_ms, fwd_ms = decode_gemm_ms(run, kind, threads, deq, act)
        print(f"{kind}: t_gemm {gemm_ms:.3f} ms/token, forward {fwd_ms:.3f} ms/token")
    return cross


def val_positions(n):
    """Chunks of validation tokens, each chunk replayed from position 0."""
    val = open_tokens("val")
    ids = val_subset(chunk_count(len(val)))
    n_chunks = -(-n // CTX)
    picks = ids[np.linspace(0, len(ids) - 1, n_chunks).round().astype(int)]
    left = n
    for c in picks:
        take = min(CTX, left)
        yield np.asarray(val[int(c) * CTX: int(c) * CTX + take], dtype=np.int64)
        left -= take


def agreement(run, n, threads, deq, act="row", ref=False):
    """Share of positions where gemm q8 and torch pick the same top-1 token.

    Every position is one decode step, so the activation of each kernel call
    has one row.
    """
    tb = backend_mod.load(run, "torch", threads)
    gb = load_gemm(run, "q8", threads, deq, act, ref)
    hits = total = 0
    for chunk in val_positions(n):
        tb.reset()
        gb.reset()
        for tid in chunk:
            hits += int(int(tb.step(int(tid)).argmax()) == int(gb.step(int(tid)).argmax()))
            total += 1
    return hits, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="F")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--agreement", type=int, default=0, metavar="N")
    ap.add_argument("--deq", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--act", choices=("row", "blk"), default="row")
    ap.add_argument("--ref", action="store_true")
    a = ap.parse_args()
    if not (a.speed or a.agreement):
        ap.error("pass --speed, --agreement N, or both")
    if (a.act == "blk" or a.ref) and a.deq != "off":
        ap.error("--act blk and --ref need --deq off")
    if a.ref and not a.agreement:
        ap.error("--ref works with --agreement only")
    if a.ref and a.speed:
        ap.error("--ref cannot combine with --speed")
    if a.speed:
        speed(a.run, a.threads, a.deq, a.act)
    if a.agreement:
        hits, total = agreement(a.run, a.agreement, a.threads, a.deq, a.act, a.ref)
        value = hits / total
        verdict = "meets" if value >= SERVE_AGREEMENT_BAR else "misses"
        act = "policy" if a.deq == "auto" else a.act
        print(f"\ngemm q8 vs torch, run {a.run}, deq={a.deq}, act={act}, ref={a.ref}, "
              f"threads={a.threads}: "
              f"{hits}/{total} = {value:.4f}, {verdict} the {SERVE_AGREEMENT_BAR} bar")


if __name__ == "__main__":
    main()
