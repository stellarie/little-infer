"""CPU-seconds per 1,000 tokens for the model GEMMs with real trained weights.

    uv run --project train python train/gemm_cost.py

Compares, on one thread:
  F weights in fp32 (gemm/ f32 kernel and torch.mm)
  T weights packed to t2 (gemm/ t2 kernels)
The tied LM head stays fp32 in both runs. It is counted in a separate row.
One forward pass runs the 24 trunk matrices in layer order, so the weights
cycle through the cache the way a decode step does. M=1 is decode. M=512 is prefill.
CPU time comes from CLOCK_PROCESS_CPUTIME_ID on Linux and from
QueryProcessCycleTime on Windows, as in gemm/bench/benchlib.py.
"""
import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS, run_dir  # noqa: E402
from data import chunk_count, gather, open_tokens, val_subset  # noqa: E402
from export_t2 import CaptureInputs, load_gemm, load_model  # noqa: E402


class CpuClock:
    """Process CPU seconds over all threads, with nanosecond resolution."""

    kind = "CLOCK_PROCESS_CPUTIME_ID"

    def now(self):
        return time.process_time()


class WinCpuClock:
    """Process CPU seconds over all threads, calibrated on one busy thread."""

    kind = "QueryProcessCycleTime"

    def __init__(self):
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.QueryProcessCycleTime.argtypes = [wintypes.HANDLE,
                                              ctypes.POINTER(ctypes.c_ulonglong)]
        self._k32, self._h, self._v = k32, k32.GetCurrentProcess(), ctypes.c_ulonglong()
        c0, w0 = self._cycles(), time.perf_counter()
        while time.perf_counter() - w0 < 0.4:
            pass
        self._rate = (self._cycles() - c0) / (time.perf_counter() - w0)

    @property
    def rate_ghz(self):
        return self._rate / 1e9

    def _cycles(self):
        self._k32.QueryProcessCycleTime(self._h, ctypes.byref(self._v))
        return self._v.value

    def now(self):
        return self._cycles() / self._rate


def cpu_clock():
    """The process CPU clock of this platform."""
    if sys.platform == "win32":
        return WinCpuClock()
    return CpuClock()


def real_cases(ig, model, tokens):
    """Per-matrix (name, w, x512, x1) with activations captured from the model."""
    cap = CaptureInputs(model)
    head_in = []
    hook = model.norm.register_forward_hook(
        lambda m, a, out: head_in.append(out.detach().reshape(-1, out.shape[-1])))
    with torch.no_grad():
        model(tokens)
    hook.remove()
    cap.close()
    cases = []
    for name, mod in model.quant_linears():
        x = cap.inputs[name][:512].numpy().copy()
        cases.append((name, mod.weight.detach().numpy().copy(), x, x[:1].copy()))
    x = head_in[0][:512].numpy().copy()
    head = ("head", model.embed.weight.detach().numpy().copy(), x, x[:1].copy())
    return cases, head


def timed(clock, fn, reps, repeats=9, max_sets=3, max_spread=0.20):
    """Median CPU and wall seconds per call over `repeats` repeats.

    Another workload shares this machine. A set with spread above 20% runs again,
    up to 3 sets, and the set with the smallest spread wins (as in gemm/bench).
    """
    fn()
    best = None
    for _ in range(max_sets):
        cpu, wall = [], []
        for _ in range(repeats):
            c0, w0 = clock.now(), time.perf_counter()
            for _ in range(reps):
                fn()
            cpu.append((clock.now() - c0) / reps)
            wall.append((time.perf_counter() - w0) / reps)
        med = statistics.median(cpu)
        spread = (max(cpu) - min(cpu)) / med
        if best is None or spread < best[2]:
            best = (med, statistics.median(wall), spread)
        if spread <= max_spread:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-model", default=str(run_dir("F") / "model.pt"))
    ap.add_argument("--t-model", default=str(run_dir("T") / "model.pt"))
    ap.add_argument("--out", default=str(RUNS / "gemm_cost.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    ig = load_gemm()
    clock = cpu_clock()
    val = open_tokens("val")
    ids = val_subset(chunk_count(len(val)))[:2]
    tokens = gather(val, ids)[:, :-1]
    f_cases, f_head = real_cases(ig, load_model(Path(args.f_model)), tokens)
    t_cases, t_head = real_cases(ig, load_model(Path(args.t_model)), tokens)

    # Build the kernels once; packing is not part of the cost.
    def f32_entry(c):
        name, w, x512, x1 = c
        return dict(name=name, n=w.shape[0], k=w.shape[1], wp=ig.f32_pack(w),
                    w=torch.from_numpy(w), x512=x512, x1=x1)

    def t2_entry(c):
        name, w, x512, x1 = c
        tern, ws = ig.t2_quantize(w)
        return dict(name=name, n=w.shape[0], k=w.shape[1], ws=ws,
                    packed=ig.t2_pack(tern), x512=x512, x1=x1)

    f_ent = [f32_entry(c) for c in f_cases]
    t_ent = [t2_entry(c) for c in t_cases]
    f_head_ent, t_head_ent = f32_entry(f_head), f32_entry(t_head)
    bytes_f32 = sum(e["wp"].nbytes for e in f_ent)
    bytes_t2 = sum(e["packed"].nbytes + e["ws"].nbytes for e in t_ent)
    bytes_head = f_head_ent["wp"].nbytes

    lib, ptr = ig.lib, ig.ptr

    def f32_pass(ents, key):
        # Keep the output arrays referenced: the kernel writes through raw pointers.
        outs = [np.empty((e[key].shape[0], e["n"]), np.float32) for e in ents]
        calls = [(ptr(e[key]), e[key].shape[0], ptr(e["wp"]), e["n"], e["k"], ptr(o))
                 for e, o in zip(ents, outs)]

        def run():
            outs  # noqa: B018 - closure keeps the buffers alive
            for x, m, wp, n, k, y in calls:
                lib.little_f32_gemm(x, m, wp, n, k, y, 1)
        return run, len(calls)

    def t2_pass(ents, key, deq=False):
        fn = lib.little_t2_gemm_deq if deq else lib.little_t2_gemm
        outs = [np.empty((e[key].shape[0], e["n"]), np.float32) for e in ents]
        calls = [(ptr(e[key]), e[key].shape[0], ptr(e["packed"]), ptr(e["ws"]),
                  e["n"], e["k"], ptr(o)) for e, o in zip(ents, outs)]

        def run():
            outs  # noqa: B018 - closure keeps the buffers alive
            for x, m, wp, ws, n, k, y in calls:
                fn(x, m, wp, ws, n, k, y, 1)
        return run, len(calls)

    def torch_pass(ents, key):
        xs = {id(e): torch.from_numpy(e[key]) for e in ents}
        out = {id(e): torch.empty(e[key].shape[0], e["n"]) for e in ents}

        def run():
            for e in ents:
                torch.mm(xs[id(e)], e["w"].t(), out=out[id(e)])
        return run, 0  # torch rows keep their own Python overhead

    # One ctypes call costs about 1 us. Remove it, as gemm/bench does.
    noop_cpu, _, _ = timed(clock, lambda: lib.little_noop(0, 0, 0, 0, 0, 0, 0), 20000)
    print(f"ctypes call overhead removed per kernel call: {noop_cpu * 1e6:.2f} us")

    load_before = psutil.cpu_percent(interval=2.0)
    rows = {}
    plan = [("decode", "x1", 1, 400), ("prefill", "x512", 512, 4)]
    for phase, key, m, reps in plan:
        for label, (fn, n_calls) in [
            ("trunk f32 (F weights, ours)", f32_pass(f_ent, key)),
            ("trunk fp32 torch.mm (F weights)", torch_pass(f_ent, key)),
            ("trunk t2 (T weights)", t2_pass(t_ent, key)),
            ("trunk t2 dequant (T weights)", t2_pass(t_ent, key, deq=True)),
            ("head f32 (F run)", f32_pass([f_head_ent], key)),
            ("head f32 (T run)", f32_pass([t_head_ent], key)),
        ]:
            if phase == "decode" and "dequant" in label:
                continue  # the dequant path is for large M only
            cpu, wall, spread = timed(clock, fn, reps)
            cpu_raw = cpu
            cpu = max(cpu - n_calls * noop_cpu, 0.0)
            rows[f"{phase}|{label}"] = {
                "cpu_s_per_1k_tokens": cpu / m * 1000,
                "cpu_s_per_1k_tokens_raw": cpu_raw / m * 1000,
                "wall_s_per_1k_tokens": wall / m * 1000, "spread": spread}
            print(f"{phase:8s} {label:34s} {cpu / m * 1000:8.4f} CPU-s/1k tokens "
                  f"(raw {cpu_raw / m * 1000:.4f}, spread {spread:.1%})", flush=True)
    load_after = psutil.cpu_percent(interval=2.0)

    summary = {}
    for phase in ("decode", "prefill"):
        g = lambda label: rows[f"{phase}|{label}"]["cpu_s_per_1k_tokens"]  # noqa: E731
        f_trunk, f_torch = g("trunk f32 (F weights, ours)"), g("trunk fp32 torch.mm (F weights)")
        t_trunk = g("trunk t2 (T weights)")
        t_deq = (g("trunk t2 dequant (T weights)")
                 if f"{phase}|trunk t2 dequant (T weights)" in rows else None)
        f_total = f_trunk + g("head f32 (F run)")
        t_total = t_trunk + g("head f32 (T run)")
        torch_total = f_torch + g("head f32 (F run)")
        summary[phase] = {
            "trunk_f32": f_trunk, "trunk_torch_fp32": f_torch, "trunk_t2": t_trunk,
            "trunk_t2_dequant": t_deq, "head_f32": g("head f32 (T run)"),
            "total_f32_ours": f_total, "total_t2_plus_f32_head": t_total,
            "total_torch_fp32_plus_f32_head": torch_total,
            "ratio_trunk_f32_over_t2": f_trunk / t_trunk,
            "ratio_total_f32_over_t2": f_total / t_total,
            "ratio_total_torch_over_t2": torch_total / t_total}
    res = {"rows": rows, "summary": summary,
           "weights_bytes": {"trunk_f32": int(bytes_f32), "trunk_t2": int(bytes_t2),
                             "head_f32": int(bytes_head)},
           "machine_cpu_pct_before": load_before, "machine_cpu_pct_after": load_after,
           "cpu_clock": clock.kind, "threads": 1,
           "ctypes_call_overhead_us": noop_cpu * 1e6,
           "torch": torch.__version__, "numpy": np.__version__,
           "f_model": args.f_model, "t_model": args.t_model}
    if hasattr(clock, "rate_ghz"):
        res["clock_ghz"] = round(clock.rate_ghz, 3)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"machine CPU before {load_before}% after {load_after}%; wrote {args.out}")


if __name__ == "__main__":
    main()
