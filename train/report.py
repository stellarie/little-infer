"""Print the loss-curve and resource tables for train/RESULTS.md.

    uv run --project train python train/report.py
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS  # noqa: E402


def read(run: str):
    rows = [json.loads(line) for line in (RUNS / run / "log.jsonl").read_text().splitlines()]
    cfg = next(r for r in rows if r["event"] == "config")
    train = {r["step"]: r for r in rows if r["event"] == "train"}
    val = {r["step"]: r for r in rows if r["event"] == "val"}
    summ = next((r for r in rows if r["event"] == "summary"), None)
    return cfg, train, val, summ


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def gemm_table():
    sets = [json.loads(p.read_text()) for p in sorted(RUNS.glob("gemm_cost_[0-9].json"))]
    if not sets:
        return
    print()
    print(f"GEMM CPU-seconds per 1,000 tokens, median of {len(sets)} sets "
          f"(min to max in brackets), one thread")
    for phase in ("decode", "prefill"):
        def vals(label):
            return [s["rows"][f"{phase}|{label}"]["cpu_s_per_1k_tokens"] for s in sets]

        def med(label):
            return statistics.median(vals(label))
        head = statistics.median(vals("head f32 (F run)") + vals("head f32 (T run)"))
        f32, tor, t2 = (med("trunk f32 (F weights, ours)"),
                        med("trunk fp32 torch.mm (F weights)"), med("trunk t2 (T weights)"))
        print(f"{phase}: trunk f32 {f32:.4f} [{min(vals('trunk f32 (F weights, ours)')):.4f}-"
              f"{max(vals('trunk f32 (F weights, ours)')):.4f}], trunk torch fp32 {tor:.4f}, "
              f"trunk t2 {t2:.4f} [{min(vals('trunk t2 (T weights)')):.4f}-"
              f"{max(vals('trunk t2 (T weights)')):.4f}], head f32 {head:.4f}")
        if phase == "prefill":
            print(f"  t2 dequant {med('trunk t2 dequant (T weights)'):.4f}")
        print(f"  total F (f32+head) {f32 + head:.4f}, total F torch {tor + head:.4f}, "
              f"total T (t2+head) {t2 + head:.4f}; "
              f"ratio trunk f32/t2 {f32 / t2:.2f}, total f32/T {(f32 + head) / (t2 + head):.2f}, "
              f"total torch/T {(tor + head) / (t2 + head):.2f}")
    print("machine CPU% before/after:",
          [(s["machine_cpu_pct_before"], s["machine_cpu_pct_after"]) for s in sets])
    print("weight bytes:", sets[0]["weights_bytes"])


def main():
    f_cfg, f_tr, f_val, f_sum = read("F")
    t_cfg, t_tr, t_val, t_sum = read("T")
    print("| step | tokens (M) | F train | T train | T - F train | F val | T val | T - F val |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    steps = sorted(set(f_val) | set(t_val))
    first = [s for s in (50, 500, 1000) if s in f_tr]
    for s in first + steps:
        ft, tt = f_tr.get(s), t_tr.get(s)
        fv, tv = f_val.get(s), t_val.get(s)
        tok = (ft or tt or fv or tv)["tokens"] / 1e6
        d_tr = (tt["loss"] - ft["loss"]) if ft and tt else None
        d_v = (tv["val_nats"] - fv["val_nats"]) if fv and tv else None
        print(f"| {s} | {tok:.1f} | {fmt(ft and ft['loss'])} | {fmt(tt and tt['loss'])} | "
              f"{fmt(d_tr)} | {fmt(fv and fv['val_nats'])} | {fmt(tv and tv['val_nats'])} | "
              f"{fmt(d_v)} |")
    print()
    for name, tr, summ in (("F", f_tr, f_sum), ("T", t_tr, t_sum)):
        steady = [r for s, r in tr.items() if s > 50]
        med = lambda key: statistics.median(r[key] for r in steady if r.get(key) is not None)  # noqa: E731
        print(f"run {name}: median tok/s {med('tok_s'):.0f}, cores {med('cpu_cores'):.2f}, "
              f"system CPU {med('sys_cpu_pct'):.1f}%, GPU {med('gpu_pct'):.1f}%, "
              f"GPU MB {med('gpu_mb'):.0f}, max grad norm window {max(r['gnorm'] for r in steady):.2f}")
        if summ:
            print(f"  summary: {json.dumps({k: v for k, v in summ.items() if k not in ('event', 'time')})}")
    for name in ("F", "T"):
        p = RUNS / name / "data_hash.json"
        print(name, p.read_text() if p.exists() else "no hash")
    gemm_table()


if __name__ == "__main__":
    main()
