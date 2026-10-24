"""Stage 0 driver: sync each backend env, run worker.py, print one row each.

Usage:
  uv run --project probe python probe/bench.py [--quick] [--only NAME ...]

Backends run strictly one after another so they do not disturb each other.
Raw JSON goes to probe/results/raw/ (git-ignored). The summary goes to
probe/results/summary.json and probe/results/table.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROBE = Path(__file__).resolve().parent
RAW = PROBE / "results" / "raw"
UV = "uv"

ENVS = {
    "cpu": PROBE,
    "directml": PROBE / "envs" / "directml",
    "rocm": PROBE / "envs" / "rocm",
    "ort": PROBE / "envs" / "ort",
}

# tag, env, backend, threads, extra worker args
CONFIGS = [
    ("cpu-t1", "cpu", "cpu", 1, []),
    ("cpu-t2", "cpu", "cpu", 2, []),
    ("cpu-t4", "cpu", "cpu", 4, []),
    ("cpu-t8", "cpu", "cpu", 8, []),
    ("cpu-t16", "cpu", "cpu", 16, []),
    ("directml", "directml", "directml", 0, []),
    ("directml-manual-adam", "directml", "directml", 0,
     ["--optim", "manual"]),
    ("directml-manual-adam-b32", "directml", "directml", 0,
     ["--optim", "manual", "--batch", "32"]),
    ("directml-fp16-infer", "directml", "directml", 0,
     ["--optim", "manual", "--infer-dtype", "fp16"]),
    ("rocm", "rocm", "rocm", 0, []),
    ("ort-dml", "ort", "ort-dml", 0, []),
    ("ort-cpu-t1", "ort", "ort-cpu", 1, []),
    ("ort-cpu-t2", "ort", "ort-cpu", 2, []),
    ("ort-cpu-t4", "ort", "ort-cpu", 4, []),
    ("ort-cpu-t8", "ort", "ort-cpu", 8, []),
]


def sync_env(env):
    """Return (ok, log tail). A failed sync means 'not installable'."""
    t0 = time.time()
    p = subprocess.run([UV, "sync", "--project", str(ENVS[env])],
                       capture_output=True, text=True)
    text = (p.stdout + p.stderr).strip()
    tail = "\n".join(text.splitlines()[-12:])
    return p.returncode == 0, tail, round(time.time() - t0, 1)


def crash_site(err, code):
    """Name the innermost Python frame of a native crash."""
    kind = "access violation" if "access violation" in err else "exit"
    m = re.search(r'File "[^"]*[\\/]([^"\\/]+)", line (\d+) in (\S+)', err)
    where = f"{m.group(3)} ({m.group(1)}:{m.group(2)})" if m else "worker"
    return where, f"{kind}, exit code {code & 0xFFFFFFFF:#x}"


def run_best(tag, env, backend, threads, extra, quick, timeout, runs):
    """Run the worker `runs` times. Keep the best train and best infer.

    Other processes share this machine, so one run can be slowed by them.
    Every run stays in res["runs"] with its ambient CPU load.
    """
    all_runs = [run_one(tag, env, backend, threads, extra, quick, timeout)
                for _ in range(runs)]
    ok = [r for r in all_runs if r.get("status") != "failed"] or all_runs
    best = dict(max(ok, key=lambda r: (r.get("train") or {}).get(
        "tokens_per_s", 0)))
    inf_best = max(ok, key=lambda r: (r.get("infer") or {}).get(
        "tokens_per_s", 0))
    if inf_best.get("infer"):
        best["infer"] = inf_best["infer"]
    best["runs"] = [{
        "ambient_cpu_pct": r.get("ambient_cpu_pct"),
        "train_tps": (r.get("train") or {}).get("tokens_per_s"),
        "infer_tps": (r.get("infer") or {}).get("tokens_per_s"),
    } for r in all_runs]
    best["best_of"] = runs
    return best


def run_one(tag, env, backend, threads, extra, quick, timeout):
    out = RAW / f"{tag}{'-quick' if quick else ''}.json"
    if out.exists():
        out.unlink()
    cmd = [UV, "run", "--project", str(ENVS[env]), "python",
           str(PROBE / "worker.py"), "--backend", backend, "--tag", tag,
           "--out", str(out), "--onnx-path", str(RAW / "probe.onnx")]
    cmd += extra
    if threads:
        cmd += ["--threads", str(threads)]
    if quick:
        cmd.append("--quick")
    t0 = time.time()
    try:
        env = dict(os.environ, PYTHONFAULTHANDLER="1")
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, env=env)
        err = p.stderr[-1500:]
        code = p.returncode
    except subprocess.TimeoutExpired as e:
        err = f"timeout after {timeout}s"
        code = -1
        if e.stderr:
            err += "\n" + (e.stderr if isinstance(e.stderr, str)
                           else e.stderr.decode(errors="replace"))[-800:]
    wall = round(time.time() - t0, 1)
    if out.exists():
        res = json.loads(out.read_text())
    else:
        res = {"tag": tag, "backend": backend, "threads": threads,
               "status": "failed",
               "error": f"worker exit {code:#x}: {err}"[-1200:],
               "first_failing_op": list(crash_site(err, code))}
    res["driver_wall_s"] = wall
    return res


def fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def row(res):
    tr, inf = res.get("train") or {}, res.get("infer") or {}
    mems = [x for x in (tr.get("gpu_mem_peak_mb"),
                        inf.get("gpu_mem_peak_mb"),
                        tr.get("torch_peak_alloc_mb")) if x]
    gpu_mem = max(mems) if mems else None
    ff = res.get("first_failing_op")
    fails = [k for k, v in (res.get("op_smoke") or {}).items() if v != "ok"]
    if res.get("train_error") and not fails:
        fails = ["train: " + res["train_error"][:60]]
    if res.get("status") == "failed" and not fails and ff:
        fails = [f"{ff[0]}: {ff[1]}"[:90]]
    return {
        "tag": res["tag"],
        "install": res.get("install", "ok"),
        "status": res.get("status"),
        "failing_ops": ", ".join(fails) or "none",
        "fallback_ops": ", ".join(res.get("cpu_fallback_ops") or []) or "none",
        "train_tps": tr.get("tokens_per_s"),
        "train_cores": tr.get("cpu_cores_avg"),
        "train_gpu_util": tr.get("gpu_util_avg"),
        "infer_tps": inf.get("tokens_per_s"),
        "infer_cores": inf.get("cpu_cores_avg"),
        "infer_gpu_util": inf.get("gpu_util_avg"),
        "train_per_core": (round(tr["tokens_per_s"] / tr["cpu_cores_avg"], 1)
                           if tr.get("cpu_cores_avg") else None),
        "infer_per_core": (round(inf["tokens_per_s"] / inf["cpu_cores_avg"], 1)
                           if inf.get("cpu_cores_avg") else None),
        "sys_cpu": tr.get("system_cpu_pct", inf.get("system_cpu_pct")),
        "ambient": res.get("ambient_cpu_pct"),
        "ram_mb": res.get("peak_ram_mb"),
        "gpu_mem_mb": gpu_mem,
        "loss": (f"{tr['loss_first']}->{tr['loss_last']}" if tr else "-"),
        "wall_s": res.get("total_wall_s"),
        "_first_failing_op": ff,
    }


COLS = [
    ("tag", "backend"), ("install", "install"), ("status", "run"),
    ("failing_ops", "ops that fail"), ("fallback_ops", "CPU fallback ops"),
    ("train_tps", "train tok/s"), ("train_cores", "train cores"),
    ("train_per_core", "train tok/s/core"),
    ("train_gpu_util", "train GPU%"), ("infer_tps", "infer tok/s"),
    ("infer_cores", "infer cores"),
    ("infer_per_core", "infer tok/s/core"), ("infer_gpu_util", "infer GPU%"),
    ("sys_cpu", "system CPU%"), ("ambient", "ambient CPU%"),
    ("ram_mb", "peak RAM MB"), ("gpu_mem_mb", "peak GPU MB"),
    ("loss", "loss 1st->last"), ("wall_s", "wall s"),
]


def table(rows):
    head = "| " + " | ".join(h for _, h in COLS) + " |"
    sep = "|" + "|".join("---" for _ in COLS) + "|"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r[k]).replace("|", "/")
                                       for k, _ in COLS) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="20 train steps, 64 generated tokens")
    ap.add_argument("--only", nargs="*", help="tags to run")
    ap.add_argument("--runs", type=int, default=1,
                    help="repeat each backend; keep best train and infer")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    synced = {}
    results = []
    for tag, env, backend, threads, extra in CONFIGS:
        if args.only and tag not in args.only:
            continue
        if env not in synced:
            print(f"[bench] sync {env}", file=sys.stderr, flush=True)
            synced[env] = sync_env(env)
        ok, tail, secs = synced[env]
        if not ok:
            res = {"tag": tag, "backend": backend, "threads": threads,
                   "install": "not installable", "status": "skipped",
                   "install_error": tail,
                   "first_failing_op": ["install", tail.splitlines()[-1]]}
        else:
            print(f"[bench] run {tag}", file=sys.stderr, flush=True)
            res = run_best(tag, env, backend, threads, extra, args.quick,
                           args.timeout, args.runs)
            res["install"] = "ok"
        results.append(res)
        print(json.dumps({k: v for k, v in row(res).items()
                          if not k.startswith("_")}), flush=True)

    rows = [row(r) for r in results]
    suffix = "-quick" if args.quick else ""
    (PROBE / "results").mkdir(exist_ok=True)
    (PROBE / "results" / f"summary{suffix}.json").write_text(
        json.dumps(results, indent=2, default=str))
    md = table(rows)
    (PROBE / "results" / f"table{suffix}.md").write_text(md + "\n")
    print()
    print(md)


if __name__ == "__main__":
    main()
