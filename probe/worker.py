"""Run one backend measurement and write a JSON result.

This file runs inside a backend env. bench.py is the driver.
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROC = psutil.Process()
VOCAB = 8192
SEQ = 256


def log(msg):
    print(f"[worker] {msg}", file=sys.stderr, flush=True)


class GpuSampler:
    """Sample per-process GPU counters with typeperf once per second."""

    def __init__(self):
        pid = PROC.pid
        self.paths = [
            rf"\GPU Engine(pid_{pid}_*)\Utilization Percentage",
            rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage",
        ]
        self.rows = []
        self.header = None
        self.proc = None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["typeperf", *self.paths, "-si", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        time.sleep(1.2)

    def _read(self):
        import csv
        for row in csv.reader(self.proc.stdout):
            if not row:
                continue
            if self.header is None:
                self.header = row
            else:
                self.rows.append(row)

    def stop(self):
        if self.proc is None:
            return {}
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.thread.join(timeout=2)
        self.proc.stdout.close()
        return self.summary()

    def summary(self):
        if not self.header or not self.rows:
            return {"gpu_util_avg": None, "gpu_mem_peak_mb": None,
                    "gpu_samples": 0}
        eng = {}
        mem = []
        for i, name in enumerate(self.header):
            if i == 0:
                continue
            if "GPU Engine" in name:
                m = re.search(r"engtype_(.*?)\)", name)
                eng.setdefault(m.group(1) if m else "?", []).append(i)
            elif "GPU Process Memory" in name:
                mem.append(i)
        utils, mems = [], []
        for row in self.rows:
            try:
                per_type = [sum(float(row[i]) for i in idx)
                            for idx in eng.values()]
                utils.append(max(per_type) if per_type else 0.0)
                mems.append(sum(float(row[i]) for i in mem))
            except (ValueError, IndexError):
                continue
        if not utils:
            return {"gpu_util_avg": None, "gpu_mem_peak_mb": None,
                    "gpu_samples": 0}
        return {
            "gpu_util_avg": round(sum(utils) / len(utils), 1),
            "gpu_util_max": round(max(utils), 1),
            "gpu_mem_peak_mb": round(max(mems) / 1e6, 1) if mems else None,
            "gpu_samples": len(utils),
        }


class Meter:
    """Wall time, process CPU cores, and optional GPU counters for a region."""

    def __init__(self, gpu):
        self.gpu = GpuSampler() if gpu else None

    def __enter__(self):
        if self.gpu:
            self.gpu.start()
        psutil.cpu_percent(None)
        self.c0 = PROC.cpu_times()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self.t0
        self.sys_pct = psutil.cpu_percent(None)
        c1 = PROC.cpu_times()
        cpu = (c1.user - self.c0.user) + (c1.system - self.c0.system)
        self.cores = cpu / self.wall if self.wall > 0 else 0.0
        self.gpu_stats = self.gpu.stop() if self.gpu else {}

    def stats(self):
        d = {"wall_s": round(self.wall, 3),
             "cpu_cores_avg": round(self.cores, 2),
             "system_cpu_pct": self.sys_pct}
        d.update(self.gpu_stats)
        return d


def peak_ram_mb():
    try:
        return round(PROC.memory_info().peak_wset / 1e6, 1)
    except AttributeError:
        return round(PROC.memory_info().rss / 1e6, 1)


def lcg_data(n_batches, batch, seed=0):
    """Learnable token data: next = (5*cur + 3) mod V with 10% noise."""
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.empty(n_batches, batch, SEQ + 1, dtype=torch.long)
    x[..., 0] = torch.randint(0, VOCAB, (n_batches, batch), generator=g)
    noise = torch.rand(n_batches, batch, SEQ + 1, generator=g) < 0.1
    rnd = torch.randint(0, VOCAB, (n_batches, batch, SEQ + 1), generator=g)
    for t in range(1, SEQ + 1):
        nxt = (5 * x[..., t - 1] + 3) % VOCAB
        x[..., t] = torch.where(noise[..., t], rnd[..., t], nxt)
    return x


class ManualAdamW:
    """AdamW with mul_/add_/addcmul_/addcdiv_ only (no lerp)."""

    def __init__(self, params, lr, betas, weight_decay, eps=1e-8):
        import torch
        self.torch = torch
        self.params = list(params)
        self.lr, self.betas, self.wd, self.eps = lr, betas, weight_decay, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        b1, b2 = self.betas
        self.t += 1
        c1 = 1 - b1 ** self.t
        c2 = 1 - b2 ** self.t
        with self.torch.no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                g = p.grad
                if g is None:
                    continue
                p.mul_(1 - self.lr * self.wd)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (v / c2).sqrt().add_(self.eps)
                p.addcdiv_(m, denom, value=-self.lr / c1)


class Backend:
    """Device handle for torch backends."""

    def __init__(self, name):
        import torch
        self.torch = torch
        self.name = name
        self.is_gpu = name in ("directml", "rocm")
        if name == "cpu":
            self.device = torch.device("cpu")
        elif name == "directml":
            import torch_directml
            self.device = torch_directml.device()
            self.device_name = torch_directml.device_name(0)
        elif name == "rocm":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "torch.cuda.is_available() is False; "
                    f"arch list {torch.cuda.get_arch_list()}")
            self.device = torch.device("cuda")
            self.device_name = torch.cuda.get_device_name(0)
        else:
            raise ValueError(name)

    def sync(self, t=None):
        if self.name == "rocm":
            self.torch.cuda.synchronize()
        elif self.name == "directml" and t is not None:
            t.cpu()


def op_smoke(be, optim="adamw"):
    """Run each op class the model needs. Return {op: error or 'ok'}."""
    import torch
    import torch.nn.functional as F
    d = be.device
    res = {}

    def probe(name, fn):
        try:
            fn()
            res[name] = "ok"
        except Exception as e:  # noqa: BLE001
            res[name] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"

    x = torch.randn(4, 8, 16, device=d)
    w = torch.randn(16, 16, device=d, requires_grad=True)
    idx = torch.randint(0, 100, (4, 8), device=d)
    emb = torch.nn.Embedding(100, 16).to(d)

    probe("embedding", lambda: emb(idx).cpu())
    probe("linear_matmul", lambda: (x @ w).cpu())
    probe("batched_matmul_transpose",
          lambda: (x @ x.transpose(-1, -2)).cpu())
    probe("pow_mean_rsqrt",
          lambda: torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6).cpu())
    probe("silu_mul", lambda: (F.silu(x) * x).cpu())
    probe("chunk_view_transpose",
          lambda: x.chunk(2, -1)[0].reshape(4, 8, 2, 4).transpose(1, 2).cpu())
    probe("cat_neg_slice",
          lambda: torch.cat([-x[..., 8:], x[..., :8]], -1).cpu())
    probe("arange_compare_masked_fill_inf", lambda: torch.softmax(
        x[0].masked_fill(torch.arange(16, device=d)[None, :]
                         > torch.arange(8, device=d)[:, None], float("-inf")),
        -1).cpu())
    probe("softmax", lambda: torch.softmax(x, -1).cpu())
    probe("argmax", lambda: x.argmax(-1, keepdim=True).cpu())
    probe("cross_entropy_backward",
          lambda: F.cross_entropy((x.reshape(-1, 16) @ w), idx.reshape(-1) % 16
                                  ).backward())

    def opt():
        p = torch.nn.Parameter(torch.randn(16, 16, device=d))
        cls = ManualAdamW if optim == "manual" else torch.optim.AdamW
        o = cls([p], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
        (p ** 2).sum().backward()
        torch.nn.utils.clip_grad_norm_([p], 1.0)
        o.step()
        p.cpu()
    probe(f"clip_grad_norm_{optim}_step", opt)
    return res


def run_torch(args, be, out):
    import torch
    import torch.nn.functional as F
    from model import Config, Decoder, generate

    torch.manual_seed(0)
    cfg = Config()
    model = Decoder(cfg)
    out["params"] = sum(p.numel() for p in model.parameters())
    d = be.device

    out["op_smoke"] = op_smoke(be, args.optim)
    failed = {k: v for k, v in out["op_smoke"].items() if v != "ok"}
    if failed:
        out["first_failing_op"] = next(iter(failed.items()))

    steps = 20 if args.quick else 200
    warm = 3 if args.quick else 5
    n_gen = 64 if args.quick else 512
    reps = 1 if args.quick else 3
    batch = args.batch

    # ---- train ----
    try:
        model = model.to(d)
        model.train()
        opt_cls = (ManualAdamW if args.optim == "manual"
                   else torch.optim.AdamW)
        opt = opt_cls(model.parameters(), lr=3e-3,
                      betas=(0.9, 0.95), weight_decay=0.1)
        data = lcg_data(steps + warm, batch)

        def step(i):
            b = data[i].to(d)
            logits, _ = model(b[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                                   b[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return loss.detach()

        for i in range(warm):
            last = step(i)
        be.sync(last)
        if be.name == "rocm":
            torch.cuda.reset_peak_memory_stats()
        losses = []
        with Meter(be.is_gpu) as m:
            for i in range(warm, warm + steps):
                losses.append(step(i))
            be.sync(losses[-1])
            lv = torch.stack(losses).float().cpu()
        tok = steps * batch * SEQ
        tr = m.stats()
        tr.update({"steps": steps, "batch": batch, "seq": SEQ,
                   "tokens_per_s": round(tok / m.wall, 1),
                   "loss_first": round(float(lv[0]), 3),
                   "loss_last": round(float(lv[-1]), 3),
                   "loss_finite": bool(torch.isfinite(lv).all())})
        if be.name == "rocm":
            tr["torch_peak_alloc_mb"] = round(
                torch.cuda.max_memory_allocated() / 1e6, 1)
        out["train"] = tr
        log(f"train {tr}")
    except Exception as e:  # noqa: BLE001
        out["train_error"] = f"{type(e).__name__}: {e}"[:600]
        out["train_tb"] = traceback.format_exc()[-1500:]
        out.setdefault("first_failing_op", ("train", out["train_error"][:200]))
        log(f"train failed: {out['train_error']}")

    # ---- infer (batch 1, KV cache) ----
    try:
        model.eval()
        if args.infer_dtype == "fp16":
            model = model.half()
        prompt = torch.randint(0, VOCAB, (1, 1)).to(d)

        def sync(t):
            t.item()

        generate(model, prompt, 16, use_cache=True, sync=sync)
        if be.name == "rocm":
            torch.cuda.reset_peak_memory_stats()
        time.sleep(1.0)
        with Meter(be.is_gpu) as m:
            for _ in range(reps):
                gen = generate(model, prompt, n_gen, use_cache=True,
                               sync=sync)
        inf = m.stats()
        inf.update({"tokens": n_gen * reps, "batch": 1, "reps": reps,
                    "tokens_per_s": round(n_gen * reps / m.wall, 1),
                    "generated_ok": gen.shape[1] == n_gen})
        if be.name == "rocm":
            inf["torch_peak_alloc_mb"] = round(
                torch.cuda.max_memory_allocated() / 1e6, 1)
        out["infer"] = inf
        log(f"infer {inf}")
    except Exception as e:  # noqa: BLE001
        out["infer_error"] = f"{type(e).__name__}: {e}"[:600]
        out["infer_tb"] = traceback.format_exc()[-1500:]
        out.setdefault("first_failing_op", ("infer", out["infer_error"][:200]))
        log(f"infer failed: {out['infer_error']}")


def run_ort(args, out):
    import numpy as np
    import onnxruntime as ort
    import torch
    from model import Config, Decoder

    torch.manual_seed(0)
    cfg = Config()
    model = Decoder(cfg).eval()
    out["params"] = sum(p.numel() for p in model.parameters())
    L, H, D = cfg.n_layers, cfg.n_heads, cfg.hidden // cfg.n_heads
    n_gen = 64 if args.quick else 512
    reps = 1 if args.quick else 3
    torch.set_num_threads(1)

    class Step(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, tok, pk, pv):
            cache = [(pk[i], pv[i]) for i in range(L)]
            logits, nc = self.m(tok, cache)
            return (logits,
                    torch.stack([c[0] for c in nc]),
                    torch.stack([c[1] for c in nc]))

    path = Path(args.onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok = torch.zeros(1, 1, dtype=torch.long)
    pk = torch.zeros(L, 1, H, 3, D)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            Step(model), (tok, pk, pk.clone()), str(path), dynamo=False,
            input_names=["tok", "pk", "pv"],
            output_names=["logits", "nk", "nv"],
            dynamic_axes={"pk": {3: "s"}, "pv": {3: "s"},
                          "nk": {3: "s1"}, "nv": {3: "s1"}},
            opset_version=17)
    out["onnx_mb"] = round(path.stat().st_size / 1e6, 2)
    log(f"exported {path}")

    # Parity check against torch at export time.
    prompt = [7]
    sess_providers = {"ort-dml": ["DmlExecutionProvider"],
                      "ort-cpu": ["CPUExecutionProvider"]}[args.backend]
    so = ort.SessionOptions()
    if args.threads:
        so.intra_op_num_threads = args.threads
    if args.backend == "ort-dml":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(path), so, providers=sess_providers)
    out["ort_providers"] = sess.get_providers()

    def ort_generate(n):
        pk = np.zeros((L, 1, H, 0, D), np.float32)
        pv = np.zeros((L, 1, H, 0, D), np.float32)
        t = np.array([prompt], np.int64)
        toks = []
        for _ in range(n):
            logits, pk, pv = sess.run(None, {"tok": t, "pk": pk, "pv": pv})
            nxt = int(logits[0, -1].argmax())
            toks.append(nxt)
            t = np.array([[nxt]], np.int64)
        return toks

    with torch.no_grad():
        ref = []
        cache = None
        t = torch.tensor([prompt])
        for _ in range(16):
            lg, cache = model(t, cache)
            nxt = int(lg[0, -1].argmax())
            ref.append(nxt)
            t = torch.tensor([[nxt]])
    got = ort_generate(16)
    out["ort_matches_torch_16"] = got == ref
    log(f"parity {got == ref}")

    be_gpu = args.backend == "ort-dml"
    ort_generate(16)
    time.sleep(1.0)
    with Meter(be_gpu) as m:
        for _ in range(reps):
            toks = ort_generate(n_gen)
    inf = m.stats()
    inf.update({"tokens": n_gen * reps, "batch": 1, "reps": reps,
                "tokens_per_s": round(n_gen * reps / m.wall, 1),
                "generated_ok": len(toks) == n_gen})
    out["infer"] = inf
    log(f"infer {inf}")


def versions():
    v = {"python": sys.version.split()[0]}
    for mod in ("torch", "torch_directml", "onnxruntime", "onnx", "numpy",
                "psutil"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            try:
                import importlib.metadata as md
                v[mod] = md.version(mod.replace("_", "-"))
            except Exception:  # noqa: BLE001
                pass
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True,
                    choices=["cpu", "directml", "rocm", "ort-dml", "ort-cpu"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--optim", choices=["adamw", "manual"], default="adamw")
    ap.add_argument("--infer-dtype", choices=["fp32", "fp16"],
                    default="fp32")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--onnx-path", default="results/raw/probe.onnx")
    args = ap.parse_args()

    out = {"backend": args.backend, "tag": args.tag or args.backend,
           "optim": args.optim, "infer_dtype": args.infer_dtype,
           "batch": args.batch,
           "threads": args.threads, "quick": args.quick,
           "started": datetime.now().isoformat(timespec="seconds"),
           "status": "ok"}
    t_start = time.perf_counter()
    out["ambient_cpu_pct"] = psutil.cpu_percent(interval=1.0)
    caught = []
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if args.backend.startswith("ort"):
                run_ort(args, out)
            else:
                import torch
                if args.threads:
                    torch.set_num_threads(args.threads)
                out["torch_threads"] = torch.get_num_threads()
                be = Backend(args.backend)
                out["device_name"] = getattr(be, "device_name", "cpu")
                run_torch(args, be, out)
            caught = list(w)
    except Exception as e:  # noqa: BLE001
        out["status"] = "failed"
        out["error"] = f"{type(e).__name__}: {e}"[:800]
        out["tb"] = traceback.format_exc()[-1800:]
        out.setdefault("first_failing_op",
                       ("setup", out["error"][:200]))
        log(f"failed: {out['error']}")
    if "infer" not in out and "train" not in out:
        out["status"] = "failed"
    elif out.get("train_error") or out.get("infer_error"):
        out["status"] = "partial"
    fallbacks = sorted({m for w in caught
                        for m in re.findall(r"aten::\w+", str(w.message))})
    out["cpu_fallback_ops"] = fallbacks
    out["warnings_sample"] = sorted({str(w.message)[:200]
                                     for w in caught})[:5]
    out["peak_ram_mb"] = peak_ram_mb()
    out["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    out["versions"] = versions()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out.get(k) for k in
                      ("tag", "status", "train", "infer")}, default=str))


if __name__ == "__main__":
    main()
