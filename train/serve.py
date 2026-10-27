"""OpenAI-compatible chat server for an E1 checkpoint, for use from Crush.

A chat run answers chat turns. Its name starts with SFT or DISTILL. The prompt
holds every user and assistant message in the chat template, the decode loop
keeps a KV cache, and generation stops at ``<|end|>`` or eos. Runs F and T are
base models with no chat training: they continue the text of the last user
message and stop at eos or a blank line.
"""
import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# backend preloads the system libdrm, so it comes before torch.
import backend as backend_mod
import torch

import chat
import chatformat as cf
import common
from eval import load_run

EOS = 1
TEMP_MIN, TEMP_MAX = 0.05, 1.5
# Top-1 agreement with torch, run F, 2000 val positions:
# gemm f32 1.0000, gemm q8 0.9810, vk f32 1.0000, vk q8 0.9675.
# gemm q8 is the int8 path at M=1 with 128-value activation scales.
# Per-row scales gave 0.9710. The deq path gave 0.9935.
# A format is the default when agreement is 0.98 or more.
DEFAULT_QUANT = {"gemm": "q8", "vk": "f32"}


def load_model(run: str, device: str = "cpu", ckpt: str = "model.pt"):
    """Model and tokenizer of one run. A chat run gets 8200 rows and the chat tokenizer."""
    path = backend_mod.run_path(run, ckpt)
    if not path.exists():
        sys.exit(f"no checkpoint at {path}")
    if common.is_chat_run(run):
        model, tok, _ = chat.load_chat_model(path, device)
        return model, tok
    model, _ = load_run(path, device)
    return model, cf.load_tokenizer(False)


def resolve_quant(backend, quant):
    """The weight format to load: the flag, or the default of the backend."""
    return quant or DEFAULT_QUANT.get(backend, "f32")


def last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if p.get("type") == "text")
        return (c or "").strip()
    return ""


def request_sampling(req, default_temp, default_top_p):
    """Temperature and top-p from a request body, or the server defaults.

    Only these two fields are read from the request. The temperature is clamped
    to ``TEMP_MIN``-``TEMP_MAX``; min-p, the penalty, and its window stay server-side.
    """
    temp = req.get("temperature")
    temp = default_temp if temp is None else min(max(float(temp), TEMP_MIN), TEMP_MAX)
    top_p = req.get("top_p")
    top_p = default_top_p if top_p is None else float(top_p)
    return temp, top_p


class Server:
    def __init__(self, run, model, tok, max_new, temp, top_p, min_p=0.05,
                 rep_penalty=1.1, rep_window=64, seed=None,
                 backend="torch", quant="f32", threads=4):
        torch.set_num_threads(max(1, int(threads)))
        self.run, self.model, self.tok = run, model.eval(), tok
        self.backend = backend
        self.impl = None
        if backend != "torch":
            self.impl = backend_mod.load(run, backend_mod.kind_for(backend, quant), threads,
                                         model=model)
        self.name = f"littlest-{run}"
        self.max_new, self.temp, self.top_p = max_new, temp, top_p
        self.min_p, self.rep_penalty, self.rep_window = min_p, rep_penalty, rep_window
        self.seed = seed
        self.lock = threading.Lock()
        self.last_input_ids = []

    def prompt_ids(self, messages, max_new):
        """Model input. One token stays free, so prompt plus reply fits the context."""
        budget = self.model.cfg.ctx - 1 - max_new
        if common.is_chat_run(self.run):
            return cf.truncate_prompt(self.tok, messages, budget)
        ids = cf.encode(self.tok, last_user_text(messages))
        return ids[-budget:] if budget > 0 else []

    def generate(self, messages, max_new, temp=None, top_p=None):
        """Yield text pieces. Decode the full tail so byte-split UTF-8 joins."""
        temp = self.temp if temp is None else temp
        top_p = self.top_p if top_p is None else top_p
        ids = self.prompt_ids(messages, max_new)
        self.last_input_ids = list(ids)
        if not ids:
            return
        stop = (cf.END_ID, EOS) if common.is_chat_run(self.run) else (EOS,)
        seed = time.time_ns() % 2**31 if self.seed is None else self.seed
        gen = torch.Generator().manual_seed(seed)
        out, sent = [], ""
        with self.lock:
            if self.impl is None:
                stream = chat.generate(self.model, ids, max_new, temp, top_p, gen, stop,
                                       min_p=self.min_p, rep_penalty=self.rep_penalty,
                                       rep_window=self.rep_window)
            else:
                stream = self._generate_kernel(ids, max_new, temp, top_p, stop, seed)
            for t in stream:
                out.append(t)
                text = self.tok.decode(out)
                if text.endswith("\ufffd"):
                    continue
                if not common.is_chat_run(self.run) and "\n\n" in text:
                    text = text[:text.index("\n\n")]
                    if text[len(sent):]:
                        yield text[len(sent):]
                    return
                yield text[len(sent):]
                sent = text

    def _generate_kernel(self, ids, max_new, temp, top_p, stop, seed):
        """One token id at a time from a little_gemm backend, same sampler.

        The kernel backend holds its own KV cache, so the loop is the same shape
        as ``chat.generate``: prefill once, then one ``step`` per token.
        """
        gen = torch.Generator().manual_seed(seed)
        return chat.generate_backend(self.impl, self.model.cfg.ctx, ids, max_new,
                                     temp, top_p, gen, stop,
                                     min_p=self.min_p, rep_penalty=self.rep_penalty,
                                     rep_window=self.rep_window)


def make_handler(srv):
    class H(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            print("[serve]", format % a, flush=True)

        def send_json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                return self.send_json(200, {"object": "list", "data": [
                    {"id": srv.name, "object": "model", "owned_by": "little"}]})
            self.send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self.send_json(404, {"error": {"message": "not found"}})
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            max_new = min(int(req.get("max_tokens") or srv.max_new), srv.max_new)
            temp, top_p = request_sampling(req, srv.temp, srv.top_p)
            messages = req.get("messages") or []
            cid, now = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())
            base = {"id": cid, "created": now, "model": srv.name}
            if not req.get("stream"):
                text = "".join(srv.generate(messages, max_new, temp, top_p))
                return self.send_json(200, {**base, "object": "chat.completion", "choices": [
                    {"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(delta, finish=None, usage=None):
                chunk = {**base, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage:
                    chunk["usage"] = usage
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.flush()

            emit({"role": "assistant", "content": ""})
            for piece in srv.generate(messages, max_new, temp, top_p):
                emit({"content": piece})
            emit({}, "stop", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
    return H


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="F")
    ap.add_argument("--ckpt", default="model.pt",
                    help="checkpoint file inside the run directory")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--rep-penalty", type=float, default=1.1)
    ap.add_argument("--rep-window", type=int, default=64)
    ap.add_argument("--backend", default="gemm", choices=["torch", "gemm", "vk"],
                    help="torch decoding, numpy plus little_gemm on the CPU, "
                         "or numpy plus little_vk on the GPU")
    ap.add_argument("--quant", default=None, choices=["f32", "q8", "t2"],
                    help="weight format for --backend gemm and vk; "
                         "default q8 for gemm and f32 for vk")
    ap.add_argument("--threads", type=int, default=4,
                    help="threads for torch and gemm; the vk backend ignores it")
    return ap


def main():
    a = build_parser().parse_args()
    model, tok = load_model(a.run, ckpt=a.ckpt)
    quant = resolve_quant(a.backend, a.quant)
    srv = Server(a.run, model, tok, a.max_new, a.temp, a.top_p, min_p=a.min_p,
                 rep_penalty=a.rep_penalty, rep_window=a.rep_window,
                 backend=a.backend, quant=quant, threads=a.threads)
    print(f"[serve] {srv.name} on http://127.0.0.1:{a.port}/v1 "
          f"backend={a.backend} quant={quant}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(srv)).serve_forever()


if __name__ == "__main__":
    main()
