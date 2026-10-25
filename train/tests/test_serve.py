import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

# serve loads backend first, which preloads the libdrm that Vulkan needs. torch follows.
import serve
import torch

import chatformat as fmt
from model import Config, Decoder

TINY = dict(vocab_size=fmt.CHAT_VOCAB, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1,
            ffn=128, ctx=512)
THREE_TURNS = [
    {"role": "system", "content": "This row must be ignored."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello"},
    {"role": "user", "content": "What is your name?"},
    {"role": "assistant", "content": "I am nano."},
    {"role": "user", "content": "How are you?"},
]


@pytest.fixture(scope="module")
def live_server():
    torch.manual_seed(0)
    model = Decoder(Config(**TINY)).eval()
    srv = serve.Server("SFT", model, fmt.load_tokenizer(True), max_new=8, temp=0.8, top_p=0.9)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(srv))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield srv, httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def post(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    body = json.dumps(payload).encode()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, resp.getheader("Content-Type"), data


def test_three_turn_conversation_reaches_the_model_in_the_template(live_server):
    srv, port = live_server
    status, ctype, data = post(port, {"model": "littlest-SFT", "messages": THREE_TURNS,
                                      "max_tokens": 8})
    assert status == 200 and ctype == "application/json"
    payload = json.loads(data)
    assert payload["model"] == "littlest-SFT"
    assert payload["choices"][0]["message"]["role"] == "assistant"
    assert payload["choices"][0]["finish_reason"] == "stop"

    assert fmt.decode(srv.tok, srv.last_input_ids) == (
        "<|user|>Hi<|end|><|assistant|>Hello<|end|>"
        "<|user|>What is your name?<|end|><|assistant|>I am nano.<|end|>"
        "<|user|>How are you?<|end|><|assistant|>")
    assert "This row must be ignored." not in fmt.decode(srv.tok, srv.last_input_ids)


def test_stream_keeps_the_sse_format(live_server):
    _, port = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    body = json.dumps({"model": "littlest-SFT", "messages": THREE_TURNS,
                       "max_tokens": 8, "stream": True}).encode()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream"
    raw = resp.read().decode()
    conn.close()
    lines = [ln[len("data: "):] for ln in raw.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(ln) for ln in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["object"] == "chat.completion.chunk"


def test_models_endpoint_names_the_run(live_server):
    _, port = live_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("GET", "/v1/models")
    payload = json.loads(conn.getresponse().read())
    conn.close()
    assert payload["data"][0]["id"] == "littlest-SFT"


def test_prompt_reserves_room_for_the_reply(live_server):
    srv, _ = live_server
    ids = srv.prompt_ids(THREE_TURNS, max_new=100)
    assert len(ids) <= srv.model.cfg.ctx - 1 - 100


def test_runs_f_and_t_still_continue_the_last_user_message():
    torch.manual_seed(0)
    base = Decoder(Config(**{**TINY, "vocab_size": 8192})).eval()
    srv = serve.Server("F", base, fmt.load_tokenizer(False), max_new=8, temp=0.8, top_p=0.9)
    ids = srv.prompt_ids(THREE_TURNS, max_new=8)
    assert fmt.decode(srv.tok, ids) == "How are you?"
    assert all(i < 8192 for i in ids)


def test_empty_messages_generate_nothing(live_server):
    srv, port = live_server
    status, _, data = post(port, {"messages": [{"role": "system", "content": "x"}]})
    assert status == 200 and json.loads(data)["choices"][0]["message"]["content"] == ""


def test_sampling_cli_defaults_and_flags():
    a = serve.build_parser().parse_args([])
    assert (a.temp, a.top_p, a.min_p) == (0.7, 0.9, 0.05)
    assert (a.rep_penalty, a.rep_window) == (1.1, 64)
    b = serve.build_parser().parse_args(
        ["--temp", "0.5", "--top-p", "0.8", "--min-p", "0.1",
         "--rep-penalty", "1.15", "--rep-window", "32"])
    assert (b.temp, b.top_p, b.min_p, b.rep_penalty, b.rep_window) == (0.5, 0.8, 0.1, 1.15, 32)


def test_request_sampling_clamps_temperature_and_ignores_other_fields():
    assert serve.request_sampling({"temperature": 3.0}, 0.5, 0.9) == (1.5, 0.9)
    assert serve.request_sampling({"temperature": 0.0, "top_p": 0.7}, 0.5, 0.9) == (0.05, 0.7)
    assert serve.request_sampling({}, 0.5, 0.9) == (0.5, 0.9)
    assert serve.request_sampling({"min_p": 0.9, "rep_penalty": 9.0}, 0.5, 0.9) == (0.5, 0.9)


def test_live_server_uses_the_new_sampling_defaults(live_server):
    srv, _ = live_server
    assert (srv.min_p, srv.rep_penalty, srv.rep_window) == (0.05, 1.1, 64)


def test_live_server_forwards_the_sampling_settings(live_server, monkeypatch):
    srv, _ = live_server
    seen = {}

    def fake(model, ids, n_new, temp, top_p, gen, stop, **kw):
        seen.update(temp=temp, top_p=top_p, **kw)
        return iter(())

    monkeypatch.setattr(serve.chat, "generate", fake)
    assert "".join(srv.generate([{"role": "user", "content": "Hi"}], 8)) == ""
    assert seen == {"temp": 0.8, "top_p": 0.9, "min_p": 0.05,
                    "rep_penalty": 1.1, "rep_window": 64}


def test_post_passes_the_clamped_request_sampling(live_server, monkeypatch):
    srv, port = live_server
    seen = {}

    def fake_generate(messages, max_new, temp=None, top_p=None):
        seen["args"] = (max_new, temp, top_p)
        return iter(["ok"])

    monkeypatch.setattr(srv, "generate", fake_generate)
    status, _, data = post(port, {"messages": [{"role": "user", "content": "Hi"}],
                                  "max_tokens": 5, "temperature": 9.0, "top_p": 0.6,
                                  "min_p": 0.9})
    assert status == 200
    assert json.loads(data)["choices"][0]["message"]["content"] == "ok"
    assert seen["args"] == (5, 1.5, 0.6)


def test_backend_flag_defaults_to_gemm_and_accepts_vk():
    assert serve.build_parser().parse_args([]).backend == "gemm"
    for name in ("torch", "gemm", "vk"):
        assert serve.build_parser().parse_args(["--backend", name]).backend == name
    with pytest.raises(SystemExit):
        serve.build_parser().parse_args(["--backend", "cuda"])


def test_default_quant_is_the_format_that_kept_agreement():
    assert serve.resolve_quant("gemm", None) == "q8"
    assert serve.resolve_quant("vk", None) == "f32"
    assert serve.resolve_quant("gemm", "f32") == "f32"
    assert serve.resolve_quant("vk", "t2") == "t2"


@pytest.mark.parametrize("backend,quant,kind", [
    ("gemm", "q8", "q8"), ("vk", "f32", "vk"), ("vk", "q8", "vk-q8"), ("vk", "t2", "vk-t2")])
def test_server_asks_the_loader_for_the_matching_kind(monkeypatch, backend, quant, kind):
    seen = {}

    def fake_load(run, kind, threads, model=None):
        seen.update(run=run, kind=kind)
        return object()

    monkeypatch.setattr(serve.backend_mod, "load", fake_load)
    torch.manual_seed(0)
    model = Decoder(Config(**TINY)).eval()
    serve.Server("SFT", model, fmt.load_tokenizer(True), max_new=8, temp=0.8, top_p=0.9,
                 backend=backend, quant=quant)
    assert seen == {"run": "SFT", "kind": kind}


def vk_or_skip():
    backend = serve.backend_mod
    try:
        lv = backend._load_little_vk()
    except ModuleNotFoundError as e:
        pytest.skip(f"little_vk is not importable: {e}")
    try:
        lv.Ctx().close()
    except lv.VkError as e:
        pytest.skip(f"no usable Vulkan device: {e} (torch before backend also causes this)")


@pytest.mark.parametrize("name", ["gemm", "vk"])
def test_kernel_backend_replies_like_torch_for_the_same_seed(name):
    """The server reply, not only the logits, must survive the backend swap."""
    if name == "vk":
        vk_or_skip()
    torch.manual_seed(0)
    model = Decoder(Config(**TINY)).eval()
    tok = fmt.load_tokenizer(True)
    msgs = [{"role": "user", "content": "Hi there"}]
    ref = serve.Server("SFT", model, tok, max_new=12, temp=0.8, top_p=0.9, seed=3)
    srv = serve.Server("SFT", model, tok, max_new=12, temp=0.8, top_p=0.9, seed=3,
                       backend=name, quant="f32")
    try:
        want = "".join(ref.generate(msgs, 12))
        got = "".join(srv.generate(msgs, 12))
    finally:
        if hasattr(srv.impl, "close"):
            srv.impl.close()
    assert want and got == want
