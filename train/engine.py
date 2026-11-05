"""Validation loss, device selection, and greedy decoding shared by the scripts."""
import os
import sys

# Navi 23 (gfx1032) runs the gfx1030 kernels. HIP reads this once, at the
# first GPU query. Even a CPU backward() makes that query through autograd,
# so the variable is set at import, before any tensor work.
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data import gather  # noqa: E402


def get_device(name: str):
    """Map a --device name to a torch device.

    ``gpu`` is the ROCm device on Linux and the DirectML device on Windows.
    """
    if name == "cpu":
        return torch.device("cpu")
    if name == "gpu":
        if sys.platform == "win32":
            return _gpu_device_win32()
        return _gpu_device_linux()
    raise ValueError(name)


def _gpu_device_linux():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "--device gpu needs a visible ROCm GPU, but "
            "torch.cuda.is_available() is False. Use --device cpu.")
    return torch.device("cuda")


def _gpu_device_win32():
    try:
        import torch_directml
    except ImportError as exc:
        raise RuntimeError(
            "--device gpu on win32 needs the torch-directml package. "
            "Run uv sync --project train, or use --device cpu.") from exc
    if torch_directml.device_count() < 1:
        raise RuntimeError(
            "--device gpu found no DirectML device on win32. Use --device cpu.")
    return torch_directml.device()


@torch.no_grad()
def evaluate(model, tokens, chunk_ids, device, batch: int = 32, ctx: int = 512,
             moe_counts=None):
    """Mean cross-entropy in nats per token over the given chunks.

    The sum of per-batch losses runs in float64 on the host, so batch size
    does not change the result beyond fp32 batch noise. An MoE model adds its
    per-layer expert counts over all batches to the list ``moe_counts``.
    """
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(chunk_ids), batch):
        b = gather(tokens, chunk_ids[i:i + batch], ctx).to(device)
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               b[:, 1:].reshape(-1), reduction="sum")
        total += float(loss.cpu())
        count += b[:, 1:].numel()
        if moe_counts is not None and getattr(model, "moe_counts", None):
            if not moe_counts:
                moe_counts.extend(c.clone() for c in model.moe_counts)
            else:
                for acc, c in zip(moe_counts, model.moe_counts):
                    acc += c
    model.train(was_training)
    return total / count


@torch.no_grad()
def greedy(model, prompt_ids, n_new, device, eos_id=1):
    """Greedy decode without a cache. Stops at eos or at the context limit."""
    model.eval()
    ids = list(prompt_ids)
    ctx = model.cfg.ctx
    for _ in range(n_new):
        x = torch.tensor([ids[-ctx:]], dtype=torch.long, device=device)
        nxt = int(model(x)[0, -1].argmax().cpu())
        if nxt == eos_id:
            break
        ids.append(nxt)
    return ids
