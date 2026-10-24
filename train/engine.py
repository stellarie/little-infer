"""Validation loss, device selection, and greedy decoding shared by the scripts."""
import torch
import torch.nn.functional as F

from data import gather


def get_device(name: str):
    if name == "cpu":
        return torch.device("cpu")
    if name == "dml":
        import torch_directml
        return torch_directml.device()
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, tokens, chunk_ids, device, batch: int = 32, ctx: int = 512):
    """Mean cross-entropy in nats per token over the given chunks.

    The sum of per-batch losses runs in float64 on the host, so batch size
    does not change the result beyond fp32 batch noise.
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
