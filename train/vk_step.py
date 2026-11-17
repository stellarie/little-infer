"""Train the dense decoder with the device-resident step of little_vk.

``--matmul vkstep`` in ``train.py`` uses this module. The loss, the gradients, the
clip and AdamW run on the Vulkan device (``little_vk.trainstep`` and
``little_vk.adamw``) and torch is not in the step. Torch keeps the data, the
evaluation, the logs and the checkpoints, so the torch model holds the weights
only after ``sync_to``.

The device step takes the whole batch in one pass. It has no gradient
accumulation, and it has no moment export, so a run cannot resume.
"""
import numpy as np
import torch

import vk_autograd
from model import Config

DENSE_ONLY = "the vkstep path trains the dense fp32 decoder"


def check_config(cfg: Config) -> None:
    """Raise ValueError for a config the device step does not support."""
    if cfg.ternary:
        raise ValueError(f"{DENSE_ONLY}; ternary training stays on --matmul torch")
    if cfg.moe_experts > 0:
        raise ValueError(f"{DENSE_ONLY}; MoE training needs --matmul gemm or torch")
    if cfg.n_kv_heads != 1:
        raise ValueError(f"{DENSE_ONLY} with one KV head, not n_kv_heads={cfg.n_kv_heads}")


def dims_of(cfg: Config):
    """The ``little_vk.trainstep.Dims`` of a supported config."""
    check_config(cfg)
    vk_autograd._load_little_vk()
    from little_vk.trainstep import Dims
    return Dims(vocab_size=cfg.vocab_size, hidden=cfg.hidden, n_layers=cfg.n_layers,
                n_heads=cfg.n_heads, ffn=cfg.ffn, ctx=cfg.ctx, rope_theta=cfg.rope_theta,
                eps=cfg.eps)


def _params_of(model) -> dict:
    return {name: p.detach().cpu().numpy() for name, p in model.state_dict().items()}


class VkStepTrainer:
    """One optimizer step per call, on the device, from the initial weights of ``model``.

    The decay groups are those of ``Decoder.param_groups``: matrices and the
    embedding decay, the norm gains do not.
    """

    def __init__(self, model, weight_decay: float, batch: int, seq: int,
                 betas=(0.9, 0.95), eps: float = 1e-8, attn: str = "auto"):
        dims = dims_of(model.cfg)
        bad = {n: p.dtype for n, p in model.named_parameters()
               if p.dtype != torch.float32 or p.device.type != "cpu"}
        if bad:
            raise ValueError(f"{DENSE_ONLY} on the host in float32; got {bad}")
        vk = vk_autograd._load_little_vk()
        from little_vk.adamw import DeviceAdamW
        from little_vk.trainstep import TrainStep
        try:
            self.ctx = vk.Ctx()
        except vk.VkError as exc:
            raise RuntimeError(f"no usable Vulkan device: {exc}") from exc
        try:
            self.step = TrainStep(self.ctx, dims, batch, seq, attn=attn)
            self.adamw = DeviceAdamW(self.step, weight_decay, betas, eps)
            self.step.set_params(_params_of(model))
        except Exception:
            self.ctx.close()
            raise

    def train_step(self, tokens: np.ndarray, lr: float, clip: float):
        """Loss, clip and AdamW for one batch of int tokens [batch, seq + 1].

        Returns the mean cross-entropy and the gradient norm before the clip.
        Raises FloatingPointError, with the parameters unchanged, when the norm is not finite.
        """
        loss = self.step.loss(tokens)
        return loss, self.adamw.step(lr, clip)

    def sync_to(self, model) -> None:
        """Copy the device parameters into the torch parameters of ``model``."""
        state = model.state_dict()
        params = self.step.get_params()
        if state.keys() != params.keys():
            raise ValueError("the model and the device step have different parameters")
        with torch.no_grad():
            for name, value in params.items():
                state[name].copy_(torch.from_numpy(value))

    def close(self) -> None:
        self.ctx.close()
