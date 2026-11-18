"""Train the dense decoder with the device-resident step of little_vk.

``--matmul vkstep`` in ``train.py`` uses this module. The loss, the gradients, the
clip and AdamW run on the Vulkan device (``little_vk.trainstep`` and
``little_vk.adamw``) and torch is not in the step. Torch keeps the data, the
evaluation, the logs and the checkpoints, so the torch model holds the weights
only after ``sync_to``.

One optimizer step takes ``batch // micro`` device passes of ``micro``
sequences each. With one pass the device step reads its gradients directly.
With more, ``DeviceAdamW`` adds the mean of the pass gradients on the device
and the step reads that sum, as the torch loop of ``train.py`` does.

``opt_state`` and ``load_opt_state`` move the AdamW moments and the step count
to and from torch tensors, so a checkpoint can resume the run. The state has
``kind`` ``"vkstep"``. The moments of the torch paths are another kind.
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


STATE_KIND = "vkstep"


def _is_count(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 1


class VkStepTrainer:
    """One optimizer step per call, on the device, from the initial weights of ``model``.

    The decay groups are those of ``Decoder.param_groups``: matrices and the
    embedding decay, the norm gains do not. ``micro`` is the sequences per
    device pass and defaults to ``batch``. It must divide ``batch``.
    """

    def __init__(self, model, weight_decay: float, batch: int, seq: int,
                 betas=(0.9, 0.95), eps: float = 1e-8, attn: str = "auto", micro: int | None = None):
        dims = dims_of(model.cfg)
        bad = {n: p.dtype for n, p in model.named_parameters()
               if p.dtype != torch.float32 or p.device.type != "cpu"}
        if bad:
            raise ValueError(f"{DENSE_ONLY} on the host in float32; got {bad}")
        micro = batch if micro is None else micro
        if not (_is_count(batch) and _is_count(micro) and batch % micro == 0):
            raise ValueError(f"micro={micro!r} must be a positive integer that divides batch={batch!r}")
        self.batch, self.micro, self.seq, self.passes = batch, micro, seq, batch // micro
        vk = vk_autograd._load_little_vk()
        from little_vk.adamw import DeviceAdamW
        from little_vk.trainstep import TrainStep
        try:
            self.ctx = vk.Ctx()
        except vk.VkError as exc:
            raise RuntimeError(f"no usable Vulkan device: {exc}") from exc
        try:
            self.step = TrainStep(self.ctx, dims, micro, seq, attn=attn)
            self.adamw = DeviceAdamW(self.step, weight_decay, betas, eps, accumulate=self.passes > 1)
            self.step.set_params(_params_of(model))
        except Exception:
            self.ctx.close()
            raise

    def train_step(self, tokens: np.ndarray, lr: float, clip: float):
        """Loss, clip and AdamW for one batch of int tokens [batch, seq + 1].

        The batch runs as ``batch // micro`` passes. The gradient is the mean of the pass
        gradients and the loss is the mean of the pass losses. Returns that loss and the
        gradient norm before the clip. Raises FloatingPointError, with the parameters
        unchanged, when the norm is not finite. Any error leaves no gradient accumulated.
        """
        tokens = np.asarray(tokens)
        if tokens.shape != (self.batch, self.seq + 1):
            raise ValueError(f"tokens must have shape {(self.batch, self.seq + 1)}, got {tokens.shape}")
        if self.passes == 1:
            loss = self.step.loss(tokens)
            return loss, self.adamw.step(lr, clip)
        total = 0.0
        try:
            for i in range(self.passes):
                total += self.step.loss(tokens[i * self.micro:(i + 1) * self.micro])
                self.adamw.accumulate_grads(1.0 / self.passes)
            return total / self.passes, self.adamw.step(lr, clip)
        except BaseException:
            self.adamw.clear_accumulated()
            raise

    def opt_state(self) -> dict:
        """The AdamW step count and moments as ``{"kind": "vkstep", "t", "m", "v"}`` with torch tensors."""
        sd = self.adamw.state_dict()
        return {"kind": STATE_KIND, "t": sd["t"],
                **{k: {n: torch.from_numpy(a) for n, a in sd[k].items()} for k in ("m", "v")}}

    def load_opt_state(self, state: dict) -> None:
        """Set the moments and the step count from ``opt_state()``.

        Raises ValueError, with nothing changed, for a state of another kind or a bad one.
        """
        if not isinstance(state, dict) or state.get("kind") != STATE_KIND:
            kind = state.get("kind") if isinstance(state, dict) else type(state).__name__
            raise ValueError(f"the optimizer state is of kind {kind!r}, not {STATE_KIND!r}")

        def arrays(moments):
            if not isinstance(moments, dict):
                return moments
            return {n: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
                    for n, x in moments.items()}

        self.adamw.load_state_dict({"t": state.get("t"), "m": arrays(state.get("m")),
                                    "v": arrays(state.get("v"))})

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
