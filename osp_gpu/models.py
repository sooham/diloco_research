"""Configurable GPU models with deterministic CPU initialization.

Read this file from configuration, to residual/Transformer blocks, to Model,
and finally to the reproducible initialization used by the training runtime::

    config = model_config("lm")
    model = Model(config, worker=0, coverage=0.5)
    model = make_model(config, worker=0, coverage=0.5, seed=7)

The dictionary describes the architecture; worker/coverage select its subnetwork.
Defaults use a tiny six-block model; the small preset uses width 512
and eight attention heads. Width, heads, and MLP expansion can be configured;
depth and context length are configurable too. Dataset preparation is independent
of context length. Fixed-per-run worker assignments select allocated blocks.

Organization is inspired by https://github.com/karpathy/nanoGPT/blob/master/model.py.
Here config is a plain dictionary. We retain the existing parameter names because
they determine initialization, holder membership, and checkpoint tensor keys.
See research/phase2/PROTOCOL.md and research/phase1/OSP_EVIDENCE.md for the
project's forward-masked reconstruction of the supplied OSP manuscripts.
"""

from hashlib import sha256
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .ownership import assignment_for, mlp_dimensions


def model_config(kind="lm", model_size="tiny", **overrides):
    """Return a fresh, validated architecture dictionary.

    LM: byte vocabulary, rotary positions, RMSNorm, four attention heads, SwiGLU.
    Residual: 16 input features, width 32, two output classes, 2x MLP.
    Defaults: six pre-norm residual blocks and a final normalization.

    Example: model_config("lm", n_embd=64, n_head=2, block_size=32).
    n_embd is the residual-stream width; all blocks preserve that width.
    """
    if model_size not in ("tiny", "small"):
        raise ValueError("unknown model size")
    config = {"kind": kind, "n_layer": 6, "layer_norm_eps": 1e-5}
    if kind == "lm":
        width, heads = (128, 4) if model_size == "tiny" else (512, 8)
        config.update(n_embd=width, n_head=heads, head_dim=None, mlp_ratio=4, vocab_size=256, block_size=128,
                      position_encoding="rope", rope_theta=10000.0, norm="rmsnorm", activation="swiglu",
                      linear_bias=False, residual_init="global_depth")
    elif kind == "residual":
        config.update(n_embd=32, mlp_ratio=2, input_dim=16, output_dim=2)
    else:
        raise ValueError("unknown model family")

    unknown = overrides.keys() - config.keys()
    if unknown:
        raise ValueError(f"unknown {kind} model config keys: {sorted(unknown)}")
    config.update(overrides)
    for key, value in config.items():
        if key in ("kind", "layer_norm_eps", "position_encoding", "rope_theta", "norm", "activation",
                   "linear_bias", "residual_init"):
            continue
        if key == "head_dim" and value is None:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if kind == "lm":
        if config["head_dim"] is None and config["n_embd"] % config["n_head"]:
            raise ValueError("n_embd must be divisible by n_head")
        if config["position_encoding"] not in ("rope", "learned"):
            raise ValueError("position_encoding must be rope or learned")
        if config["norm"] not in ("rmsnorm", "layernorm"):
            raise ValueError("norm must be rmsnorm or layernorm")
        if config["activation"] not in ("swiglu", "gelu"):
            raise ValueError("activation must be swiglu or gelu")
        if type(config["linear_bias"]) is not bool:
            raise ValueError("linear_bias must be a boolean")
        if config["residual_init"] not in ("global_depth", "standard"):
            raise ValueError("residual_init must be global_depth or standard")
        theta = config["rope_theta"]
        if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
            raise ValueError("rope_theta must be positive and finite")
        head_dim = config["head_dim"] or config["n_embd"] // config["n_head"]
        if config["position_encoding"] == "rope" and head_dim % 2:
            raise ValueError("RoPE requires an even head_dim")
    eps = config["layer_norm_eps"]
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("layer_norm_eps must be positive and finite")
    return config


def _resolve_config(config, kind=None, default_kind="lm", model_size=None):
    """Normalize the dictionary API and the historical positional/keyword kind."""
    if kind is not None:
        if config is not None:
            raise TypeError("pass config or kind, not both")
        config = kind
    if config is None:
        options = {"kind": default_kind}
    elif isinstance(config, str):
        options = {"kind": config}
    elif isinstance(config, dict):
        options = dict(config)
        options.setdefault("kind", default_kind)
    else:
        raise TypeError("config must be a dictionary or a model-family string")
    if model_size is not None:
        if "model_size" in options and options["model_size"] != model_size:
            raise ValueError("conflicting model_size selections")
        options["model_size"] = model_size
    return model_config(**options)


def parameter_map(model):
    """Unique parameters in global-name order; the tied head is counted once."""
    return dict(sorted(model.named_parameters()))


def _norm(config):
    norm = nn.RMSNorm if config.get("norm") == "rmsnorm" else nn.LayerNorm
    return norm(config["n_embd"], eps=config["layer_norm_eps"])


def _rope_table(config, device):
    """One FP32 table per model. Build the same values for workers and evaluators."""
    if config.get("position_encoding") != "rope":
        return None
    dim = config["head_dim"] or config["n_embd"] // config["n_head"]
    if device.type == "meta":
        return torch.empty((2, config["block_size"], dim // 2), dtype=torch.float32, device=device)
    pairs = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")
    inv_freq = config["rope_theta"] ** (-pairs / dim)
    positions = torch.arange(config["block_size"], dtype=torch.float32, device="cpu")
    angles = torch.outer(positions, inv_freq)
    return torch.stack((angles.cos(), angles.sin())).to(device)


def _rotate(x, cos, sin):
    """Rotate adjacent channel pairs, preserving the attention kernel's input dtype."""
    even, odd = x[..., ::2], x[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def _feed_forward(x, fc1, fc2, activation="gelu"):
    """Pack gate and up into a single GEMM. Both chunks are views."""
    x = fc1(x)
    if activation == "swiglu":
        gate, up = x.chunk(2, dim=-1)
        x = F.silu(gate) * up
    else:
        x = F.gelu(x)
    return fc2(x)


class ResidualBlock(nn.Module):
    """Pre-norm MLP block: x + Linear(GELU(Linear(LayerNorm(x))))."""

    def __init__(self, config=None):
        super().__init__()
        self.config = _resolve_config(config, default_kind="residual")
        if self.config["kind"] != "residual":
            raise ValueError("ResidualBlock requires a residual config")
        width = self.config["n_embd"]
        hidden = self.config["mlp_ratio"] * width

        self.norm = nn.LayerNorm(width, eps=self.config["layer_norm_eps"])
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x):
        residual = _feed_forward(self.norm(x), self.fc1, self.fc2)
        return x + residual


class TransformerBlock(nn.Module):
    """Two pre-norm residual branches: causal self-attention, then an MLP.

    Projections remain directly registered on the block (qkv/proj/fc1/fc2).
    Wrapping them in new parameter-owning modules would rename initialized and
    checkpointed tensors. The attention method and shared feed-forward function
    separate the computations without changing that public tensor layout.
    """

    def __init__(self, config=None, heads=None, *, width=None):
        super().__init__()
        # The GPU module also exports this block. Preserve its earlier
        # TransformerBlock(width, heads) and keyword-width construction.
        if isinstance(config, int):
            if width is not None:
                raise TypeError("width was provided twice")
            width, config = config, None
        if width is not None or heads is not None:
            if config is not None:
                raise TypeError("pass a config dictionary or width/heads, not both")
            dimensions = {}
            if width is not None:
                dimensions["n_embd"] = width
            if heads is not None:
                dimensions["n_head"] = heads
            config = model_config("lm", **dimensions)
        self.config = _resolve_config(config)
        if self.config["kind"] != "lm":
            raise ValueError("TransformerBlock requires an lm config")
        self.n_embd = self.config["n_embd"]
        self.n_head = self.config["n_head"]
        self.width, self.heads = self.n_embd, self.n_head
        self.head_dim = self.config['head_dim'] or self.n_embd // self.n_head
        self.attention_width = self.n_head * self.head_dim
        up, down = mlp_dimensions(self.config)
        bias = self.config["linear_bias"]
        # Keep registration order as well as names for optimizer compatibility.
        self.norm1 = _norm(self.config)
        self.norm2 = _norm(self.config)
        self.qkv = nn.Linear(self.n_embd, 3 * self.attention_width, bias=bias)
        self.proj = nn.Linear(self.attention_width, self.n_embd, bias=bias)
        self.fc1 = nn.Linear(self.n_embd, up, bias=bias)
        self.fc2 = nn.Linear(down, self.n_embd, bias=bias)

    def attention(self, x, rope=None, cache=None):
        """Map normalized (batch, time, width) inputs through causal attention."""
        batch, time, _ = x.shape

        # Pack Q, K, V together, then split into heads. Each resulting tensor
        # has shape (batch, heads, time, head_dim).
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch, time, 3, self.n_head, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.config["position_encoding"] == "rope":
            if rope is None:  # Standalone TransformerBlock, outside Model.
                rope = _rope_table(self.config, x.device)
            offset = 0 if cache is None else cache.length
            cos, sin = rope[:, offset:offset + time].unbind(0)
            q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)

        # During single-token decoding the cache ends at the current position.
        # A rectangular upper-left causal mask would hide all but the first key.
        if cache is not None:
            k, v = cache.append(self, k, v)
        causal = cache is None or cache.length == 0
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
        attended = attended.transpose(1, 2).reshape(batch, time, self.attention_width)
        return self.proj(attended)

    def forward(self, x, rope=None, cache=None):
        x = x + self.attention(self.norm1(x), rope, cache)
        x = x + _feed_forward(self.norm2(x), self.fc1, self.fc2, self.config["activation"])
        return x


class Model(nn.Module):
    """The full model or one worker's physically allocated subnetwork.

    coverage=1 includes every block (R/D or full-model evaluation). With the
    default six-block assignment, coverage 0.5/0.75 keeps endpoints 0/5 and a
    cyclic interior subset. Explicit block_holders can describe any fixed layout.
    Missing blocks are identity maps: no module,
    parameters, or computation is allocated for them. Global block IDs survive.

    Input/output layers are always shared. The LM ties its output weight to the
    token embedding and returns logits at every position. Residual models return
    class logits. Losses, local AdamW, and DiLoCo's infrequent holder reductions
    belong to the training runtime, not the forward pass.

    Model("lm", worker, coverage) and Model(kind="lm", ...) remain supported.
    Model itself uses PyTorch's default initialization; make_model supplies the
    experiment's reproducible initialization shared by all holders.
    """

    def __init__(self, config=None, worker=0, coverage=1.0, model_size=None, *, kind=None,
                 num_workers=4, block_holders=None):
        super().__init__()
        self.config = _resolve_config(config, kind, model_size=model_size)
        self.kind = self.config["kind"]
        self.worker = worker
        self.coverage = coverage
        assignment = None if block_holders is None else {"strategy": "explicit", "block_holders": block_holders}
        holders = assignment_for(self.config["n_layer"], num_workers, coverage, assignment)
        if type(worker) is not int or worker not in range(num_workers):
            raise ValueError("worker must be a valid worker rank")
        self.num_workers, self.block_holders = num_workers, holders
        owned_blocks = [j for j, ranks in enumerate(holders) if worker in ranks]
        width = self.config["n_embd"]

        # Learned positions have parameters. Rotary tables are local derived data.
        if self.kind == "lm":
            self.embedding = nn.Embedding(self.config["vocab_size"], width)
            self.position = (nn.Embedding(self.config["block_size"], width)
                             if self.config["position_encoding"] == "learned" else None)
            self.register_buffer("rope", _rope_table(self.config, self.embedding.weight.device),
                                 persistent=False)
            block_type = TransformerBlock
        else:
            self.stem = nn.Linear(self.config["input_dim"], width)
            block_type = ResidualBlock

        # ModuleDict preserves global IDs; a compact ModuleList would renumber
        # skipped blocks and break holder matching and name-based initialization.
        self.blocks = nn.ModuleDict({str(j): block_type(self.config) for j in owned_blocks})
        self.norm = _norm(self.config)
        if self.kind == "lm":
            self.head = nn.Linear(width, self.config["vocab_size"], bias=False)
            self.tie_weights()
        else:
            self.head = nn.Linear(width, self.config["output_dim"])

    def tie_weights(self):
        """Restore the LM embedding/head alias after allocating or moving storage."""
        if self.kind == "lm":
            self.head.weight = self.embedding.weight

    def materialize(self, device):
        """Allocate a meta model, restore tied weights and rebuild derived buffers."""
        self.to_empty(device=device)
        self.tie_weights()
        if self.kind == "lm":
            self.rope = _rope_table(self.config, self.embedding.weight.device)

    def forward_features(self, x, *, cache=None):
        """Normalized hidden states before the output projection."""
        if self.kind == "lm":
            time = x.shape[1]
            start = 0 if cache is None else cache.length
            if start + time > self.config["block_size"]:
                raise ValueError("sequence length exceeds config['block_size']")
            x = self.embedding(x)
            if self.position is not None:
                x = x + self.position(torch.arange(start, start + time, device=x.device))
            for block in self.blocks.values():
                x = block(x, self.rope, cache)
        else:
            x = self.stem(x)
            for block in self.blocks.values():
                x = block(x)
        return self.norm(x)

    def forward(self, x):
        return self.head(self.forward_features(x))


def make_model(config=None, worker=0, coverage=1.0, seed=0, model_size=None, device="cpu", *, kind=None,
               num_workers=4, block_holders=None):
    """Build on CPU and initialize each unique tensor from (seed, global name).

    Owners must agree even when they skip different earlier blocks. A separate
    generator per name achieves that without consuming the caller's RNG. Norm
    scales are one and biases zero. LM residual projections use the global
    depth by default. Other matrix weights use Normal(0, 0.02).
    """
    # Meta construction creates shapes without allocating/initializing weights.
    with torch.device("meta"):
        model = Model(config, worker, coverage, model_size, kind=kind,
                      num_workers=num_workers, block_holders=block_holders)
    model.materialize("cpu")
    initialize_parameters(model, seed)
    model.to(device)
    model.tie_weights()
    return model


def initialize_parameters(model, seed):
    """Initialize allocated CPU parameters identically for the CPU/GPU factories.

    Call after restoring weight ties, before moving the model to its target
    device. A name-specific CPU generator makes owners agree independently of
    which blocks they hold, and leaves the caller's RNG state untouched.
    """
    # Two residual branches per global Transformer block. Never use len(model.blocks):
    # different holders of the same named tensor can have different local depths.
    residual_std = 0.02
    if model.config.get("residual_init") == "global_depth":
        residual_std /= math.sqrt(2 * model.config["n_layer"])
    with torch.no_grad():
        for name, parameter in parameter_map(model).items():
            if name.endswith("bias"):
                parameter.zero_()
            elif "norm" in name:
                parameter.fill_(1)
            else:
                raw = json.dumps([seed, name], separators=(",", ":")).encode()
                tensor_seed = int.from_bytes(sha256(raw).digest()[:8], "big")
                generator = torch.Generator(device="cpu").manual_seed(tensor_seed)
                std = residual_std if name.endswith((".proj.weight", ".fc2.weight")) else 0.02
                parameter.normal_(0, std, generator=generator)
