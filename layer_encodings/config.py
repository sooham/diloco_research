"""Published settings and explicitly named reconstruction choices.

The paper does NOT specify enough details for an exact reproduction. See the
README's evidence table before interpreting an accuracy or memory measurement.
"""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Config:
    method: str = "ddp"  # ddp, b-sdp, n-sdp, or bb-sdp
    workers: int = 8
    active: int = 8  # p out of 8 blocks, or p/8 of hidden channels
    batch_per_worker: int = 64
    base_epochs: int = 200
    lr: float = 0.2
    min_lr: float = 0.002
    warmup_fraction: float = 0.05
    schedule: str = "cosine"
    # These optimizer values are reconstruction assumptions, NOT Appendix C facts.
    momentum: float = 0.9
    weight_decay: float = 5e-4
    seed: int = 0
    mask_seed: int = 1234
    width: int = 64  # 64, 128, 256, 512; smaller widths are checks only
    budget_rule: str = "coverage"

    def validate(self):
        if self.method not in {"ddp", "b-sdp", "n-sdp", "bb-sdp"}:
            raise ValueError("Unknown method")
        if not 1 <= self.active <= 8 or self.workers < 1:
            raise ValueError("Require 1 <= active <= 8 and workers >= 1")
        if self.method == "ddp" and self.active != 8:
            raise ValueError("DDP must use --active 8")
        if self.workers * self.active < 8 and self.method != "ddp":
            raise ValueError("Too few assignments to cover all components")
        if self.width < 8 or self.width % 8:
            raise ValueError("Width must be a positive multiple of 8")
        if self.method == "n-sdp" and (self.width * self.active // 8) % 2:
            raise ValueError("Active channels must be divisible by the two GN groups")
        if self.batch_per_worker < 1 or self.base_epochs < 1:
            raise ValueError("Batch size and epochs must be positive")
        if not 0 <= self.warmup_fraction < 1 or not 0 <= self.momentum < 1:
            raise ValueError("Invalid warmup or momentum")
        if self.lr <= 0 or not 0 <= self.min_lr <= self.lr or self.weight_decay < 0:
            raise ValueError("Invalid learning rate or weight decay")
        if min(self.seed, self.mask_seed) < 0:
            raise ValueError("Seeds must be nonnegative")
        if self.schedule not in {"cosine", "multistep"}:
            raise ValueError("Unknown schedule")
        if self.budget_rule not in {"coverage", "conv-flops"}:
            raise ValueError("Unknown budget rule")

    def as_dict(self):
        return asdict(self)


def training_steps(config, dataset_size, compute_ratio):
    """Scale a 200-epoch DDP budget, without calling coverage exact FLOPs.

    B/N coverage mode follows the paper's inverse-coverage schedule. Exact
    backward masking still differentiates inputs through frozen convolutions;
    its cost is estimated from executed convolutions, even in coverage mode.
    """
    per_epoch = dataset_size // (config.workers * config.batch_per_worker)
    if not per_epoch:
        raise ValueError("Dataset must contain at least one global batch")
    ratio = config.active / 8
    if config.method == "ddp":
        ratio = 1.0
    elif config.budget_rule == "conv-flops" or config.method == "bb-sdp":
        ratio = compute_ratio
    return math.ceil(config.base_epochs * per_epoch / ratio)


def learning_rate(config, step, total_steps):
    """Iteration-based schedules; step zero is the first optimizer update.

    Warmup starts at peak_lr / warmup_steps (the start value is unspecified in
    v5). The multistep variant uses the CIFAR-100 milestones 30%, 60%, 80%; its
    peak LR and absence of warmup are documented reconstruction choices.
    """
    if config.schedule == "multistep":
        reductions = sum(step >= math.ceil(f * total_steps) for f in (0.3, 0.6, 0.8))
        return config.lr * 0.1 ** reductions
    warmup = int(config.warmup_fraction * total_steps)
    if step < warmup:
        return config.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup - 1)
    progress = min(1.0, max(0.0, progress))
    return config.min_lr + 0.5 * (config.lr - config.min_lr) * (1 + math.cos(math.pi * progress))
