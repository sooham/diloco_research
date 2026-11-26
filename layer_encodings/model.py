"""ResNet-18 with two-group GroupNorm and physically compact subnetworks.

The CIFAR stem (3x3, stride 1, no max pool), projection treatment and internal
channel masking are explicit reconstruction choices; v5 does not resolve them.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .masks import encoding_for


class BasicBlock(nn.Module):
    def __init__(self, inputs, outputs, stride=1, hidden=None, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            hidden = outputs if hidden is None else hidden
            self.conv1 = nn.Conv2d(inputs, hidden, 3, stride, 1, bias=False)
            self.norm1 = nn.GroupNorm(2, hidden)
            self.conv2 = nn.Conv2d(hidden, outputs, 3, 1, 1, bias=False)
            self.norm2 = nn.GroupNorm(2, outputs)
        # Stage transitions cannot be replaced by an identity: their shapes
        # differ. Keep the projection on every worker, including skipped blocks.
        self.shortcut = nn.Identity() if inputs == outputs and stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.GroupNorm(2, outputs)
        )

    def forward(self, x):
        skip = self.shortcut(x)
        if not self.enabled:
            return F.relu(skip)
        residual = F.relu(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        return F.relu(skip + residual)


class ResNet18(nn.Module):
    def __init__(self, width=64, enabled=None, hidden=None):
        super().__init__()
        enabled = [True] * 8 if enabled is None else enabled
        hidden = [width * 2 ** (b // 2) for b in range(8)] if hidden is None else hidden
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, padding=1, bias=False), nn.GroupNorm(2, width))
        self.blocks = nn.ModuleList()
        inputs = width
        for block in range(8):
            outputs = width * 2 ** (block // 2)
            stride = 2 if block in (2, 4, 6) else 1
            self.blocks.append(BasicBlock(inputs, outputs, stride, hidden[block], enabled[block]))
            inputs = outputs
        self.head = nn.Linear(inputs, 100)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = F.relu(self.stem(x))
        for block in self.blocks:
            x = block(x)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


def initial_state(config):
    """One deterministic global initialization, shared across all holders.

    Rescale conv1 fan-out for the compact N-SDP hidden dimension. Scaling is
    identical on every holder, so overlapping coordinates start equal.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = ResNet18(config.width)
    if config.method == "n-sdp":
        with torch.no_grad():
            for block in model.blocks:
                block.conv1.weight.mul_(math.sqrt(8 / config.active))
    return model.state_dict()


def make_worker(config, plan, rank, state):
    backward = config.method == "bb-sdp"
    enabled = [True] * 8 if backward else plan.blocks[rank]
    hidden = [len(ids) for ids in plan.channels[rank]]
    model = ResNet18(config.width, enabled, hidden)
    encodings = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            encoding = encoding_for(name, state[name].shape, config, plan, rank)
            if encoding is None:
                # Exact backward masking: freeze the unowned parameter but
                # RETAIN its input Jacobian. no_grad()/detach() here would bias
                # gradients of earlier owned blocks. Refresh weights each step.
                if not backward:
                    raise AssertionError(f"Unexpected unowned resident parameter {name}")
                parameter.copy_(state[name])
                parameter.requires_grad_(False)
            else:
                parameter.copy_(encoding.take(state[name]))
                encodings[name] = encoding
    return model, encodings


def estimate_conv_flops(model):
    """Per-example forward/training FLOPs, with 1 MAC = 2 FLOPs.

    Trainable convolutions/linear layers cost ~3 forwards; frozen layers ~2
    because exact input gradients still run. GN, activations, loss, optimizer,
    memory transfers and communications are excluded. This is an estimate.
    """
    forward, training = 0, 0

    def count(module, inputs, output):
        nonlocal forward, training
        if isinstance(module, nn.Conv2d):
            ops = 2 * output.numel() * module.in_channels * math.prod(module.kernel_size) // module.groups
        else:
            ops = 2 * output.numel() * module.in_features
        forward += ops
        training += ops * (3 if module.weight.requires_grad else 2)

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, 32, 32, device=next(model.parameters()).device))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return {"forward": forward, "training": training}
