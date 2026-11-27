"""Fixed worker/component assignments and compact-to-global tensor mappings."""

from dataclasses import dataclass
import math
import torch


def balanced_mask(workers, components, active, seed):
    """Weighted sampling from Algorithm 1, followed by a disclosed swap repair.

    The printed repair selects underfull rows, but every row is already full.
    Swapping an overrepresented column for an underrepresented one preserves
    row budgets. We balance to floor/ceil(n*p/m), not ceil for every column.
    """
    if not 0 < active <= components or workers * active < components:
        raise ValueError("Mask must cover every component with nonempty workers")
    rng = torch.Generator().manual_seed(seed)
    mask = torch.zeros(workers, components, dtype=torch.bool)
    counts = torch.zeros(components, dtype=torch.int64)
    target = math.ceil(workers * active / components)
    for row in range(workers):
        weights = (target - counts).float().clamp_min(1e-6)
        selected = torch.multinomial(weights, active, replacement=False, generator=rng)
        mask[row, selected] = True
        counts[selected] += 1
    while int(counts.max() - counts.min()) > 1:
        high, low = int(counts.argmax()), int(counts.argmin())
        candidates = torch.where(mask[:, high] & ~mask[:, low])[0]
        row = int(candidates[torch.randint(len(candidates), (1,), generator=rng)])
        mask[row, high], mask[row, low] = False, True
        counts[high] -= 1
        counts[low] += 1
    assert torch.all(mask.sum(1) == active) and torch.all(mask.sum(0) > 0)
    return mask


@dataclass
class Plan:
    blocks: list[list[bool]]
    # channels[rank][block] contains global hidden-channel indices.
    channels: list[list[list[int]]]

    def as_dict(self):
        return {"blocks": self.blocks, "channels": self.channels}


def make_plan(config):
    config.validate()
    n = config.workers
    blocks = torch.ones(n, 8, dtype=torch.bool)
    if config.method in {"b-sdp", "bb-sdp"}:
        blocks = balanced_mask(n, 8, config.active, config.mask_seed)
    channels = [[] for _ in range(n)]
    for block in range(8):
        width = config.width * 2 ** (block // 2)
        if config.method == "n-sdp":
            # Preserve the two global GN groups in every compact subnetwork.
            # Only the INTERNAL channels of the residual branch are pruned;
            # residual outputs retain the same shape on all workers.
            half = width // 2
            keep = width * config.active // 16
            first = balanced_mask(n, half, keep, config.mask_seed + 2 * block + 1)
            second = balanced_mask(n, half, keep, config.mask_seed + 2 * block + 2)
            mask = torch.cat((first, second), dim=1)
        else:
            mask = torch.ones(n, width, dtype=torch.bool)
        for rank in range(n):
            channels[rank].append(torch.where(mask[rank])[0].tolist())
    return Plan(blocks.tolist(), channels)


@dataclass(frozen=True)
class Encoding:
    """A local parameter is either full-sized or selects one global axis."""
    shape: tuple
    axis: int | None = None
    indices: tuple | None = None

    def on(self, device):
        """Cache the fixed index map once on the parameter device."""
        ids = None if self.axis is None else torch.tensor(self.indices, device=device, dtype=torch.long)
        return ResidentEncoding(self.shape, self.axis, ids)

    def take(self, tensor):
        if self.axis is None:
            return tensor
        ids = torch.tensor(self.indices, device=tensor.device, dtype=torch.long)
        return tensor.index_select(self.axis, ids)

    def add(self, destination, local):
        if self.axis is None:
            destination.add_(local)
        else:
            ids = torch.tensor(self.indices, device=destination.device, dtype=torch.long)
            destination.index_add_(self.axis, ids, local.to(destination.device))


@dataclass(frozen=True)
class ResidentEncoding:
    """A fixed mapping whose index tensor already lives beside the parameters."""
    shape: tuple
    axis: int | None
    indices: torch.Tensor | None

    def take(self, tensor):
        return tensor if self.axis is None else tensor.index_select(self.axis, self.indices)

    def add(self, destination, local):
        if self.axis is None:
            destination.add_(local)
        else:
            destination.index_add_(self.axis, self.indices, local)


def encoding_for(name, shape, config, plan, rank):
    """Return None when this worker does not train a global parameter."""
    if name.startswith("blocks."):
        _, block_str, part, *_ = name.split(".")
        block = int(block_str)
        if part in {"conv1", "norm1", "conv2", "norm2"}:
            if not plan.blocks[rank][block]:
                return None
            if config.method == "n-sdp" and part in {"conv1", "norm1", "conv2"}:
                axis = 1 if part == "conv2" else 0
                return Encoding(tuple(shape), axis, tuple(plan.channels[rank][block]))
    return Encoding(tuple(shape))


def owner_divisor(name, shape, config, plan):
    """Broadcastable actual owner counts; never divide a masked sum by n."""
    encodings = [encoding_for(name, shape, config, plan, r) for r in range(config.workers)]
    present = [e for e in encodings if e is not None]
    if not present:
        raise ValueError(f"Uncovered parameter: {name}")
    axis = present[0].axis
    if axis is None:
        return torch.tensor(float(len(present)))
    counts = torch.zeros(shape[axis])
    for encoding in present:
        counts[list(encoding.indices)] += 1
    if torch.any(counts == 0):
        raise ValueError(f"Uncovered coordinate: {name}")
    view = [1] * len(shape)
    view[axis] = shape[axis]
    return counts.reshape(view)
