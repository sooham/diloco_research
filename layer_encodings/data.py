"""Deterministic minibatches; this module has NO dataset download path."""

from pathlib import Path
import torch


class Images:
    def __init__(self, kind, root, train, seed, synthetic_size=1024):
        self.kind, self.train, self.seed = kind, train, seed
        self.dataset = None
        if kind == "cifar100":
            # Lazy import: synthetic correctness checks need only PyTorch.
            from torchvision.datasets import CIFAR100
            try:
                self.dataset = CIFAR100(str(Path(root).expanduser()), train=train, download=False)
            except RuntimeError as exc:
                raise RuntimeError(
                    "CIFAR-100 is not available locally. No download was attempted. "
                    "Obtain explicit user permission before downloading it separately."
                ) from exc
        self.size = len(self.dataset) if self.dataset is not None else synthetic_size

    def __len__(self):
        return self.size

    def image(self, index, epoch):
        # Local generators make data independent of process count, resumed RNG
        # state, and the order in which virtual workers execute.
        if self.dataset is None:
            rng = torch.Generator().manual_seed(self.seed + index + (0 if self.train else 10_000_000))
            return torch.randn(3, 32, 32, generator=rng), int(torch.randint(100, (), generator=rng))
        from torchvision.transforms import functional as TF
        image, target = self.dataset[index]
        image = TF.to_tensor(image)
        if self.train:
            rng = torch.Generator().manual_seed(self.seed + epoch * 1_000_003 + index)
            image = torch.nn.functional.pad(image, (4, 4, 4, 4))
            top, left = torch.randint(9, (2,), generator=rng).tolist()
            image = image[:, top:top + 32, left:left + 32]
            if torch.rand((), generator=rng) < 0.5:
                image = image.flip(-1)
        # Common CIFAR-100 statistics, explicitly an assumption absent from v5.
        image = TF.normalize(image, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        return image, target

    def batch(self, indices, epoch=0):
        samples = [self.image(int(index), epoch) for index in indices]
        return torch.stack([x for x, _ in samples]), torch.tensor([y for _, y in samples])


class Batches:
    """Disjoint rank minibatches from one seeded shuffle; drop the global tail.

    For 50,000 images and B=512 this gives 97 full updates per epoch. Tail
    handling is unspecified in the paper and recorded as an assumption.
    """
    def __init__(self, dataset, config):
        self.dataset, self.config = dataset, config
        self.global_batch = config.workers * config.batch_per_worker
        self.steps_per_epoch = len(dataset) // self.global_batch
        if self.steps_per_epoch < 1:
            raise ValueError("Dataset smaller than one global batch")
        self.cached_epoch, self.order = None, None

    def get(self, step, rank):
        epoch, offset = divmod(step, self.steps_per_epoch)
        if epoch != self.cached_epoch:
            rng = torch.Generator().manual_seed(self.config.seed + epoch)
            self.order = torch.randperm(len(self.dataset), generator=rng)
            self.cached_epoch = epoch
        start = offset * self.global_batch + rank * self.config.batch_per_worker
        return self.dataset.batch(self.order[start:start + self.config.batch_per_worker], epoch)
