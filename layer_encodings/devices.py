"""Device discovery and memory-conscious single-host execution policies.

NCCL requires each process to own its GPU exclusively. Shared-GPU runs keep
leaf parameters, momentum and DDP buckets on CPU, use Gloo, and copy parameters
to the accelerator through autograd for each microbatch. Gradients flow back
to the CPU leaves and real DDP performs its usual mean reduction there.
"""

from contextlib import nullcontext
from dataclasses import dataclass
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class Placement:
    engine: str
    device: str
    parameter_storage: str
    gpu_layout: str
    backend: str | None
    microbatch_size: int
    cuda_memory_fraction: float | None

    @property
    def host_compute(self):
        return self.parameter_storage == "cpu" and self.device != "cpu"

    def contract(self):
        # CUDA indices are rank-local; every rank must share the same contract.
        return {"engine": self.engine, "device_type": torch.device(self.device).type,
                "parameter_storage": self.parameter_storage, "gpu_layout": self.gpu_layout,
                "backend": self.backend, "microbatch_size": self.microbatch_size,
                "cuda_memory_fraction": self.cuda_memory_fraction}


def choose_placement(args, *, cuda_count, mps_available, world_size=1, local_world_size=1, local_rank=0):
    """Pure policy function, separately testable without CUDA hardware."""
    engine = args.engine
    if engine == "auto":
        engine = "distributed" if world_size > 1 or "RANK" in os.environ else "virtual"
    distributed = engine == "distributed"
    if distributed and (world_size != args.workers or local_world_size != world_size):
        raise ValueError("Use a single-node torchrun with --nproc-per-node equal to --workers")
    if not distributed and world_size > 1:
        raise ValueError("Multiple torchrun processes require --engine distributed or auto")
    if not 0 <= local_rank < local_world_size:
        raise ValueError("Invalid LOCAL_RANK")
    device = args.device
    if device == "auto":
        device = "cuda" if cuda_count else ("mps" if mps_available else "cpu")
    if device == "cuda" and not cuda_count:
        raise ValueError("CUDA was requested but no CUDA-enabled PyTorch/GPU is available")
    if device == "mps" and not mps_available:
        raise ValueError("MPS was requested but is unavailable")
    if args.gpu_layout != "auto" and device != "cuda":
        raise ValueError("--gpu-layout requires CUDA (or auto detection resolving to CUDA)")
    layout = "none"
    if device == "cuda":
        if not 0 <= args.gpu_index < cuda_count:
            raise ValueError("--gpu-index is outside the visible CUDA device range")
        if distributed:
            layout = args.gpu_layout
            if layout == "auto":
                layout = "exclusive" if local_world_size <= cuda_count else "shared"
            if layout == "exclusive":
                if local_world_size > cuda_count:
                    raise ValueError("Exclusive GPU placement needs one visible GPU per process; use --gpu-layout shared")
                if args.gpu_index != 0:
                    raise ValueError("For exclusive placement select GPUs via CUDA_VISIBLE_DEVICES, not --gpu-index")
                index = local_rank
            else:
                index = args.gpu_index
        else:
            layout, index = "single", args.gpu_index
        device = f"cuda:{index}"
    kind = torch.device(device).type
    storage = args.parameter_storage
    if storage == "auto":
        storage = "cpu" if kind == "cpu" or layout == "shared" or (distributed and kind == "mps") else "device"
    if kind == "cpu":
        storage = "cpu"
    if distributed and storage == "device" and (layout == "shared" or kind == "mps"):
        raise ValueError("Shared CUDA and distributed MPS require --parameter-storage cpu (Gloo synchronization)")
    microbatch = args.microbatch_size
    if microbatch == 0:
        microbatch = min(4, args.batch_per_worker) if layout == "shared" or (distributed and kind == "mps") else args.batch_per_worker
    if not 0 < microbatch <= args.batch_per_worker:
        raise ValueError("Microbatch size must be between 1 and --batch-per-worker (0 selects automatically)")
    fraction = args.cuda_memory_fraction
    if fraction is not None and (not 0 < fraction <= 1 or kind != "cuda"):
        raise ValueError("--cuda-memory-fraction must be in (0, 1] and requires CUDA")
    if layout == "shared":
        fraction = 0.75 / local_world_size if fraction is None else fraction
        if fraction * local_world_size > 1:
            raise ValueError("Per-process CUDA fractions exceed the shared GPU's total capacity")
    backend = None
    if distributed:
        # SDP still uses its documented CPU staging implementation. Dedicated
        # CUDA DDP is the only path with accelerator-resident NCCL collectives.
        backend = "nccl" if kind == "cuda" and storage == "device" and args.method == "ddp" else "gloo"
    return Placement(engine, device, storage, layout, backend, microbatch, fraction)


def discover(args):
    available = torch.cuda.is_available()
    return choose_placement(args, cuda_count=torch.cuda.device_count() if available else 0,
                            mps_available=torch.backends.mps.is_available(),
                            world_size=int(os.environ.get("WORLD_SIZE", "1")),
                            local_world_size=int(os.environ.get("LOCAL_WORLD_SIZE", "1")),
                            local_rank=int(os.environ.get("LOCAL_RANK", "0")))


def activate(placement):
    """Activate rank-local CUDA and set limits before allocating model tensors."""
    device = torch.device(placement.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if placement.cuda_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(placement.cuda_memory_fraction, device)
        # Keep the FP32 comparison policy explicit rather than adopting TF32 or
        # mixed precision silently. Microbatching changes reduction order only.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats(device)


def synchronize_device(device):
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize(device)
    elif kind == "mps":
        torch.mps.synchronize()


def reduce_control(tensor, device, op):
    """Reduce CPU metrics with either a CPU Gloo or a CUDA NCCL process group."""
    if dist.is_initialized():
        if dist.get_backend() == "nccl":
            temporary = tensor.to(device)
            dist.all_reduce(temporary, op=op)
            tensor.copy_(temporary.cpu())
        else:
            dist.all_reduce(tensor, op=op)
    return tensor


def sum_control(tensor, device):
    return reduce_control(tensor, device, dist.ReduceOp.SUM)


def max_control(tensor, device):
    return reduce_control(tensor, device, dist.ReduceOp.MAX)


class AcceleratorCompute(nn.Module):
    """CPU-owned parameters with differentiable accelerator compute copies.

    Do NOT detach the copied tensors: CopyBackward must return each accelerator
    gradient to the original CPU Parameter so DDP's CPU hooks see it. The
    functional call restores registered CPU parameters before returning.
    GroupNorm has no running buffers; mutable buffers are deliberately rejected.
    """
    def __init__(self, model, device):
        super().__init__()
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise ValueError("AcceleratorCompute requires CPU leaf parameters")
        if list(model.buffers()):
            raise ValueError("This implementation supports buffer-free GroupNorm models only")
        self.model = model
        self.compute_device = device

    def forward(self, x):
        copies = {name: parameter.to(self.compute_device) for name, parameter in self.model.named_parameters()}
        return torch.func.functional_call(self.model, copies, (x.to(self.compute_device),), strict=True)


def backward_batch(model, x, y, device, microbatch_size):
    """Accumulate exactly one local batch; sync DDP only on the last microbatch.

    Scaling by actual microbatch size handles a short final piece correctly.
    With GroupNorm the per-example function is independent of batch size. The
    optimizer and schedule advance once after all B_local examples, preserving
    the paper's 64/rank and 512/global defaults without changing the LR.
    """
    total_loss, correct = 0.0, 0
    for begin in range(0, len(y), microbatch_size):
        end = min(begin + microbatch_size, len(y))
        last = end == len(y)
        context = model.no_sync() if isinstance(model, DistributedDataParallel) and not last else nullcontext()
        with context:
            target = y[begin:end].to(device)
            logits = model(x[begin:end].to(device))
            loss = nn.functional.cross_entropy(logits, target)
            (loss * ((end - begin) / len(y))).backward()
        total_loss += float(loss.detach()) * (end - begin)
        correct += int((logits.detach().argmax(1) == target).sum())
        # Drop graph references before the next microbatch's parameter copies.
        del logits, loss, target
    return total_loss, correct
