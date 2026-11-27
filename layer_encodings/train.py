"""DDP / SDP with automatic CPU, MPS or CUDA device placement.

Examples (from the repository root):
    python -m layer_encodings.train --method b-sdp --active 4 --steps 2
    python -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=2 \
        -m layer_encodings.train --engine distributed --workers 2 \
        --batch-per-worker 2 --width 8 --steps 2

Defaults preserve published model and batch sizes, but execute just two steps
on synthetic data. --full-run is required to execute the complete schedule.
No command in this package downloads CIFAR-100.
"""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .config import Config, learning_rate, training_steps
from .cuda_ipc import CudaIpcAverager, cuda_ipc_hook
from .data import Batches, Images
from .devices import (AcceleratorCompute, activate, backward_batch, discover,
                      max_control, sum_control, synchronize_device)
from .masks import make_plan
from .metrics import (append_record, new_history, read_checkpoint_history,
                      throughput, write_json)
from .model import ResNet18, estimate_conv_flops, initial_state, make_worker
from .sync import Synchronizer, ddp_counting_hook


def source_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cpu_tree(value):
    """Move checkpoint tensors to CPU without changing live optimizer state."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def memory_record(models, optimizers, device):
    # ru_maxrss is a lifetime PROCESS high-water mark, not per-worker tensor
    # memory, and includes construction/evaluation. Never compare it directly
    # with the paper's peak CUDA allocator numbers.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak if sys.platform == "darwin" else peak * 1024)
    rows = []
    for model, optimizer in zip(models, optimizers):
        rows.append({
            "parameter_device": str(next(model.parameters()).device),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "gradient_bytes": sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None),
            "gradient_devices": sorted({str(p.grad.device) for p in model.parameters() if p.grad is not None}),
            "optimizer_tensor_bytes": sum(v.numel() * v.element_size() for state in optimizer.state.values()
                                          for v in state.values() if isinstance(v, torch.Tensor)),
            "optimizer_tensor_devices": sorted({str(v.device) for state in optimizer.state.values()
                                                for v in state.values() if isinstance(v, torch.Tensor)}),
        })
    record = {"process_lifetime_peak_rss_bytes": peak_bytes, "resident_workers": rows}
    if torch.device(device).type == "mps":
        record["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        record["mps_current_driver_bytes"] = torch.mps.driver_allocated_memory()
    elif torch.device(device).type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        record.update({"cuda_allocated_bytes": torch.cuda.memory_allocated(device),
                       "cuda_reserved_bytes": torch.cuda.memory_reserved(device),
                       "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                       "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                       "cuda_device_free_bytes": free, "cuda_device_total_bytes": total})
    return record


def save_checkpoint(output, step, contract, models, optimizers, traffic, rank, distributed, history):
    destination = output / f"checkpoint-{step:08d}"
    destination.mkdir(exist_ok=True)
    data = {"step": step, "contract": contract,
            "models": [cpu_tree(model.state_dict()) for model in models],
            "optimizers": [cpu_tree(optimizer.state_dict()) for optimizer in optimizers],
            "traffic": traffic.as_dict()}
    path = destination / f"rank-{rank}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)
    if distributed:
        dist.barrier()
    if rank == 0:
        # Snapshot the exact history at this step, rather than recovering from
        # a run-level file that might contain observations AFTER the checkpoint.
        write_json(destination / "metrics.json", history, compact=True)
        # The marker only appears AFTER every rank has saved its complete step.
        write_json(destination / "complete.json", {"step": step, "contract": contract})
    if distributed:
        dist.barrier()
    return destination


def restore_checkpoint(path, contract, models, optimizers, traffic, rank):
    path = Path(path)
    marker = json.loads((path / "complete.json").read_text())
    if marker["contract"] != contract:
        raise ValueError("Resume contract differs (source/config/data/engine/device); refusing continuation")
    state = torch.load(path / f"rank-{rank}.pt", map_location="cpu", weights_only=True)
    if state["contract"] != contract or state["step"] != marker["step"]:
        raise ValueError("Checkpoint is not a consistent completed step")
    if len(state["models"]) != len(models) or len(state["optimizers"]) != len(optimizers):
        raise ValueError("Checkpoint worker count differs")
    for model, weights, optimizer, saved_optimizer in zip(models, state["models"], optimizers, state["optimizers"]):
        model.load_state_dict(weights)
        optimizer.load_state_dict(saved_optimizer)
    for key, value in state["traffic"].items():
        setattr(traffic, key, value)
    history = read_checkpoint_history(path / "metrics.json", contract, state["step"])
    return state["step"], history


@torch.no_grad()
def evaluate(state, config, dataset, batch_size, device):
    # Model construction consumes CPU RNG even when weights are immediately
    # replaced. Preserve the training RNG across monitoring evaluations.
    with torch.random.fork_rng(devices=[]):
        model = ResNet18(config.width).to(device)
    model.load_state_dict(state)
    model.eval()
    total_loss, correct = 0.0, 0
    forward_passes = 0
    synchronize_device(device)
    began = time.perf_counter()
    for start in range(0, len(dataset), batch_size):
        x, y = dataset.batch(range(start, min(start + batch_size, len(dataset))))
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += float(nn.functional.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(1) == y).sum())
        forward_passes += 1
    synchronize_device(device)
    seconds = time.perf_counter() - began
    return {"loss": total_loss / len(dataset), "top1_percent": 100 * correct / len(dataset),
            "examples": len(dataset), "forward_passes": forward_passes,
            "test_forward_loop_seconds": seconds,
            "examples_per_second": len(dataset) / seconds,
            "forward_passes_per_second": forward_passes / seconds}


def run(args):
    config = Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__})
    config.validate()
    placement = discover(args)
    args.engine, args.device = placement.engine, placement.device
    distributed = args.engine == "distributed"
    rank = int(os.environ.get("RANK", "0")) if distributed else 0
    activate(placement)
    if distributed:
        if "RANK" not in os.environ:
            raise ValueError("Launch distributed mode with torch.distributed.run")
        # Loopback limits this laptop implementation to a single host.
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
        dist.init_process_group(placement.backend, timeout=timedelta(minutes=30))
    torch.set_num_threads(args.threads)
    torch.manual_seed(config.seed)
    train_data = Images(args.dataset, args.data_root, True, config.seed, args.synthetic_size)
    # The user-requested test monitoring never changes training or selects weights.
    batches = Batches(train_data, config)
    plan = make_plan(config)
    initial = initial_state(config)
    shapes = {name: tuple(value.shape) for name, value in initial.items()}
    ranks = [rank] if distributed else list(range(config.workers))
    workers = [make_worker(config, plan, r, initial) for r in ranks]
    del initial
    parameter_device = "cpu" if placement.parameter_storage == "cpu" else args.device
    models, encodings = [w[0].to(parameter_device) for w in workers], [w[1] for w in workers]
    optimizers = [torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                lr=config.lr, momentum=config.momentum, weight_decay=config.weight_decay)
                  for model in models]
    sync = Synchronizer(config, plan, shapes, models, encodings, distributed)
    # Hook-based cost counts include real stage shapes and always-shared layers.
    costs = [estimate_conv_flops(model) for model in models]
    baseline_cost = estimate_conv_flops(ResNet18(config.width))["training"]
    cost_sum = torch.tensor(sum(c["training"] for c in costs), dtype=torch.float64)
    if distributed:
        sum_control(cost_sum, args.device)
    compute_ratio = float(cost_sum) / (config.workers * baseline_cost)
    total_steps = training_steps(config, len(train_data), compute_ratio)
    target_steps = total_steps if args.full_run else min(args.steps, total_steps)
    contract = {"config": config.as_dict(), "source_sha256": source_hash(), "plan": plan.as_dict(),
                "dataset": args.dataset, "data_root": str(Path(args.data_root).expanduser().resolve()),
                "dataset_size": len(train_data), "synthetic_eval_size": args.eval_size,
                "engine": args.engine, "device": torch.device(args.device).type,
                "placement": placement.contract(), "total_steps": total_steps,
                "monitoring": {"eval_every": args.eval_every, "log_every": args.log_every,
                               "eval_batch_size": args.eval_batch_size,
                               "checkpoint_every": args.checkpoint_every},
                "torch_version": str(torch.__version__)}
    start, history = (restore_checkpoint(args.resume, contract, models, optimizers, sync.traffic, rank)
                      if args.resume else (0, new_history(contract)))
    if target_steps <= start:
        raise ValueError("--steps must exceed the restored step (it is a total endpoint, not extra steps)")
    ipc = (CudaIpcAverager(models[0], sync.traffic, shapes=shapes, config=config, plan=plan)
           if placement.reduction == "cuda-ipc" else None)
    if ipc is not None:
        sync.attach_ipc(ipc)
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "metadata.json", {
            "contract": contract, "python": sys.version, "platform": platform.platform(),
            "status": "implementation reconstruction; no exact-reproduction claim",
            "execution": (f"{config.method} processes ({placement.reduction}, {placement.backend}, {args.device} compute)"
                          if distributed else args.engine),
            "placement": placement.contract(),
            "cuda_ipc": ipc.description() if ipc is not None else None,
            "cuda_device_name": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None,
            "compute_ratio_estimated": compute_ratio, "planned_steps": total_steps,
            "requested_endpoint": target_steps, "global_batch": batches.global_batch,
            "full_parameter_count": sum(torch.Size(shape).numel() for shape in shapes.values()),
            "resume_from": args.resume,
            "limitations": ["See README for unspecified paper settings and implementation assumptions",
                            "Collective input bytes are NOT measured network bytes",
                            "Virtual execution sends no network traffic",
                            "FLOP estimates exclude GN/activation/loss/optimizer/communication",
                            "Lifetime RSS is not per-device CUDA peak memory"],
        })
        history["sessions"].append({"output": str(output), "resume_from": args.resume,
                                    "start_step": start, "requested_endpoint": target_steps,
                                    "started_at_utc": datetime.now(timezone.utc).isoformat()})
        write_json(output / "metrics.json", history, compact=True)
    if distributed:
        dist.barrier()
    forward_models = [AcceleratorCompute(model, args.device) for model in models] if placement.host_compute else models
    if distributed and config.method == "ddp":
        # This is actual DDP; its autograd hooks perform gradient averaging.
        # GN has no running buffers, so no BN statistics need synchronization.
        device_ids = ([torch.device(args.device).index] if placement.parameter_storage == "device"
                      and torch.device(args.device).type == "cuda" else None)
        ddp = DistributedDataParallel(forward_models[0], device_ids=device_ids,
                                      broadcast_buffers=False, gradient_as_bucket_view=True)
        if ipc is not None:
            ddp.register_comm_hook(ipc, cuda_ipc_hook)
        else:
            ddp.register_comm_hook(sync.traffic, ddp_counting_hook)
        forward_models = [ddp]
    log_path = output / f"metrics-rank-{rank}.jsonl"
    began = time.perf_counter()
    accumulated_compute, accumulated_sync = 0.0, 0.0
    training_seconds = history["train"][-1]["training_seconds_total"] if history["train"] else 0.0
    initial_training_seconds = training_seconds
    evaluation_seconds = history["test"][-1]["evaluation_seconds_total"] if history["test"] else 0.0
    test_data = None  # Load once, on rank zero, only when evaluation is due.
    final_evaluation = None
    window_start_step = start
    window_statistics = [0.0, 0, 0, 0]  # loss sum, correct, examples, microbatch forwards
    if distributed:
        dist.barrier()
    synchronize_device(args.device)
    window_began = time.perf_counter()
    for step in range(start, target_steps):
        lr = learning_rate(config, step, total_steps)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = lr
        step_start = time.perf_counter()
        loss_sum, correct = 0.0, 0
        examples, forward_passes = 0, 0
        for worker_rank, model in zip(ranks, forward_models):
            model.train()
            x, y = batches.get(step, worker_rank)
            batch_loss, batch_correct = backward_batch(model, x, y, args.device, placement.microbatch_size)
            loss_sum += batch_loss
            correct += batch_correct
            examples += len(y)
            forward_passes += (len(y) + placement.microbatch_size - 1) // placement.microbatch_size
        synchronize_device(args.device)
        compute_end = time.perf_counter()
        if not (distributed and config.method == "ddp"):
            sync.gradients()
        for optimizer in optimizers:
            optimizer.step()
        sync.refresh_backward_weights()
        synchronize_device(args.device)
        update_end = time.perf_counter()
        accumulated_compute += compute_end - step_start
        accumulated_sync += update_end - compute_end
        if not torch.isfinite(torch.tensor(loss_sum)):
            raise FloatingPointError("Nonfinite loss")
        for index, value in enumerate((loss_sum, correct, examples, forward_passes)):
            window_statistics[index] += value
        completed = step + 1
        final_step = completed == target_steps
        cadence_eval = args.eval_every > 0 and completed % args.eval_every == 0
        evaluate_now = cadence_eval or final_step
        checkpoint_now = final_step or (args.checkpoint_every > 0 and completed % args.checkpoint_every == 0)
        # Flush before any pause. No evaluation, checkpoint I/O, or JSON writes
        # then leak into the next training window's throughput denominator.
        log_now = completed % args.log_every == 0 or evaluate_now or checkpoint_now
        if log_now:
            window_seconds = time.perf_counter() - window_began
            # Metrics collectives are control traffic, separately excluded from
            # the training tensor byte counter (see metadata/README).
            statistics = torch.tensor(window_statistics, dtype=torch.float64)
            duration = torch.tensor([window_seconds], dtype=torch.float64)
            if distributed:
                sum_control(statistics, args.device)
                max_control(duration, args.device)
            window_seconds = float(duration[0])
            training_seconds += window_seconds
            window_steps = completed - window_start_step
            global_examples, global_forwards = int(statistics[2]), int(statistics[3])
            if global_examples != window_steps * batches.global_batch:
                raise RuntimeError("Logged examples do not match the configured effective batch")
            window_flops = int(cost_sum) * config.batch_per_worker * window_steps
            row = {"step": completed, "window_start_step": window_start_step + 1,
                   "window_steps": window_steps, "epoch_equivalent": completed / batches.steps_per_epoch,
                   "lr": lr, "train_loss": float(statistics[0]) / global_examples,
                   "train_top1_percent": 100 * float(statistics[1]) / global_examples,
                   "examples_window": global_examples, "forward_passes_window": global_forwards,
                   "examples_consumed_total": completed * batches.global_batch,
                   "estimated_conv_linear_training_flops_total": int(cost_sum) * config.batch_per_worker * completed,
                   "training_window_seconds": window_seconds, "training_seconds_total": training_seconds,
                   **throughput(global_examples, window_steps, global_forwards, window_flops, window_seconds),
                   "session_elapsed_seconds": time.perf_counter() - began,
                   "session_forward_backward_seconds": accumulated_compute,
                   "session_sync_optimizer_seconds": accumulated_sync,
                   "session_cuda_ipc_reduction_seconds": ipc.seconds if ipc is not None else 0.0,
                   "traffic": sync.traffic.as_dict(), "memory": memory_record(models, optimizers, args.device)}
            with log_path.open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            if rank == 0:
                append_record(history, "train", row)
                print(json.dumps({key: row[key] for key in (
                    "step", "lr", "train_loss", "examples_per_second", "global_batches_per_second",
                    "forward_passes_per_second", "estimated_training_tflops_per_second")}), flush=True)
                write_json(output / "metrics.json", history, compact=True)
        if evaluate_now:
            # Every rank participates in SDP union assembly and then waits until
            # rank zero completes evaluation. No rank starts the next backward
            # while another is still evaluating/assembling a different state.
            if distributed:
                dist.barrier()
            synchronize_device(args.device)
            evaluation_began = time.perf_counter()
            if distributed and config.method == "ddp":
                # IPC mode keeps evaluation weights on-device as well. Only
                # explicit checkpoint/export I/O copies weights to the host.
                full_state = ((models[0].state_dict() if ipc is not None else cpu_tree(models[0].state_dict()))
                              if rank == 0 else {})
            else:
                full_state = sync.assembled_state()
            if rank == 0:
                if test_data is None:
                    test_data = Images(args.dataset, args.data_root, False, config.seed, args.eval_size)
                # Respect the shared accelerator's microbatch memory limit.
                eval_batch = (min(args.eval_batch_size, placement.microbatch_size)
                              if placement.host_compute or placement.gpu_layout == "shared" else args.eval_batch_size)
                evaluated = evaluate(full_state, config, test_data, eval_batch, args.device)
            if distributed:
                dist.barrier()
            evaluation_duration = torch.tensor([time.perf_counter() - evaluation_began], dtype=torch.float64)
            if distributed:
                max_control(evaluation_duration, args.device)
            evaluation_seconds += float(evaluation_duration[0])
            if rank == 0:
                test_row = {"step": completed, "epoch_equivalent": completed / batches.steps_per_epoch,
                            "lr": lr, "reason": "cadence_and_final" if cadence_eval and final_step else ("final" if final_step else "cadence"),
                            "test_loss": evaluated["loss"], "test_top1_percent": evaluated["top1_percent"],
                            "test_examples": evaluated["examples"], "test_forward_passes": evaluated["forward_passes"],
                            "test_forward_loop_seconds": evaluated["test_forward_loop_seconds"],
                            "test_examples_per_second": evaluated["examples_per_second"],
                            "test_forward_passes_per_second": evaluated["forward_passes_per_second"],
                            "evaluation_seconds": float(evaluation_duration[0]),
                            "evaluation_seconds_total": evaluation_seconds,
                            "training_seconds_total": training_seconds,
                            "estimated_forward_flops": (baseline_cost // 3) * evaluated["examples"],
                            "session_elapsed_seconds": time.perf_counter() - began,
                            "traffic_rank0": sync.traffic.as_dict()}
                append_record(history, "test", test_row)
                print(json.dumps({key: test_row[key] for key in (
                    "step", "test_loss", "test_top1_percent", "evaluation_seconds")}), flush=True)
                write_json(output / "metrics.json", history, compact=True)
                if final_step:
                    final_evaluation = evaluated
                    torch.save(cpu_tree(full_state), output / "full_model.pt")
            del full_state
        if checkpoint_now:
            checkpoint = save_checkpoint(output, completed, contract, models, optimizers, sync.traffic,
                                         rank, distributed, history)
        if log_now:
            window_statistics = [0.0, 0, 0, 0]
            window_start_step = completed
            if distributed:
                dist.barrier()
            synchronize_device(args.device)
            window_began = time.perf_counter()
    if rank == 0:
        result = final_evaluation
        result.update({"dataset": args.dataset, "step": target_steps, "planned_steps": total_steps,
                       "completed_schedule": target_steps == total_steps,
                       "interpretation": "synthetic correctness check only" if args.dataset == "synthetic" else "reconstructed experiment; see fidelity limits",
                       "evaluation": "assembled full-model monitoring and endpoint, no test-based selection",
                       "checkpoint": str(checkpoint), "metrics_file": str(output / "metrics.json"),
                       "evaluation_count_total": len(history["test"]),
                       "training_session_elapsed_seconds": training_seconds - initial_training_seconds,
                       "training_seconds_total": training_seconds, "evaluation_seconds_total": evaluation_seconds,
                       "session_wall_seconds": time.perf_counter() - began,
                       "evaluation_forward_flops_estimate": (baseline_cost // 3) * len(test_data),
                       "traffic_rank0": sync.traffic.as_dict(),
                       "memory_rank0": memory_record(models, optimizers, args.device)})
        write_json(output / "result.json", result)
        print(json.dumps(result, indent=2), flush=True)
    if distributed:
        # Preserve per-rank counters including the final assembly.
        write_json(output / f"traffic-rank-{rank}.json", sync.traffic.as_dict())
        dist.barrier()
    if ipc is not None:
        ipc.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["ddp", "b-sdp", "n-sdp", "bb-sdp"], default="ddp")
    p.add_argument("--engine", choices=["auto", "virtual", "distributed"], default="auto",
                   help="auto: distributed under torchrun, otherwise virtual")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                   help="auto: CUDA, then MPS, then CPU")
    p.add_argument("--gpu-layout", choices=["auto", "shared", "exclusive"], default="auto",
                   help="auto: one CUDA GPU per rank if enough are visible, otherwise share --gpu-index")
    p.add_argument("--gpu-index", type=int, default=0, help="visible CUDA index for shared/virtual placement")
    p.add_argument("--parameter-storage", choices=["auto", "cpu", "device"], default="auto",
                   help="auto: CPU leaves for shared accelerators, device leaves for CUDA IPC/exclusive CUDA")
    p.add_argument("--reduction", "--ddp-reduction", dest="reduction", choices=["auto", "allreduce", "cuda-ipc"], default="auto",
                   help="auto: CUDA IPC for shared-CUDA SDP, standard all-reduce otherwise; cuda-ipc also supports DDP")
    p.add_argument("--microbatch-size", type=int, default=0,
                   help="0: 4 for shared CUDA/distributed MPS, otherwise the full local batch; accumulation preserves batch size")
    p.add_argument("--cuda-memory-fraction", type=float,
                   help="per-process allocator limit; shared CUDA defaults to 0.75 / processes")
    defaults = Config()
    for name in ("workers", "active", "batch_per_worker", "base_epochs", "seed", "mask_seed", "width"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("lr", "min_lr", "warmup_fraction", "momentum", "weight_decay"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    p.add_argument("--schedule", choices=["cosine", "multistep"], default="cosine")
    p.add_argument("--budget-rule", choices=["coverage", "conv-flops"], default="coverage")
    p.add_argument("--dataset", choices=["synthetic", "cifar100"], default="synthetic")
    p.add_argument("--data-root", default="layer_encodings/data")
    p.add_argument("--synthetic-size", type=int, default=1024)
    p.add_argument("--eval-size", type=int, default=64, help="synthetic evaluation examples only")
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=100,
                   help="test the assembled full model every N optimizer updates, plus the final step; 0 means final only")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--steps", type=int, default=2, help="total endpoint; full LR schedule remains unchanged")
    p.add_argument("--full-run", action="store_true", help="execute the complete computed schedule")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--resume", help="completed checkpoint directory; write to a NEW --output")
    p.add_argument("--output", default="layer_encodings/runs/" + time.strftime("%Y%m%d-%H%M%S"))
    return p


def main():
    p = parser()
    args = p.parse_args()
    for name in ("steps", "threads", "synthetic_size", "eval_size", "eval_batch_size", "log_every"):
        if getattr(args, name) <= 0:
            p.error(f"{name} must be positive")
    if args.checkpoint_every < 0:
        p.error("checkpoint_every cannot be negative")
    if args.eval_every < 0:
        p.error("eval_every cannot be negative")
    if args.microbatch_size < 0:
        p.error("microbatch_size cannot be negative")
    try:
        run(args)
    except torch.OutOfMemoryError as exc:
        raise RuntimeError("Accelerator memory exhausted. Reduce --microbatch-size (down to 1), "
                           "free other GPU workloads, or use fewer processes. The configured "
                           "local/global batch is preserved by microbatching; no retry was launched.") from exc
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
