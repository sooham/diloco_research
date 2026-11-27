"""Plot-ready histories and explicit, global throughput units."""

import json
import math


def write_json(path, data, *, compact=False):
    """Replace complete JSON atomically so a plotter never reads half a file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, allow_nan=False, indent=None if compact else 2,
                      separators=(",", ":") if compact else None)
    temporary.write_text(text + "\n")
    temporary.replace(path)


def throughput(examples, steps, forwards, training_flops, seconds):
    """All counts are summed across workers; time is a wall-clock interval.

    A 'batch' means one global optimizer update. A 'forward' means one model
    invocation for one microbatch on one worker, not one layer operation.
    Estimated training FLOPs include forward/backward but not optimizer work.
    """
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Throughput requires a finite, positive duration")
    return {"examples_per_second": examples / seconds,
            "global_batches_per_second": steps / seconds,
            "forward_passes_per_second": forwards / seconds,
            "estimated_training_tflops_per_second": training_flops / seconds / 1e12}


def new_history(contract):
    return {
        "schema_version": 1, "contract": contract,
        "definitions": {
            "train_loss": "Example-weighted mean over all workers and updates in the logged window; training subnetworks for SDP",
            "test_loss": "Example-weighted cross-entropy of the assembled full model on the entire test set",
            "training_window_seconds": "Slowest-rank wall time between synchronized training window boundaries; includes data/compute/training synchronization/optimizer, excludes evaluation/checkpoint/logging",
            "examples_per_second": "Global training examples in the window / training_window_seconds",
            "global_batches_per_second": "Optimizer updates in the window / training_window_seconds",
            "forward_passes_per_second": "Total worker microbatch model calls / training_window_seconds; evaluation calls counted separately",
            "estimated_training_tflops_per_second": "Estimated convolution/linear forward+backward FLOPs per second / 1e12; not measured hardware FLOPs",
            "test_forward_loop_seconds": "Rank-zero test batching, transfers, forward, loss and accuracy computation; excludes model assembly/construction",
            "evaluation_seconds": "Wall time for full-model assembly, test loading/model construction/forward loop and waiting ranks",
            "timing_totals": "Training/evaluation totals carry forward from the selected checkpoint; session_elapsed_seconds is wall time in the current process session",
            "session_cuda_ipc_reduction_seconds": "Time in IPC training reductions, including BB weight refresh and Gloo coordination; already included in training wall time (DDP: backward; SDP: explicit synchronization)",
            "training_cuda_ipc_input_bytes": "Cumulative per-rank dense payload bytes published to CUDA shared buffers for gradients and BB weight refresh; not Gloo/network or measured physical bytes; excludes startup probe",
            "evaluation_cuda_ipc_input_bytes": "Per-rank dense full-model owner-weight payloads published for test-model assembly, separate from training",
            "logging_boundaries": "Records at log_every, eval_every, checkpoint_every and the final step; window averages may span different numbers of updates",
            "test_usage": "User-requested monitoring; no best-test checkpoint selection or early stopping",
        },
        "sessions": [], "train": [], "test": [],
    }


def append_record(history, split, record):
    """Prevent duplicate final/cadence evaluations and overlapping resume rows."""
    previous = history[split]
    if previous and record["step"] <= previous[-1]["step"]:
        raise ValueError(f"{split} metric steps must be strictly increasing")
    previous.append(record)


def read_checkpoint_history(path, contract, step):
    history = json.loads(path.read_text())
    if history["schema_version"] != 1 or history["contract"] != contract:
        raise ValueError("Checkpoint metric history has a different contract/schema")
    if not history["train"] or history["train"][-1]["step"] != step:
        raise ValueError("Checkpoint history does not end at its completed training step")
    for split in ("train", "test"):
        steps = [record["step"] for record in history[split]]
        if steps != sorted(set(steps)) or any(s < 1 or s > step for s in steps):
            raise ValueError("Checkpoint history contains duplicate or future observations")
    return history
