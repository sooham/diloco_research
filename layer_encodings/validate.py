"""Integration proof: real Gloo DDP/SDP versus logical workers and resume.

Uses generated images and small widths; no CIFAR-100 access. Temporary model
files are removed when complete. Run with the same interpreter as training.
"""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import torch

from .train import source_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="layer_encodings/validation.json")
    p.add_argument("--mps", action=argparse.BooleanOptionalAction,
                   default=torch.backends.mps.is_available(),
                   help="also check MPS logical and shared-device DDP workers")
    p.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=torch.cuda.is_available(),
                   help="also check shared CUDA and (when two GPUs exist) NCCL DDP")
    p.add_argument("--cuda-12gb-smoke", action="store_true",
                   help="explicitly run 8 shared CUDA ranks, full ResNet-18, local batch 64, two synthetic updates")
    args = p.parse_args()
    if (args.cuda or args.cuda_12gb_smoke) and not torch.cuda.is_available():
        p.error("CUDA checks require a CUDA-enabled PyTorch build and an NVIDIA GPU")
    began = time.perf_counter()
    checks = []
    subprocess.run([sys.executable, "-m", "unittest", "layer_encodings.test_core", "layer_encodings.test_devices",
                    "layer_encodings.test_metrics", "-v"], check=True)
    checks.append("core mathematical, device policy, microbatch and metric tests")
    with tempfile.TemporaryDirectory(prefix="layer-encodings-validation-") as temporary:
        root = Path(temporary)

        def launch(label, method, active, engine="virtual", steps=2, resume=None, device="cpu", extra=(), workers=2, width=16, batch=2):
            destination = root / label
            command = [sys.executable]
            if engine == "distributed":
                # torchrun --standalone can advertise a reverse-DNS hostname on
                # macOS that other local processes cannot resolve. Use explicit
                # loopback with a free port for this single-host test.
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                command += ["-m", "torch.distributed.run", "--master-addr=127.0.0.1",
                            f"--master-port={port}", f"--nproc-per-node={workers}"]
            command += ["-m", "layer_encodings.train", "--engine", engine, "--device", device,
                        "--method", method, "--active", str(active), "--workers", str(workers), "--width", str(width),
                        "--batch-per-worker", str(batch), "--synthetic-size", str(max(16, workers * batch * 2)), "--eval-size", "4",
                        "--steps", str(steps), "--output", str(destination)]
            command += list(extra)
            if resume:
                command += ["--resume", str(resume)]
            print(f"Checking {label}", flush=True)
            result = subprocess.run(command, capture_output=True, text=True, timeout=180 if width < 64 else 300)
            if result.returncode:
                raise RuntimeError(f"{label} failed\n{result.stdout}\n{result.stderr}")
            return destination

        def compare(left, right, exact=False, rtol=3e-5, atol=2e-6):
            a = torch.load(left / "full_model.pt", weights_only=True)
            b = torch.load(right / "full_model.pt", weights_only=True)
            self_max = 0.0
            for name in a:
                torch.testing.assert_close(a[name], b[name], rtol=0 if exact else rtol, atol=0 if exact else atol)
                self_max = max(self_max, float((a[name] - b[name]).abs().max()))
            return self_max

        for method, active in [("ddp", 8), ("b-sdp", 4), ("n-sdp", 4), ("bb-sdp", 4)]:
            virtual = launch(method + "-virtual", method, active)
            distributed = launch(method + "-gloo", method, active, "distributed")
            error = compare(virtual, distributed)
            # Optimizer momentum and every local tensor must also agree.
            virtual_state = torch.load(virtual / "checkpoint-00000002/rank-0.pt", weights_only=True)
            for rank in range(2):
                rank_state = torch.load(distributed / f"checkpoint-00000002/rank-{rank}.pt", weights_only=True)
                for name, value in virtual_state["models"][rank].items():
                    torch.testing.assert_close(value, rank_state["models"][0][name], rtol=3e-5, atol=2e-6)
                for key, state in virtual_state["optimizers"][rank]["state"].items():
                    torch.testing.assert_close(state["momentum_buffer"], rank_state["optimizers"][0]["state"][key]["momentum_buffer"], rtol=3e-5, atol=2e-6)
            checks.append({"check": method + " virtual vs real Gloo", "max_parameter_abs_error": error})
            if method in {"ddp", "n-sdp"}:
                engine = "distributed" if method == "ddp" else "virtual"
                interrupted = launch(method + "-interrupted", method, active, engine, steps=1)
                resumed = launch(method + "-resumed", method, active, engine,
                                 resume=interrupted / "checkpoint-00000001")
                compare(distributed if engine == "distributed" else virtual, resumed, exact=True)
                # Check optimizer state as well as the exported assembled model.
                for rank in (range(2) if engine == "distributed" else [0]):
                    before = torch.load((distributed if engine == "distributed" else virtual) / f"checkpoint-00000002/rank-{rank}.pt", weights_only=True)
                    after = torch.load(resumed / f"checkpoint-00000002/rank-{rank}.pt", weights_only=True)
                    for left_opt, right_opt in zip(before["optimizers"], after["optimizers"]):
                        for key, state in left_opt["state"].items():
                            torch.testing.assert_close(state["momentum_buffer"], right_opt["state"][key]["momentum_buffer"], rtol=0, atol=0)
                checks.append(method + " interrupted/resumed state exactly matches")
            if args.mps and method == "n-sdp":
                mps = launch("n-sdp-mps", method, active, device="mps")
                error = compare(virtual, mps, rtol=2e-3, atol=2e-4)
                checks.append({"check": "MPS vs CPU N-SDP", "max_parameter_abs_error": error})
            if args.mps:
                # This exercises the same CPU-leaf/DDP/autograd-copy mechanism
                # used by shared CUDA, on the accelerator available locally.
                shared = launch(method + "-shared-mps", method, active, "distributed", device="mps",
                                extra=("--microbatch-size", "1", "--eval-every", "1"))
                error = compare(distributed, shared, rtol=2e-3, atol=2e-4)
                metadata = json.loads((shared / "metadata.json").read_text())
                assert metadata["placement"]["parameter_storage"] == "cpu"
                assert metadata["placement"]["backend"] == "gloo"
                checks.append({"check": method + " shared MPS / CPU leaves vs CPU", "max_parameter_abs_error": error})
            if args.cuda:
                shared = launch(method + "-shared-cuda", method, active, "distributed", device="cuda",
                                extra=("--gpu-layout", "shared", "--microbatch-size", "1"))
                error = compare(distributed, shared, rtol=2e-3, atol=2e-4)
                checks.append({"check": method + " shared CUDA vs CPU", "max_parameter_abs_error": error})
                if method == "ddp" and torch.cuda.device_count() >= 2:
                    exclusive = launch("ddp-nccl", method, active, "distributed", device="cuda",
                                       extra=("--gpu-layout", "exclusive",))
                    error = compare(distributed, exclusive, rtol=2e-3, atol=2e-4)
                    checks.append({"check": "NCCL DDP vs CPU", "max_parameter_abs_error": error})
        # An uneven final microbatch must neither change the effective batch
        # nor trigger one DDP collective for every microbatch.
        full = launch("ddp-batch5", "ddp", 8, "distributed", batch=5)
        small = launch("ddp-micro2", "ddp", 8, "distributed", batch=5, extra=("--microbatch-size", "2"))
        error = compare(full, small)
        for rank in range(2):
            left = json.loads((full / f"traffic-rank-{rank}.json").read_text())
            right = json.loads((small / f"traffic-rank-{rank}.json").read_text())
            assert left["training_collective_input_bytes"] == right["training_collective_input_bytes"]
        checks.append({"check": "uneven DDP microbatches preserve update and collective count", "max_parameter_abs_error": error})
        # Periodic evaluation must preserve weights, count the complete test
        # set, pause all ranks, and carry checkpoint-bounded histories forward.
        for method, active, engine in (("ddp", 8, "virtual"), ("ddp", 8, "distributed"),
                                        ("n-sdp", 4, "distributed")):
            label = method + "-" + engine
            endpoint = 4 if method == "n-sdp" else 5
            train_steps = [2, 3, 4] if endpoint == 4 else [2, 3, 4, 5]
            test_steps = [2, 4] if endpoint == 4 else [2, 4, 5]
            options = ("--eval-every", "2", "--log-every", "3", "--checkpoint-every", "3",
                       "--eval-size", "5", "--eval-batch-size", "2", "--microbatch-size", "1")
            periodic = launch(label + "-periodic", method, active, engine, steps=endpoint, extra=options)
            final_only = launch(label + "-final-only", method, active, engine, steps=endpoint,
                                extra=(*options, "--eval-every", "0"))
            compare(periodic, final_only, exact=True)
            history = json.loads((periodic / "metrics.json").read_text())
            assert [r["step"] for r in history["train"]] == train_steps
            assert [r["step"] for r in history["test"]] == test_steps
            assert history["test"][-1]["reason"] == ("cadence_and_final" if endpoint == 4 else "final")
            for row in history["train"]:
                assert row["examples_window"] == row["window_steps"] * 4
                assert row["forward_passes_window"] == row["examples_window"]  # microbatch = 1
                assert abs(row["examples_per_second"] * row["training_window_seconds"] - row["examples_window"]) < 1e-8
                assert abs(row["global_batches_per_second"] * row["training_window_seconds"] - row["window_steps"]) < 1e-8
            for row in history["test"]:
                assert row["test_examples"] == 5 and row["test_forward_passes"] == 3
            assert abs(history["train"][-1]["training_seconds_total"] - sum(r["training_window_seconds"] for r in history["train"])) < 1e-8
            resumed = launch(label + "-periodic-resume", method, active, engine, steps=endpoint,
                             resume=periodic / "checkpoint-00000003", extra=options)
            compare(periodic, resumed, exact=True)
            continued = json.loads((resumed / "metrics.json").read_text())
            assert [r["step"] for r in continued["train"]] == train_steps
            assert [r["step"] for r in continued["test"]] == test_steps
            assert continued["train"][:2] == history["train"][:2]
            assert continued["test"][:1] == history["test"][:1]
            assert len(continued["sessions"]) == 2
            if method == "n-sdp":
                metadata = json.loads((periodic / "metadata.json").read_text())
                expected_bytes = len(test_steps) * 4 * metadata["full_parameter_count"]
                for rank in range(2):
                    traffic = json.loads((resumed / f"traffic-rank-{rank}.json").read_text())
                    assert traffic["evaluation_collective_input_bytes"] == expected_bytes
            checks.append(label + " periodic/full-test metrics, unchanged training and checkpoint-bounded resume")
        if args.cuda_12gb_smoke:
            smoke = launch("cuda-12gb-full-resnet", "ddp", 8, "distributed", device="cuda",
                           workers=8, width=64, batch=64, extra=("--gpu-layout", "shared"))
            per_rank = []
            for rank in range(8):
                metrics = json.loads((smoke / f"metrics-rank-{rank}.jsonl").read_text().splitlines()[-1])
                per_rank.append(metrics["memory"])
            checks.append({"check": "8 CUDA processes, full ResNet-18, batch 512", "per_rank_memory": per_rank,
                           "note": "Per-rank allocator peaks exclude CUDA contexts and need not occur simultaneously"})
    report = {"passed": True, "source_sha256": source_hash(), "python": sys.version,
              "torch": str(torch.__version__), "checks": checks,
              "mps_checked": args.mps, "cuda_checked": args.cuda,
              "cuda_shared_full_resnet_checked": args.cuda_12gb_smoke,
              "cuda_status": "checked" if args.cuda else "not checked; CUDA hardware/build unavailable or checks disabled",
              "elapsed_seconds": time.perf_counter() - began,
              "scope": "synthetic correctness only; no CIFAR-100 download/training or accuracy replication"}
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
