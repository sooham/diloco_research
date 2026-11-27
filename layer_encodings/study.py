"""Print the experiment matrix; never launch runs or download a dataset.

The default covers both reported schedules, DDP and all fifteen SDP cells.
Seeds 0/1/2 are a suggested replication design, not seeds reported in v5.
"""

import argparse
import shlex
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--schedules", nargs="+", choices=["cosine", "multistep"], default=["cosine", "multistep"])
    p.add_argument("--data-root", default="layer_encodings/data")
    p.add_argument("--output-root", default="layer_encodings/runs/study")
    p.add_argument("--engine", choices=["distributed", "virtual"], default="distributed")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--gpu-layout", choices=["auto", "shared", "exclusive"], default="auto")
    p.add_argument("--reduction", "--ddp-reduction", dest="reduction", choices=["auto", "allreduce", "cuda-ipc"], default="auto",
                   help="applies to DDP and all SDP cells; old --ddp-reduction spelling remains an alias")
    p.add_argument("--microbatch-size", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    args = p.parse_args()
    if args.reduction == "cuda-ipc" and (args.engine != "distributed" or args.device not in {"auto", "cuda"}
                                            or args.gpu_layout != "shared"):
        p.error("CUDA IPC commands require distributed CUDA/auto with --gpu-layout shared")
    if args.microbatch_size < 0:
        p.error("microbatch-size cannot be negative")
    if args.eval_every < 0 or args.log_every < 1:
        p.error("eval-every must be nonnegative and log-every must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        p.error("Seeds must be distinct and nonnegative")
    cells = [("ddp", 8)] + [(method, active) for method in ("b-sdp", "n-sdp", "bb-sdp") for active in (7, 6, 5, 4, 3)]
    print("# Commands only. Requires an already-present CIFAR-100 dataset.")
    print("# Unspecified paper choices remain assumptions: read layer_encodings/README.md.")
    for schedule in args.schedules:
        for method, active in cells:
            for seed in args.seeds:
                command = [sys.executable]
                if args.engine == "distributed":
                    command += ["-m", "torch.distributed.run", "--master-addr=127.0.0.1", "--nproc-per-node=8"]
                command += ["-m", "layer_encodings.train", "--engine", args.engine, "--device", args.device,
                            "--gpu-layout", args.gpu_layout, "--microbatch-size", str(args.microbatch_size),
                            "--eval-every", str(args.eval_every), "--log-every", str(args.log_every),
                            "--method", method, "--active", str(active), "--schedule", schedule,
                            "--seed", str(seed), "--mask-seed", str(1234 + seed), "--dataset", "cifar100",
                            "--data-root", args.data_root, "--full-run", "--checkpoint-every", "1000",
                            "--output", f"{args.output_root}/{schedule}/{method}-{active}/seed-{seed}"]
                command += ["--reduction", args.reduction]
                print(shlex.join(command))


if __name__ == "__main__":
    main()
