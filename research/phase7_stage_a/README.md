# Single-GPU correctness result

The user authorized the single-GPU Stage A test on their rented instance. **Stage A passed** on 3 November 2026. This is a correctness check, not a model-quality or communication-savings result. Four-GPU Stages B/C were not run.

The frozen 1,239,040-parameter language model used C8, seed 7, with four sequential logical workers on one RTX 4090. Each worker owns 842,496 parameters (four of six blocks, including the two shared endpoint blocks).

| Check | Result |
|---|---|
| CPU reference versus uninterrupted GPU, 16 steps | Passed the frozen `rtol=1e-4`, `atol=1e-5` state comparisons |
| GPU 8 steps, checkpoint/restart, another 8 steps versus uninterrupted 16 steps | Exact state equality passed |
| Model ownership, tied weights and optimizer-device assertions | Passed during execution |
| Supervisor allocation | One session; 27.9153 seconds of its 600-second cap; exit 0 |

The comparison covers parameters, outer anchor/momentum state and native AdamW optimizer state. There were 16 CPU reference steps and 32 GPU steps across the two trajectories. No retry, extra GPU unit suite, test-split access or larger-model experiment occurred. Peak PyTorch allocation was 96,828,928 bytes per worker; the supervisor sampled aggregate process RSS at 6,076,510,208 bytes. These are scoped allocator/process measurements, not a universal hardware requirement.

## Environment and provenance

- Frozen checkout: `9dcfe5a`; freeze SHA-256: `e0eba0bdd9a93605593d88a70ba550eb65c4a9485d86a3aa3d1130ec5aac2878`.
- Dataset manifest: `7e8adbf934a4f763c8a8b99261533788b4717edf636af8667952bc17748b4aaf`; only prepared train/tune/monitor data were transferred.
- RTX 4090, driver 565.77, approximately 24 GB VRAM; Python 3.12.12, Torch 2.9.1+cu126 and the exact frozen CUDA dependency lock. `pip check` passed.
- Reviewed environment adaptation: the rental is an Ubuntu 24.04.5 unprivileged container, not the proposed digest-pinned Debian Python container. An isolated uv-managed Python environment installed the exact Python and dependency versions. No nested Docker, driver changes, frozen source changes, relaxed tolerances or lowered resource minima were used. The original Docker image remains untested.
- After installation the workspace had 79,186,358,272 free bytes. A separate cgroup-v1 check verified ample allocated RAM because the frozen preflight only handles cgroup-v2 limits automatically.

The earlier Ontario instance had only a 32 GiB disk allocation and could not retain the required 30 GiB free after installing dependencies. Its [preparation check](preparation_check.txt) consumed no test allocation. The successful run used the replacement Ireland instance with an 80 GiB disk.

## Retained evidence and limitations

[Report](evidence/report.json), [operational ledger](evidence/ledger.json), and [preflight](evidence/preflight-A.json) record the result. Complete proof checkpoints, logs and operational artifacts are retained locally under `.phase6/`; an export is retained under `.phase6-remote/`. The original ledger must travel with those checkpoints to any later four-GPU run and must not be reset.

Stage A deliberately reports `accounting_complete=false`: it does not measure comparative communication savings. CPU/GPU agreement is numerical tolerance agreement, whereas same-backend restart equality is exact. GPU-specific correctness on four workers using four physical GPUs remains pending. Rental shutdown and billing remain the user's responsibility; process completion does not stop provider billing.
