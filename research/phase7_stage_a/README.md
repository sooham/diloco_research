# Single-GPU Stage A: preparation blocked

The user authorized a subagent to execute the frozen single-GPU tests on the already-rented RTX 4080 SUPER instance on 2026-11-03. This supersedes the earlier preparation-only restriction for Stage A only. Stages B/C, additional attempts and provider lifecycle actions were not requested.

The delegated agent and parent performed read-only checks. No environment installation, source/data transfer or training occurred, and no pilot ledger allocation was consumed.

- GPU: RTX 4080 SUPER, 32,760 MiB total, 32,257 MiB free; no compute processes.
- Host container memory limit: 112,203,923,456 bytes (cgroup v1), adequate for Stage A. This was checked separately because the frozen preflight only checks cgroup v2 limits.
- `/workspace` shares a 32 GiB overlay filesystem with 31.88 GiB free. There is no usable larger disk mount. The listing's host storage is not the allocated instance disk.
- The frozen package requires 30 GiB free workspace storage after installing its environment. The missing CUDA/PyTorch dependencies cannot fit in the remaining allowance.
- This is an Ubuntu 24.04.5 container, not a VM. Nested Docker is unavailable. The parent approved installing the exact Python 3.12.12 and pinned CUDA requirements in an isolated environment, once storage is adequate; no frozen source, tolerance or allocation change is permitted by that adaptation.
- System Python is 3.12.3; `/venv/main` Python is 3.12.15. The parent independently verified that this environment lacks Torch, CUDA cuBLAS/cuDNN wheels, Triton, NumPy and PyArrow, so no ready pinned environment can be reused.

See [read-only preparation evidence](preparation_check.txt). The Phase 6 freeze remains `e0eba0bdd9a93605593d88a70ba550eb65c4a9485d86a3aa3d1130ec5aac2878`, unchanged. No GPU correctness result is claimed.

Next action: provide an instance with sufficient allocated disk (64 GiB or more; selecting 80 GB gives comfortable headroom) and its SSH connection. Vast's [FAQ](https://console.vast.ai/faq/) states existing instance disk allocations cannot be resized, so a replacement may be necessary. The user manages stopping/destroying the unused rental and any replacement. No shutdown was performed by the agents.
