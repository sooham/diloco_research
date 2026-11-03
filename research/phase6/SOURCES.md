# Implementation sources

Checked 2026-11-03. These are engineering sources, not additional research novelty evidence. The two user-supplied OSP manuscripts remain authoritative project references through [OSP_EVIDENCE.md](../phase1/OSP_EVIDENCE.md).

| Source | Use and limit |
|---|---|
| [PyTorch 2.9 CUDA semantics](https://docs.pytorch.org/docs/2.9/notes/cuda.html) | Explicit devices, IEEE FP32 backend settings, synchronization and allocator accounting. Device copies/hashes can synchronize; allocator peaks do not include all driver memory. |
| [PyTorch 2.9 SDPA](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) | Fixed math backend and zero dropout. Different fused kernels can produce different numerical results. |
| [PyTorch 2.9 AdamW](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html) | Native AdamW with explicit foreach/fused settings. |
| [Pinned optimizer implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/optim/optimizer.py) | `_process_value_according_to_param_policy`: noncapturable nonfused `step` is preserved on its saved device while moments are moved to the parameter. Restore from CPU so counters remain CPU scalars; runtime assertions enforce this. The installed 2.9.1 source was inspected directly. |
| [PyTorch reproducibility](https://docs.pytorch.org/docs/2.9/notes/randomness.html) | No cross-platform/CPU-GPU bitwise promise. Fixed numerical tolerance for CPU-GPU checks and strict same-backend restart acceptance. |
| [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/#v291) | Official 2.9.1 CUDA 12.6 wheel support. Exact wheel URL/hash and its dependency metadata are recorded in the environment files. |
| [Official CUDA 12.6 wheel index](https://download.pytorch.org/whl/cu126/torch/) | CPython3.12 Linux x86_64 wheel SHA-256 and small `.metadata` dependency declarations. No multi-GB wheel was downloaded for preparation. |
| [PyTorch distributed backends](https://docs.pytorch.org/docs/2.9/distributed.html) | NCCL build/availability context only. The selected pilot uses holder peer sockets and makes no NCCL-performance claim. |
| [NVIDIA RTX 4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) | Standard RTX4090 memory is 24GB. Listing-specific 48GB claims remain unverified; actual hardware must be inspected. |

The Python 3.12.12 slim-bookworm image digest was obtained read-only from the official Docker registry API. Direct PyPI version metadata confirms the pinned CPU dependencies exist. Neither establishes that this Linux CUDA image has built or executed successfully; that remains an explicit environment/GPU pilot check.

Reviewed project dependencies are `osp_training/{models,engine,data,messages,processes,phase5}.py`, the frozen holder manifest in `osp_diloco/manifest.py`, and the Phase2 protocol. Their source bytes remain unchanged. The new source inventory binds all imported project modules rather than weakening old provenance checks.
