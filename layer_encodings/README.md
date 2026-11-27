# CIFAR-100 / ResNet-18 SDP reconstruction

This is a commented PyTorch reconstruction of the **specific public v5** requested
by the user: [Model Parallelism With Subnetwork Data Parallelism](https://arxiv.org/html/2507.09029v5).
It includes genuine `DistributedDataParallel` (DDP), B-SDP, N-SDP and
backward-masked B_b-SDP, with automatic CPU/MPS/CUDA selection. CUDA IPC supports
all four methods on one shared GPU, keeping parameters, gradients, momentum,
owner averaging and backward-weight refreshes in VRAM. Shared-CUDA SDP selects
IPC automatically; exclusive CUDA GPUs use NCCL. CPU/MPS synchronization and
the original DDP all-reduce baseline remain available. Logical workers can also
execute sequentially and average directly on their parameter device.
This is a separate experiment package; it does not change the
historical OSP/DiLoCo implementations, evidence, ledgers or phase authorizations.

**An exact study replication cannot be asserted from the available specification.**
The user confirmed that author code/configurations are unavailable. The known
settings below are implemented; missing choices are explicitly reconstructed.
Synthetic checks establish implementation correctness, not CIFAR-100 accuracy,
GPU memory savings, network savings, or the central OSP+DiLoCo hypothesis.

## Published settings

Sources: [§4.2](https://arxiv.org/html/2507.09029v5#S4.SS2),
[Appendix C](https://arxiv.org/html/2507.09029v5#A3), and
[Appendix H](https://arxiv.org/html/2507.09029v5#A8).

| Setting | Implemented paper value |
|---|---|
| Architecture / classes | ResNet-18 / 100 |
| Workers / local batch / effective batch | 8 / 64 / 512 |
| DDP budget | 200 epochs |
| Normalization | GroupNorm, 2 groups throughout |
| Cosine LR | 0.2 peak, 0.002 floor, 5% linear warmup |
| CIFAR-100 multistep milestones | 30%, 60%, 80%; multiply LR by 0.1 |
| Block coverage sweep | 7/8, 6/8, 5/8, 4/8, 3/8; DDP at 8/8 |
| Assignments | Fixed throughout training |
| Convolution initialization | Kaiming fan-out adjusted to active outputs |

## Fidelity limits and concrete reconstruction choices

These are **assumptions/adaptations**, not claims about the authors' implementation:

| Missing or ambiguous detail | Choice in this package |
|---|---|
| ResNet optimizer, momentum, decay, Nesterov | SGD, momentum 0.9, decay 0.0005 on all trainable parameters, no Nesterov. Appendix D's AdamW concerns Swin and is not imported into the ResNet setup. |
| Exact CIFAR stem / classifier | 3×3 stride-1 stem, no max pool; stage widths 64/128/256/512, two basic blocks per stage; biased 100-way linear head. Full model: **11,220,132 parameters**. |
| Preprocessing | Train: zero-pad 4, random 32×32 crop, horizontal flip with probability 0.5; channel means (0.5071, 0.4867, 0.4408), standard deviations (0.2675, 0.2565, 0.2761). Evaluation: normalize only. |
| Tail batch / epoch definition | Shuffle globally; disjoint rank minibatches; drop incomplete global batches. 97 updates/epoch, hence 19,400 DDP updates. No sample duplication to fill the last batch. |
| Seeds and error bars | Suggested seeds 0/1/2; mask seed 1234+seed. These are not recovered author seeds. Summary reports sample standard deviation, not a claimed match to their error-bar convention. |
| Block transitions | Mask the two-convolution residual branch. Keep shape-changing shortcut projections and their GN shared; retain the final ReLU. Removing a transition's projection would break tensor shapes. |
| N-SDP encoding | Select only internal residual-branch channels: conv1 outputs, GN1 coordinates, and conv2 inputs. Keep block outputs, stem, shortcuts and head full. Select within each of two GN groups. This preserves residual paths and avoids unowned intersections of separately selected input/output channels; the paper does not specify this exact layout. |
| Initialization overlap consistency | Generate a common global initialization, then slice. Scale each N-SDP conv1 by sqrt(8/p), so its variance uses the active fan-out. Overlapping coordinates start identical. Other convolutions use their actual output fan-out. |
| Printed mask-repair loop | Phase 1 fills every row, making the printed underfull-row repair ineffective. Use weighted sampling followed by overfull-to-underfull **column swaps**, preserving every row budget and guaranteeing nonzero, floor/ceil-balanced coverage. Save realized masks. |
| Update ordering | Average gradients over actual holders **before** identical SGD/momentum steps. Never average independently evolved momentum or use local multi-step SGD. |
| Backward semantics | Implement v5's mathematical full-forward, masked-parameter-gradient interpretation. Freeze unowned residual parameters but retain their input Jacobians; refresh unowned weights after every update. This does not implement a stop-gradient/identity-Jacobian shortcut and claims no activation-memory advantage for backward masking. |
| FLOP matching | `--budget-rule coverage` extends B/N schedules by 8/p, matching the stated coverage proxy. Coverage is not exact parameter or FLOP density. B_b uses executed-convolution estimates because its input backward still runs. The paper's loose 1.5× description is insufficient to recover an exact B_b schedule. `--budget-rule conv-flops` instead matches all arms by the documented convolution/linear estimate. Neither is measured hardware FLOP equality. |
| Multistep peak/warmup, cosine warmup endpoint | Multistep starts at 0.2 with no warmup; cosine warmup starts at peak/warmup_steps. These details are not explicit in v5. |
| Evaluation / precision | Assemble the full union of synchronized weights, with no ensemble or residual rescaling. User-requested periodic test monitoring plus endpoint evaluation; no test-based selection. Float32 CPU/MPS/CUDA; CUDA TF32 and cuDNN benchmarking disabled. |

Recovering author code or these missing choices is necessary before describing
the results as an exact reproduction. Changing assumed defaults should create
new runs, preserving their metadata and source fingerprints.

## Environment and quick checks

Use the user's existing environment, **`~/.venvs/ml/`**, rather than creating or
modifying an environment. Local packages are recorded in `requirements.txt`;
each run also records Python, PyTorch, platform, source hash and resolved config.
All commands below run from the repository root.
On an NVIDIA/Linux machine, use that machine's CUDA-enabled PyTorch environment;
the Apple installation itself cannot provide CUDA. No environment is installed
or modified by these scripts.

```bash
~/.venvs/ml/bin/python -m unittest layer_encodings.test_core layer_encodings.test_devices layer_encodings.test_metrics layer_encodings.test_cuda_ipc -v
~/.venvs/ml/bin/python -m layer_encodings.validate
```

The integration validator compares actual two-process Gloo execution with
sequential logical workers for all four methods, checks optimizer momentum,
tests interrupted/resumed DDP and N-SDP, microbatch accumulation, periodic
evaluation, throughput arithmetic, checkpoint-bounded JSON histories, and checks
shared-device execution on MPS/CUDA when available. It uses
small-width generated-image fixtures in temporary directories. See
`validation_cuda_ipc_sdp_local.json` for the latest local checks and source fingerprint.
The shared-buffer test runs three real CPU processes against standard DDP,
including reordered/multiple buckets, uneven accumulation, delayed arrivals,
momentum, and rejection of mismatched parameter orders. This validates protocol
semantics, **not CUDA IPC handles, GPU visibility or cleanup**. SDP checks cover
three ranks with unequal coordinate owner counts, all three variants at masked
and full coverage, SGD momentum, backward-weight refresh, assembled state and
snapshot isolation. `validation_cuda_ipc_local.json` retains the DDP-only report.
`validation.json` preserves the earlier periodic-evaluation implementation report.
`validation_cpu_mps_initial.json` and `validation_devices_initial.json` preserve
earlier implementation reports. **CUDA is not available on the development machine; a passed local
report does not establish CUDA correctness or a measured 12 GB VRAM fit.**

## Automatic placement and a shared 12 GB NVIDIA GPU

`--device auto` (the default) selects CUDA, then MPS, then CPU. Override it with
`--device cpu`, `mps` or `cuda`; an explicit unavailable device fails clearly.
`--engine auto` detects `torchrun` and chooses real distributed processes;
otherwise it uses sequential logical workers. Worker count remains explicit:
the default is eight; `--workers` must match `--nproc-per-node`.

| Detected distributed setup | Execution |
|---|---|
| Enough CUDA GPUs for all ranks | One GPU per `LOCAL_RANK`; GPU-resident DDP/SDP with NCCL. |
| More ranks than visible CUDA GPUs, SDP | All ranks share visible GPU 0; GPU-resident parameters/SGD and masked CUDA IPC averaging. Gloo coordinates only. |
| More ranks than visible CUDA GPUs, DDP | Default baseline: CPU parameters/SGD with Gloo and differentiable GPU compute copies. Select `--reduction cuda-ipc` for GPU-resident DDP. |
| MPS | The same CPU-parameter/Gloo mechanism, with MPS compute. |
| CPU | CPU/Gloo DDP or SDP. |

`--gpu-layout shared` explicitly selects sharing, even when several GPUs are
visible; `--gpu-index` chooses the shared visible device (default 0).
`--gpu-layout exclusive` requires one GPU per process. Use `CUDA_VISIBLE_DEVICES`
to control the visible GPU set.

**NCCL is never used for ranks sharing a GPU.** PyTorch documents that NCCL
requires exclusive GPU access per process and sharing can deadlock.
[PyTorch process-group documentation](https://docs.pytorch.org/docs/2.15/distributed.html#torch.distributed.init_process_group)
The default shared-GPU DDP baseline uses actual DDP around CPU leaf parameters. Every forward copies
those parameters to CUDA through autograd; backward returns gradients to the
CPU leaves, where DDP averages them and SGD updates them. It has extra host/device
transfers and is an emulation of independent GPU workers, not a GPU speedup claim.
Its memory and timing measurements describe CPU-offloaded execution and cannot
reproduce the paper's independent-GPU measurements.

For the **12 GB target**, shared CUDA defaults to microbatches of 4 and a
per-process PyTorch allocator cap of `0.75 / number_of_processes` of device VRAM.
In the default DDP baseline, CPU holds persistent optimizer state and DDP buckets;
CUDA IPC retains those tensors on GPU. Gradient accumulation
preserves 64 images per worker and 512 per update for eight workers; the learning
rate and epoch budget are unchanged. GroupNorm makes this possible without
batch-statistics changes. CUDA contexts, external workloads and allocations
outside PyTorch are not bounded by this cap, so this is a conservative policy,
**not a measured or guaranteed 12 GB fit**. If memory is exhausted, reduce
`--microbatch-size` to 2 or 1; no automatic retries or silent batch changes occur.
`--cuda-memory-fraction` overrides the per-process allocator fraction.

On the NVIDIA machine, use its Python environment to run two synthetic updates
with the full ResNet-18 and eight processes on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
  --master-addr=127.0.0.1 --nproc-per-node=8 \
  -m layer_encodings.train --method ddp --device auto --gpu-layout shared \
  --workers 8 --steps 2 --eval-size 8 \
  --output layer_encodings/runs/shared-cuda-smoke
```

This uses generated images only. For SDP change `--method` to `b-sdp`, `n-sdp`
or `bb-sdp` and set `--active`, for example `--active 4`. To test the NVIDIA path
and save its proof, run the opt-in full-width eight-process check:

```bash
python -m layer_encodings.validate --cuda-12gb-smoke \
  --report layer_encodings/validation_cuda.json
```

The ordinary validator runs small CUDA checks automatically when CUDA exists;
the full-width eight-process check requires the flag above. It records actual
device capacity and each rank's allocator peaks; it does not label a larger
GPU as evidence of a 12 GB fit. No GPU is rented or provisioned by these commands.

`--parameter-storage cpu` can force CPU-owned DDP parameters with accelerator
compute. CUDA SDP requires device storage: its CPU-staged Gloo path was removed.
Distributed MPS retains CPU parameters/Gloo, since CUDA IPC does not support MPS.
`--parameter-storage auto` selects device storage for CUDA IPC and exclusive CUDA.

## GPU-resident DDP and SDP processes on one GPU

Select **`--reduction cuda-ipc`** for GPU-resident DDP or any SDP variant.
`--reduction auto` (default) selects IPC for shared-CUDA SDP and standard
all-reduce otherwise. The previous `--ddp-reduction` spelling remains an alias,
and now applies to SDP too. DDP still uses an actual DDP communication hook;
SDP synchronizes after its local backward. CUDA IPC requires
Linux, at least two ranks on one host, the same visible CUDA GPU and device mapping
in every rank, a native CUDA allocator, and the buffer-free FP32 GroupNorm model.
It rejects CPU/MPS, exclusive-GPU layouts and CPU parameter storage.
Use the native allocator with `expandable_segments` disabled. Unsupported IPC
fails explicitly; the mode never silently falls back to host gradient reduction.

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
  --master-addr=127.0.0.1 --nproc-per-node=8 \
  -m layer_encodings.train --method ddp --device cuda --gpu-layout shared \
  --reduction cuda-ipc --workers 8 --microbatch-size 4 \
  --steps 2 --eval-size 8 --output layer_encodings/runs/cuda-ipc-smoke
```

This command uses synthetic images and downloads nothing. The defaults still
give ResNet-18 width 64, 64 examples per rank, effective batch 512, and the same
optimizer and LR schedule. For SDP, change `--method ddp` to `--method b-sdp
--active 4`, `--method n-sdp --active 4`, or `--method bb-sdp --active 4`.
Existing DDP baseline commands retain standard Gloo/NCCL all-reduce.
`study.py --reduction cuda-ipc --gpu-layout shared --device cuda` applies IPC
to all DDP/SDP cells. Placement metadata and aggregation separate these modes.

The hook publishes each completed gradient bucket into a persistent CUDA input
buffer. Rank zero reads the other ranks' buffers through CUDA IPC mappings,
sums the pre-divided gradients using CUDA tensor operations, and publishes a
shared CUDA result. All ranks copy that result into their DDP buckets and run
their own GPU SGD updates. SDP packs owned gradients into the same global
coordinate layout, zeroing missing blocks/channels, then divides the shared sum
by the **actual number of owners of each coordinate**:

`mean_gradient[j] = sum_r(mask[r,j] * gradient[r,j]) / sum_r(mask[r,j])`

DDP is the all-ones mask case. N-SDP uses fixed channel mappings cached on the
parameter device. Only owners receive reduced gradients and maintain SGD
momentum. B_b-SDP additionally packs owner weights after the optimizer step and
refreshes frozen nonowner weights before the next forward/input backward.
Test-model assembly uses the same GPU owner-weight reduction. SDP makes one
packed reduction per phase, rather than a control barrier for each parameter.
Gloo carries startup handle metadata, bucket/phase-order
checks and barriers; **training gradient payloads never go through Gloo or CPU**.
Weights, gradients and momentum remain GPU-resident across updates. Input batches,
scalar metrics, initial DDP synchronization and explicit checkpoint/export copies
still involve the host; this is not a claim of zero host/device activity.

There is one full-gradient input buffer per rank and one result buffer on rank
zero (about 42.8 MiB per FP32 full-model buffer). Peer mappings alias those
allocations. Extra resident models, gradients, momentum, buckets and activations
also consume VRAM. The existing microbatch and allocator limits apply, including
to rank-zero evaluation. **A 12 GB fit and a speedup are unverified.** This first
implementation waits for CUDA completion around CPU coordination and does not
overlap reduction with backward. Eliminating host payload transfers alone does
not guarantee improved throughput.

Before a long run on NVIDIA hardware, run the synthetic CUDA correctness checks:

```bash
python -m layer_encodings.validate --cuda-ipc \
  --report layer_encodings/validation_cuda_ipc.json
# Additional full-width, eight-process capacity check (two synthetic updates):
python -m layer_encodings.validate --cuda-ipc-12gb-smoke \
  --report layer_encodings/validation_cuda_ipc_full.json
```

The CUDA checks exercise three ranks and repeated IPC buffer lifetimes, compare
GPU gradients/SGD momentum against Gloo DDP, check unequal-owner means and all
SDP variants against CPU/Gloo, then check ResNet state, periodic evaluation,
exact interrupted/resumed CUDA state and per-rank residency for all methods.
The full check additionally runs two updates for **each of the four methods**
at eight ranks/full width and reports actual device capacity and allocator peaks;
a result on a larger GPU does not establish a 12 GB fit. Neither command rents
hardware or downloads data. These CUDA checks have **not** run on the development
Mac. On normal shutdown, imported views are released before their producers;
a rank failure terminates the torchrun job, with no in-process recovery/retry.

CUDA handle/refcount support uses PyTorch's internal `reduce_tensor` and
`rebuild_cuda_tensor` helpers, isolated in `cuda_ipc.py`; rerun CUDA validation
when changing the PyTorch build. See [PyTorch CUDA tensor sharing](https://docs.pytorch.org/docs/2.14/multiprocessing.html#sharing-cuda-tensors)
and [DDP communication hooks](https://docs.pytorch.org/docs/2.14/ddp_comm_hooks.html).

## Short local examples

A short **real DDP** smoke run:

```bash
~/.venvs/ml/bin/python -m torch.distributed.run \
  --master-addr=127.0.0.1 --master-port=29571 --nproc-per-node=2 \
  -m layer_encodings.train --engine distributed --device cpu --method ddp \
  --workers 2 --width 16 --batch-per-worker 2 \
  --synthetic-size 16 --eval-size 4 --steps 2 \
  --output layer_encodings/runs/ddp-smoke
```

Explicit loopback avoids a macOS hostname-resolution failure observed with
`torchrun --standalone`. Gloo may require permission to open local sockets in a
sandbox. Launch only one job per chosen port; change `--master-port` if needed.

A short overlapping-channel run on MPS (use `--device cpu` if unavailable):

```bash
~/.venvs/ml/bin/python -m layer_encodings.train \
  --engine virtual --device mps --method n-sdp --active 4 \
  --workers 2 --width 16 --batch-per-worker 2 \
  --synthetic-size 16 --eval-size 4 --steps 2 \
  --output layer_encodings/runs/n-sdp-smoke
```

For B-SDP or B_b-SDP change `--method` to `b-sdp` or `bb-sdp`. Their `--active`
argument counts active residual branches out of eight; N-SDP uses the fraction
of hidden channels. Width 16, local batch 2 and two workers are **check-only
overrides**. Defaults retain width 64, local batch 64 and eight workers.

MPS is one shared accelerator. Virtual workers execute sequentially and average
their gradients through CPU tensors. A virtual `--method ddp` run is a full-model
gradient reference, **not real DDP**. Use the distributed engine for real DDP;
shared MPS/CUDA modes use CPU/Gloo parameters and accelerator compute as above.
[PyTorch distributed backends](https://docs.pytorch.org/docs/2.15/distributed.html)
and the [MPS backend](https://docs.pytorch.org/docs/2.15/notes/mps.html) describe
these separate execution facilities. Do not compare their timings as if they
were eight independent GPUs.

## CIFAR-100: local files only

**There is no download flag or downloader in this package.** Both dataset
constructors hard-code `download=False`; existing local data are used as provided.
Missing data fail with an explanatory error. The user's explicit permission
is required before anyone downloads CIFAR-100 separately.

Once a dataset is already present, the full DDP command is:

```bash
~/.venvs/ml/bin/python -m torch.distributed.run \
  --master-addr=127.0.0.1 --nproc-per-node=8 \
  -m layer_encodings.train --engine distributed --method ddp \
  --dataset cifar100 --data-root /path/to/existing/cifar100 \
  --full-run --checkpoint-every 1000 \
  --output layer_encodings/runs/ddp-cifar100-seed0
```

For a matching SDP run change method and coverage. Default schedules use the
published settings plus the disclosed assumptions. Eight processes can require
substantial memory and CPU time on a laptop; the bounded synthetic checks are
the completed validation, not a full training run.

Print all 96 suggested commands (two schedules × sixteen configurations ×
three seeds), **without running them**:

```bash
~/.venvs/ml/bin/python -m layer_encodings.study \
  --data-root /path/to/existing/cifar100
```

The matrix is preparation only. No full study, dataset download, rental, paid
execution, or modification of earlier study caps is performed by printing it.
For results already generated:

```bash
~/.venvs/ml/bin/python -m layer_encodings.summarize layer_encodings/runs/study
```

The summary excludes synthetic and incomplete runs, rejects duplicate seeds,
and separates source/config/engine/device/monitoring changes.

## Periodic evaluation, throughput and plotting data

`--eval-every 100` evaluates the **entire test set** after every 100 optimizer
updates; this is the default. `--eval-every 0` restores final-only evaluation.
The requested final step is always evaluated, with no duplicate evaluation if
it already falls on the cadence. Microbatches do not advance the evaluation
counter. For CIFAR-100 this evaluates all 10,000 test images; `--eval-size`
controls only the generated synthetic test set.

For example, add these options to a new training run:

```bash
--eval-every 100 --log-every 10 --output layer_encodings/runs/monitored-run
```

The user-requested monitoring replaces the package's previous endpoint-only
policy. It does not change the optimizer, choose a best-test checkpoint, or
trigger early stopping. All ranks pause together. For SDP, the synchronized
parameter union is assembled; rank zero evaluates the full model with gradients
disabled. Evaluation uses a separate model and preserves training RNG state.

`metrics.json` in the output directory is a single, plotting-ready JSON object,
refreshed atomically at each logging/evaluation boundary:

```text
{
  "schema_version": 1,
  "contract": { ... configuration, source, placement and monitoring ... },
  "definitions": { ... metric units and measurement scope ... },
  "sessions": [ ... original run and any resumed sessions ... ],
  "train": [ ... training records keyed by optimizer step ... ],
  "test": [ ... full-model test records keyed by optimizer step ... ]
}
```

| Training record | Meaning |
|---|---|
| `step`, `epoch_equivalent`, `lr` | Position on the optimizer schedule |
| `train_loss`, `train_top1_percent` | Example-weighted mean across all workers and all updates in the logged window; for SDP these are training-subnetwork values |
| `examples_per_second` | Global training images per second |
| `global_batches_per_second` | Optimizer updates per second |
| `forward_passes_per_second` | Total worker **microbatch model calls** per second; not individual layer calls |
| `estimated_training_tflops_per_second` | Estimated convolution/linear forward+backward operations per second divided by 10¹²; not measured hardware FLOPs |
| `training_window_seconds`, `training_seconds_total` | Window time and cumulative active training time, including history restored from the selected checkpoint |
| `examples_window`, `forward_passes_window`, `window_steps` | Counts behind the rates |
| `examples_consumed_total`, `estimated_conv_linear_training_flops_total` | Cumulative data/compute accounting |
| `memory`, `traffic` | Rank-zero memory and collective counters; retain rank files for per-process accounting |

Rates use the **slowest rank's elapsed training-window time**, between aligned
boundaries. They include data preparation, transfers, forward/backward, training
communication and optimizer updates. They exclude evaluation, checkpoint I/O,
JSON/console logging and metric-only collectives. There is no warmup exclusion;
early windows can include first-use kernel costs. Logging normally occurs every
`--log-every` updates; evaluation, checkpoint and final boundaries also flush a
record, so use `window_steps` when comparing window averages.

Test records contain `test_loss`, `test_top1_percent`, `test_examples`,
`test_forward_passes`, `test_examples_per_second`,
`test_forward_passes_per_second`, `test_forward_loop_seconds`,
`evaluation_seconds`, `evaluation_seconds_total`, and estimated forward FLOPs.
The forward-loop rates include test batching/transfers/loss computation, while
the full evaluation duration also includes assembly/model construction and rank
waiting. Evaluation time is separate from training throughput.

For later plotting with plain Python:

```python
import json

with open("layer_encodings/runs/monitored-run/metrics.json") as stream:
    metrics = json.load(stream)

train_steps = [row["step"] for row in metrics["train"]]
train_loss = [row["train_loss"] for row in metrics["train"]]
images_per_second = [row["examples_per_second"] for row in metrics["train"]]
test_steps = [row["step"] for row in metrics["test"]]
test_loss = [row["test_loss"] for row in metrics["test"]]
```

## Checkpoints and outputs

Each output directory must be new. It contains `metadata.json`, rank-specific
JSONL metrics, consolidated `metrics.json`, endpoint `result.json`, `full_model.pt`, and completed checkpoint
directories. Each checkpoint retains all local weights, optimizer momentum,
step, realized masks, contract and a snapshot of `metrics.json`; its
`complete.json` is written only after all ranks and the history have saved.
Only resume locally generated, trusted checkpoints.

To resume the virtual smoke example from step two to total step four:

```bash
~/.venvs/ml/bin/python -m layer_encodings.train \
  --engine virtual --device mps --method n-sdp --active 4 \
  --workers 2 --width 16 --batch-per-worker 2 \
  --synthetic-size 16 --eval-size 4 --steps 4 \
  --resume layer_encodings/runs/n-sdp-smoke/checkpoint-00000002 \
  --output layer_encodings/runs/n-sdp-resumed
```

Configuration/source/device/placement/microbatch/monitoring changes are rejected. Data order and augmentation
are deterministic functions of seed, epoch and image index. `--steps` is a
total endpoint; it never rescales the planned learning-rate schedule. Resuming
keeps current-session wall time separate from cumulative training/evaluation
durations. The new `metrics.json` carries forward the selected checkpoint's
history and appends new steps without duplication; observations after that
checkpoint in the old run are not imported. Evaluation traffic through the
checkpoint is retained. The cadence remains anchored to the global optimizer
step. Older source-bound checkpoints still require their matching historical
code; this update does not bypass source checks or migrate them silently.

## Measurement boundaries

- SDP reduces **dense zero-padded coordinates** on its parameter device. IPC
  packs the global vector; CPU/Gloo and exclusive CUDA/NCCL stream one global
  parameter at a time. Virtual CPU/MPS/CUDA workers average locally on-device.
  CUDA gradients/weights are never staged through CPU by `Synchronizer`.
  Compact models reduce resident model tensors, but the dense IPC buffers do
  not establish sparse communication savings. B_b counts weight refresh too.
- DDP's standard mean all-reduce hook counts submitted gradient-bucket bytes.
  These and SDP's input-tensor byte counters are **not physical wire bytes**.
  Initialization, control/metric messages, process bootstrap, packet overhead
  and retries are excluded. Evaluation assembly has a separate counter.
- CUDA IPC instead records `training_cuda_ipc_input_bytes` and
  `training_cuda_ipc_reductions` per rank. These count logical gradient/BB-refresh payloads
  published to shared buffers, not measured GPU memory-bus or network traffic.
  Its Gloo training-gradient input counter is zero; control traffic remains
  nonzero and unmeasured. `evaluation_cuda_ipc_input_bytes` and
  `evaluation_cuda_ipc_reductions` count SDP model assembly separately.
  The startup probe is excluded. Logs include parameter,
  gradient and optimizer device names. `session_cuda_ipc_reduction_seconds`
  includes coordination and is already part of training wall time (inside
  backward for DDP; explicit synchronization for SDP). Evaluation is excluded.
- Virtual execution reports zero collective/network bytes. CPU↔MPS/CUDA copies are
  local transfers and are not measured as network traffic.
- Tensor storage is recorded per resident logical worker. RSS is a process
  lifetime high-water mark, includes setup/evaluation, and is not simultaneous
  aggregate memory across ranks. MPS counters are current allocations, not peaks.
  CUDA reports per-process allocated/reserved peaks and current device free/total
  capacity. Per-process peaks need not coincide and exclude CUDA context memory.
  CPU-owned shared-device runs record CPU parameter storage; temporary GPU copies
  are reflected in CUDA allocator measurements.
- Convolution/linear FLOP estimates count one multiply-add as two FLOPs and
  approximate trainable backward+forward as 3× forward, frozen input-backward
  plus forward as 2×. They exclude GN, nonlinearities, pooling, loss, optimizer
  and transport. Always report actual examples consumed and elapsed time too.
- DDP communication occurs inside backward, so its forward/backward timer
  includes that communication. Other modes' explicit synchronization is in
  `session_sync_optimizer_seconds`. These are not equivalent transport timings.

## Code map

- `config.py`: settings, schedule, budget accounting.
- `masks.py`: fixed assignments and local/global coordinate encodings.
- `model.py`: ResNet-18, compact subnetworks, common initialization, compute estimate.
- `data.py`: deterministic synthetic/local CIFAR inputs, no download path.
- `devices.py`: auto placement, CPU-owned accelerator compute, microbatch accumulation.
- `metrics.py`: atomic plotting JSON, explicit throughput units and history snapshots.
- `sync.py`: holder averaging, backward refresh, full-model assembly, counters.
- `cuda_ipc.py`: CUDA handle exchange, shared-buffer GPU sum/mean and DDP hook.
- `train.py`: actual DDP and logical-worker loops, checkpoints, periodic full-model evaluation.
- `test_core.py`, `test_devices.py`, `test_metrics.py`, `test_cuda_ipc.py`, `validate.py`: mathematical, placement, metrics and multiprocess checks.
- `study.py`, `summarize.py`: command matrix and seed aggregation.
