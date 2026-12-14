# DiLoCo, SDP and combined on two RTX 5090s

Measured on 2026-12-14 UTC using the Blackwell environment at
`/workspace/osp-env`. The original matched commands are unchanged.
The fast paths are opt-in. The measurements below concern training and
full-model validation, with no text generation, holdout or full C4 training.

## Commands

For a bounded check on a fresh server, prepare the 256 MiB English C4
training selection and 8 MiB monitor. This writes only D50, O and C50
profile plans. A matching completed cache is reusable.

```sh
cd /workspace/diloco_research
/workspace/osp-env/bin/python -m osp_gpu.scripts.prepare_methods_profile
make -s diloco-bench STUDY=profile-methods-60m-seed7 LM_PREVIEW=1
```

Choose one benchmark at a time. Replace `60m` with `150m` for the larger
model. Each has a 300-second cap, one session and no data cycling.

```sh
make diloco-bench STUDY=profile-methods-60m-seed7
make sdp-bench STUDY=profile-methods-60m-seed7
make c50-bench STUDY=profile-methods-60m-seed7
```

DiLoCo and combined run one complete 50-update interval. SDP runs eight
updates. Each evaluates at step zero and the endpoint and saves a checkpoint.
`benchmark.json` includes compilation in its training rate. `gpu.csv` samples
the devices every 250 ms. Brief memory spikes may go unsampled.

For an existing [full C4 study](../../FULL_C4.md) with prepared data,
preview the complete plan before launching. These commands only print plans.

```sh
make -s diloco-fast STUDY=full-c4-60m-seed7 LM_PREVIEW=1
make -s sdp-fast STUDY=full-c4-60m-seed7 LM_PREVIEW=1
make -s c50-fast STUDY=full-c4-60m-seed7 LM_PREVIEW=1
```

Omitting `LM_PREVIEW=1` launches the chosen plan with its configured step
and time limits. Use the actual directory name of the matching study.
`LM_MICROBATCH` and `LM_EVAL_BATCH` override per-GPU sizes. `LM_MONITOR=0`
uses the original separate evaluator while retaining tuned training.
Use `make diloco`, `make sdp` and `make c50` for the original matched runs.

| Preset | 60M train | 150M train | Monitor per GPU |
|---|---:|---:|---:|
| DiLoCo | 128 | 48 | 8 |
| SDP | 128 | 64 | 8 |
| Combined | 128 | 64 | 8 |

Each update still consumes 512 sequences per GPU at context 1,024.
The final 32-sequence accumulation pass for 150M DiLoCo is weighted
by its actual size. Each worker compiles the features of its own blocks
and computes tiled linear cross-entropy. Gradients in SDP and outer deltas
in DiLoCo and combined still use their respective holder groups. The
tuned NCCL path reduces each shared tensor in its existing buffer and
skips single-owner reductions. It leaves clipping and AdamW order intact.

## Paired eight-update tests

The throughput comparison used the smaller DDP profile cache with a 128 MiB
training budget and the same 8 MiB monitor. Both versions used seed 7, BF16
FlashAttention, FP32 AdamW, the original schedule and the same masks. The
original settings were eager microbatch 8 and single-GPU monitor batch 1.
For **both** versions we shortened the D and C sync interval to 4 so that
two complete rounds fit within eight steps. O used its normal interval of 1.
Rates divide targets by round wall time for the second D4/C4 round or
SDP steps 3–8. Each monitor time is the step-8 full-model pass over
1,048,576 targets, including model assembly.

| Model | Method | Original targets/s | Tuned targets/s | Gain | Original monitor s | Tuned monitor s | Tuned peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 60M | DiLoCo D4 | 618,258 | 852,697 | 37.9% | 2.160 | 0.401 | 19,545 |
| 60M | SDP | 738,003 | 1,047,763 | 42.0% | 2.384 | 0.425 | 13,959 |
| 60M | Combined C4 | 742,995 | 1,052,222 | 41.6% | 2.185 | 0.587 | 14,363 |
| 150M | DiLoCo D4 | 245,536 | 307,308 | 25.2% | 5.759 | 1.098 | 27,415 |
| 150M | SDP | 366,718 | 475,718 | 29.7% | 6.003 | 1.164 | 20,213 |
| 150M | Combined C4 | 368,347 | 476,436 | 29.3% | 5.797 | 1.158 | 21,057 |

See [paired measurements](paired.csv) for supervised elapsed time including
startup, compilation, monitoring and checkpointing. The 12 jobs consumed
100,663,296 training targets in 448.27 supervised seconds. Repeated jobs used
the same sample. Cold-start overhead matters, particularly for 150M DiLoCo,
where the short tuned job took about one second longer overall.

In additional SDP probes on the 256 MiB selection, microbatch 256 on 60M
reached 1,051,679 targets/s at 26,313 MiB peak. Microbatch 96 on 150M
reached 478,628 targets/s at 28,303 MiB. The differences from the smaller
settings were below 1% across these samples, so the presets retain the
additional memory margin. Neither comparison establishes an optimum.

## Correctness and limits

At a released boundary DiLoCo evaluates the synchronized full replicas.
For SDP and combined, an evaluator on each paused GPU temporarily copies
the shared parameters and receives private blocks from their first holder
by NCCL. Each full model scores a disjoint part of the original monitor
prefix. The coordinator divides the total loss sum by the total target count.
Temporary copies own no optimizer state. Other splits retain the separate
snapshot evaluator.

For all 14 completed eight-step trials the saved payloads were checked for
assigned parameter ownership, equal weights on shared holders, matching
released references and shared outer momentum where applicable. The reported
NCCL operands and socket snapshot payloads matched the expected volumes.
The two monitor passes added 323,346,432 NCCL operand bytes for 60M SDP
and combined, and 1,616,732,160 bytes for 150M. These are included in NCCL
totals and reported separately. DiLoCo required zero monitor broadcasts.
None of these counters measure physical network traffic.

The subsequent 60M DiLoCo D50 check at the deployed settings completed
50 updates, or 52,428,800 targets, in 75.76 supervised seconds. Training
including compilation achieved 834,519 targets/s. Its final monitor took
0.399 seconds. The server disconnected during the 60M combined interval.
Its completion, both 150M H=50 checks and independent rescoring of the
GPU checkpoints could not be verified. The table above uses the completed
short comparisons only. These runs provide no long-run quality or full-cache
throughput guarantee.
