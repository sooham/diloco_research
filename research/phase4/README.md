# Phase 4: native CPU training baselines

This phase implements the full synchronous reference **R**, synchronous forward OSP **O**, and full-model DiLoCo **D8/D32**. It establishes a small training pipeline and a baseline quality target. It does not train the proposed combination, measure network traffic, reproduce the OSP paper's headline results, or answer the central communication-at-quality question. Phase 5 must run the baselines and combination through the same measured transport and accounting path.

All prescribed Phase 4 runs completed. Both full DiLoCo baselines learned over 2,048 steps, and the frozen monitor target is **Q = 2.051837249174714 nats per byte**. See [measured results](RESULTS.md) and the exact [target artifact](quality_target.json). This target is a local pilot criterion, not a quality claim for the combination.

The [experiment contract](../phase2/EXPERIMENTS.md) fixes the architectures, masks, data schedule, optimizer and work limits. The implementation lives in [osp_training](../../osp_training), separately from the unchanged Phase 3 array simulator. All runs use four sequential logical workers on CPU, FP32, two CPU threads and one interop thread. This is a laptop measurement, not concurrent throughput or distributed training.

## Reproduce the environment and checks

From the repository root:

```sh
uv venv --python /opt/homebrew/bin/python3.12 .venv
uv pip install --python .venv/bin/python -r research/phase4/requirements.lock
.venv/bin/python -m unittest discover -s tests_training -v
```

The measured environment is CPython 3.12.12, PyTorch 2.9.1, NumPy 2.3.5 and PyArrow 22.0.0 on macOS arm64, Apple M1 Pro with 16 GiB. [requirements.lock](requirements.lock) pins all installed packages. PyTorch 2.9.1 is a deliberate fixed release with a native macOS ARM CPU wheel, not a claim to use the latest release. The build uses Apple Accelerate BLAS and deterministic algorithms. MPS, GPUs, paid resources and external telemetry are unused.

The 21 tests cover named initialization without perturbing the caller RNG; owned block construction; causal attention and tied-weight identity; a mean-microbatch reference for full synchronous AdamW; independent unequal-holder averaging/global clipping; native local AdamW versus a separate double-precision outer-update oracle; retained moments/counters/parameter identity; complete six-block assembly; exact data-stream checkpoint continuation; malformed optimizer/tensor rejection; UTF-8 split/segment policy; equal worker epoch lengths; persistent budget/session behavior; selection/target gates; and rejection of checkpoint/report skew before model loading. Mathematical comparisons use the Phase 2 tolerance; repeated traces and checkpoint continuation use exact hashes.

## Model and optimizer details

Missing interior blocks allocate no module or parameter and execute no operation. Global block IDs remain 0–5. Each named tensor is initialized with a fresh CPU `torch.Generator`, seeded by the first eight big-endian bytes of SHA-256 over compact JSON `[seed,name]`. Matrices use normal standard deviation 0.02, norm scales one, and biases zero. Meta-device construction avoids consuming global RNG. The LM embedding and head are explicitly re-tied after CPU allocation and occur only once in native AdamW state.

O averages gradients among the actual holders before the optimizer. Its shared norm counts each averaged tensor once; squared norms accumulate as CPU float64 scalars in global-name order, then every holder receives the same clipping factor. All holders therefore keep identical weights and Adam states. R uses the same procedure at full coverage. D8/D32 clip each local worker's gradients before native AdamW; at each boundary they average reference-minus-endpoint changes and apply the specified outer Nesterov recurrence. `copy_` resets weights without replacing Parameters or resetting native moments/counters. The first update uses peak LR/128 and update 2,048 reaches 10% of peak; tuning uses the same full-length schedule.

The LM has **1,239,040 unique parameters**. O holds **842,496 per worker** (68.0% of the full model); **445,952 parameters are shared by all four workers**. The four maskable interior blocks have two holders each. The tied head is counted once. The residual MLP has 26,210 full parameters. These counts are not estimates of total process memory or communication savings.

## Dataset and evaluation

[data_manifest.json](data_manifest.json) pins Salesforce/wikitext, `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, original Parquet hashes, UTF-8 hashes, row/byte counts and discarded tails. The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) credits WikiText and records CC BY-SA 3.0/GFDL licensing. Attribution: Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher, and Wikipedia contributors. No corpus is committed.

```sh
.venv/bin/python -m osp_training.run --prepare
```

Only train and validation are downloaded. Validation is split at row 1,880 before newline joining and UTF-8 encoding. Each split independently forms nonoverlapping 129-byte segments with 128 shifted targets. Train contains 84,895 complete segments; seven shuffled tail segments per epoch are unused so all four workers advance epochs together with equal full batches. Every method receives the same seed/worker/step batches. Tune and monitor each evaluate exactly 131,072 target bytes. Official test is neither downloaded nor evaluated in Phase 4.

Evaluation constructs a separate full six-block model from a complete committed boundary, preserves ties and verifies released hashes. Loss is summed cross entropy divided by the exact target count; bits and perplexity are explicitly byte-based. No subnet ensemble, interpolation or extra training is used.

## Bounded commands and persistence

Each command starts one attempt in a fresh process. The [ledger](ledger.json) keeps failed/interrupted work and enforces the residual eight-attempt/two-hour cap, LM 40-attempt/24-active-hour study cap, and per-attempt limits. Memory checks use macOS pressure, swapout deltas, current RSS and process peak RSS; normal historical swap usage alone does not abort a run. Initial allocation uses a conservative two-GiB forecast. The initial preparation charge is conservative (the implementation-base commit time minus 15 minutes); it is retained rather than reduced after observing runtimes. Subsequent active sessions include preparation and review time; close them when work ends so days between phases do not consume active hours.

```sh
.venv/bin/python -m osp_training.run --kind residual --arm O --steps 128
.venv/bin/python -m osp_training.run --kind lm --stage resource --arm R --steps 32
.venv/bin/python -m osp_training.run --kind lm --stage tuning --arm D8 --steps 256 --lr .0003
.venv/bin/python -m osp_training.summarize select
.venv/bin/python -m osp_training.run --kind lm --stage target --arm D32 --steps 2048 --lr .001
.venv/bin/python -m osp_training.summarize freeze
.venv/bin/python -m osp_training.run --close-session
```

The target command must use the selected D learning rate, which is checked before freezing Q. `select` requires the two specified rates for each R/O/D family, common data/source/runtime, and distinct tune evaluations at steps 128/256. `freeze` requires complete D8/D32 endpoints with the selected rate, common source/data, finite monitor evaluations at 1,920/2,048, and at least 0.1 nats/byte improvement from initialization. Q is the lower baseline mean plus 0.02. The frozen artifact records the source IDs, full monitor metrics, dataset, runtime and analysis/contract hashes.

Checkpoints contain all four native worker states, owned references/momentum where applicable, native Adam parameter groups/moments/counters, RNG, data cursor and scheduler position. Files are hashed and fsynced in a temporary directory; the complete directory is atomically renamed. Loads use `weights_only=True`, exact source/runtime checks, shape/dtype validation and exact optimizer association/settings. Only complete boundaries can resume. Cross-runtime or cross-source checkpoint compatibility is not claimed.

For an interrupted process, retain the same attempt ID:

```sh
.venv/bin/python -m osp_training.run --reconcile-id ID   # only if a dead process left status running
.venv/bin/python -m osp_training.run --resume-id ID
```

Resumption retains elapsed time, consumed steps, data position and prior peaks; discarded work still consumes the allowance. Metrics newer than the durable checkpoint move to `discarded_evaluations`, preserving incurred cost while excluding them from learning-rate/target selection. A deliberately interrupted residual run used `--stop-after 64`, then resumed to 128 in a second process. Its final complete state hash exactly matched the uninterrupted R run. Six residual attempts were used, including the preliminary R and fixed-batch check.

If a process dies after a new checkpoint becomes durable but before its report is written, the checkpoint/report pair is incomplete research evidence. The runner rejects the skew before loading or training, marks the attempt failed, and retains recorded costs and the consumed-step/time charge. Missing metrics and detailed costs are not reconstructed, and such an attempt cannot resume or calibrate Q. A regression test exercises this path without training. This guard was added after calibration; none of the measured attempts encountered the skew.

Each report's `commit` is the base checkout present when the experiment ran, before this implementation was committed. Exact source hashes and local source snapshots identify the then-uncommitted code. All six tuning and both target runs used the exact source preserved in **calibration code revision `fe97f9d844109d251d6b0d28ec4b4d6710fe0670`**. Resource pilots may carry earlier bookkeeping-source hashes. The final runner adds the reviewed fail-closed recovery guard after that revision; model, optimizer, data and analysis code are unchanged. Because checkpoint loads verify all source hashes, retained calibration checkpoints must be loaded using that exact revision or their source snapshot, with the recorded runtime. The current runner intentionally rejects their older provenance. Use a separate checkout of the calibration revision to inspect old checkpoints; do not weaken provenance validation.

Compact reports are in [results](results), including configs, manifests, evaluation counts/losses, clipping, named tensor inventories, CPU times, resource samples, checkpoint hashes and modeled payload totals. Per-step logs, exact per-attempt source snapshots, full checkpoints and the corpus live under ignored `.phase4/`. The first preliminary R predates final bookkeeping; its exact source snapshot is retained locally, and it is not LM calibration evidence. Later source snapshots preserve both training files and unchanged imported Phase 3 files.

The [evidence index](evidence_index.json) hashes committed reports, canonical configs/manifests, the dataset/selection/target artifacts, retained checkpoint manifests and step logs. The generator excludes itself, its output, and mutable review/budget/status documents:

```sh
python3 research/phase4/evidence.py
python3 research/phase4/evidence.py --local
```

The first command checks committed evidence; the second additionally checks local worker files and source snapshots. These are integrity checks, not a substitute for numerical correctness tests.

## Limits and Phase 5 handoff

Payload formulas are labeled **modeled tensor payloads**. Application bytes and wire bytes are null: headers, control frames, norm scalars and actual transport are not implemented here. No Phase 4 estimate may be compared to measured combined-method traffic as a savings result. R/O/D must use the same Phase 5 measurement path as the combination, including the favorable full-baseline resident-evaluation accounting.

Boundary tensor inventories are real named allocations, not peak live tensors. Process RSS covers all four sequential workers, evaluator and observed scratch. Host occupancy includes unrelated applications and is sampled, not attributable project memory. No concurrent worker-memory or process-memory reduction is established. FLOP estimates count executed projections, dense attention matrix terms, FFN and head, estimate backward/optimizer/aggregation, and list unsupported operators. Resource pilots compare the major linear forward terms with the native profiler; full CPU time is measured separately.

The phase's evidence supports baseline construction, learning and persistence. Combined-method quality, communication-to-Q, three-seed confirmation, final test metrics, actual worker transport, concurrent memory peaks and the central feasibility decision remain Phase 5 work. No result here establishes novelty or large-model behavior.

API references: [AdamW](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html), [determinism](https://docs.pytorch.org/docs/2.9/notes/randomness.html), [safe checkpoint loading](https://docs.pytorch.org/docs/2.9/generated/torch.load.html), and [causal scaled dot-product attention](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html).
