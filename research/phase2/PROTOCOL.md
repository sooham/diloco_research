# Fixed-mask OSP + DiLoCo protocol

Status: proposed, precise enough for a Phase 3 reference harness. Defaults below are project choices. [SOURCES.md](SOURCES.md) identifies the evidence they use and deviations from the manuscripts. This is forward block masking, not backward masking and not an exact OSP reproduction.

## 1. Objects and fixed assignment

- `n=4` workers with IDs `0..3`, unchanged during a run. Each worker receives equally sized batches and performs exactly `H` optimizer steps per round. Gradient accumulation, if later needed, is included in one optimizer step, not counted as additional local steps.
- A component is a named parameter tensor or group of tensors belonging to one residual block. Every parameter, including biases and normalization parameters, has a stable global name and exactly one component. Tied embedding/head weights are one parameter with one storage identity.
- `S_i` is worker `i`'s parameter set; `O_j={i:j in S_i}` and `c_j=|O_j|`. Always require `c_j>=1`. A holder owns the actual parameter and its state, not a dense zero-filled full-model array.
- `x_j[r]` is the common committed value of coordinate `j` at boundary `r`. `w_ij` is its possibly divergent local value. `a_ij,v_ij,t_i` are local AdamW states. `b_j[r]` is the outer momentum, replicated only among holders of `j`.
- Manifest: run ID, config/code hashes, model shape/dtype, ordered parameter names, alias map, masks, holder lists, reducer IDs, initialization seed, data-stream seed, `H`, optimizer settings, byte schema and version. These never change within a run.

Use six residual blocks in both initial model families. Share blocks 0 and 5 and all input/output components. Mask only interior blocks 1–4. The default matrix below gives each worker two of the four maskable blocks, so maskable-block coverage `C=1/2` and every interior block has two holders:

| Worker | Interior blocks |
|---|---|
| 0 | 1, 2 |
| 1 | 2, 3 |
| 2 | 3, 4 |
| 3 | 4, 1 |

The single fallback is `C=3/4`: worker `i` owns interior indices `i,i+1,i+2 mod 4` in the zero-based interior list. Every interior block then has three holders. Coverage-one gives all workers every component. Shared components always have `c_j=n`. Do not use the manuscript's broken repair pseudocode or silently relax a row budget. Explicit masks suffice here; a generic mask generator is unnecessary.

Report actual `P_i=|S_i|`, union parameter count `P`, `P_shared`, holder counts and `q_i=P_i/P`. Neither `q_i` nor communication saving equals `C` in general. Four workers are the smallest default that gives equal two-way interior overlap at `C=1/2`; two workers are allowed only for array tests or memory diagnostics.

An omitted residual block performs the identity map, with no parameters, activations, Adam state or forward computation for that block. Kept blocks keep their original global IDs/order. No residual rescaling, depth-dependent reinitialization, neuron slicing, stochastic depth or mask changes. All models use normalization without running batch statistics. This avoids silently needing to synchronize BatchNorm buffers.

## 2. Initialization and local state

Generate each named parameter independently from a stable hash of `(initialization_seed, global_parameter_name)` using the same documented CPU RNG/initializer. Owners construct only their assigned tensors. A worker's initialization must not depend on which earlier blocks it skipped. Norm scales start at one, norm biases and linear biases at zero, other weights use normal standard deviation 0.02. Full-model baselines use the identical named tensors. Initialize Adam moments/counters and outer momentum to zero. Validate holder hashes and shapes before training.

No pretrained checkpoint or full-model warm-up. The new claim concerns training from a common random initialization. Initialization metadata is counted; no initial model payload is transferred when independent generation is used. Record startup model downloads separately if this changes later.

Each combined-method worker persistently stores owned `w`, committed reference `x`, Adam first/second moments, counters, and outer momentum `b`. `x` and `w` must not alias. No nonowned parameters or optimizer states reside in its training process. Local Adam moments survive synchronization and are neither averaged nor reset. Replacing `w` with committed weights does not replace the parameter objects that the inner optimizer refers to. Adam bias-correction counters continue across rounds.

Default inner AdamW: betas `(0.9,0.95)`, epsilon `1e-8`, weight decay `0.1` on linear/embedding matrices, zero on norms/biases. Learning-rate choices/schedule are in the experiment contract. Local loss is mean next-byte cross entropy over the worker's loss-bearing positions. Clip the owned local gradient vector to L2 norm 1 before each local AdamW step; record clipping frequency. FP32 is the initial arithmetic and transport format; no compression, scaler or mixed precision. Clear gradients each inner step. Disable foreach/fused optimizer variants initially and measure native optimizer scratch rather than treating it as free. Dropout is zero for the local study.

## 3. One combined-method round

At the beginning of round `r`, every owner has `w_ij=x_j[r]` and the same `b_j[r]`, but its own Adam states. All workers begin at the same logical local-step count `s=rH`.

1. Perform exactly `H` local AdamW updates on the worker's predetermined next batches. No parameter, gradient or activation exchange occurs between those updates. Abort on nonfinite loss, gradients, weights or state; do not skip a failed worker or step.
2. For every owned parameter, form **`d_ij = x_j[r] - w_ij`**. Do not reverse the sign, divide by `H`, include nonholders' zeros in the denominator or add weight decay again. This is a model change, not a stochastic gradient.
3. Compute the holder mean **`dbar_j = sum(i in O_j, d_ij) / c_j`**. Use equal weights because each holder consumes the same number of positions. Receive one contribution per holder in stable worker-ID order; sum FP32 with the same order in all reference runs.
4. Update outer momentum and parameters from the **reference**, not from local `w`:

   ```text
   b_next_j = 0.9 * b_j[r] + dbar_j
   x_next_j = x_j[r] - 0.7 * (dbar_j + 0.9 * b_next_j)
   ```

   This is PyTorch-style SGD with Nesterov momentum, dampening zero, no outer weight decay and no outer clipping. At the first round `b=0`, the step is `0.7*1.9*dbar`. This convention matters: silently substituting look-ahead gradients or `x-eta*b_next` changes the algorithm. The full-model DiLoCo baseline uses precisely the same convention. All outer arithmetic initially runs deterministically on CPU FP32.
5. Stage `x_next,b_next`. Finish the global commit barrier described below. After release, set both `w` and the reference `x` to the committed `x_next`, retain each local Adam state, increment `r`, and proceed. Adam counters advanced by `H`; the outer counter advanced by one.

For a singleton holder, use its own `d` without model payload exchange, and still apply the outer update. This does not generally return its locally trained weight because outer momentum and learning rate remain active.

## 4. Worker aggregation and round boundaries

Phase 3 uses simulated messages. The initial Phase 5 transport is reliable local worker-to-worker messaging with the same envelope. An eventual direct network implementation must pass the same tests; an in-process sum is not evidence of network performance.

For each component choose the lowest holder ID as its fixed reducer. Other holders send their delta to that worker; it combines with its own delta and sends the mean back to the other holders. The reducer owns that component and keeps no full union model. All holders apply the identical outer recurrence. Components are handled in global-name order, chunked at at most 1 MiB of tensor payload, with only one incoming chunk per component being accumulated at a time. There is no central numerical aggregator. A bandwidth-efficient holder all-reduce may replace this later only with unchanged math and newly measured transport costs.

An update envelope contains `(run_id, manifest_hash, round, phase, component_id, chunk_id, sender_id, holder_count, shape, dtype, payload_length, payload_hash)`. Expected senders and lengths come from the manifest. Validate all fields and finite payloads before use. Accumulate once. An identical duplicate receives the same acknowledgement and cannot be applied again; a conflicting duplicate aborts. Wrong run, unknown sender/component, future round, stale round after release, or invalid shape/dtype is rejected and logged; reject does not supply a missing expected update. Missing expected updates eventually abort. Never reinterpret a stale message as a current contribution.

The application frame is an eight-byte unsigned big-endian header-length prefix, canonical UTF-8 JSON header (`sort_keys=True`, separators comma/colon without spaces, ASCII escaping, no NaN/Infinity), then exactly `payload_length` bytes. Tensor payloads are contiguous little-endian FP32; hashes are lowercase SHA-256 hexadecimal. Control/scalar frames use the same framing, with a typed `phase` and their explicit metadata/body lengths; zero-payload controls have length zero. No pickle or compression. Every sender counter increments by `8 + encoded_header_length + payload_length` for every transmitted frame, including duplicates and controls. Phase 3 freezes control-message fields and representative encoded fixtures in the protocol manifest before any comparison runs; changes invalidate comparability unless all arms are rerun under the same schema. This defines an executable byte convention without pretending the implementation has already measured it.

Use this simple barrier, with a metadata coordinator allowed:

```text
LOCAL(r) -> REDUCE(r) -> PREPARED(r) -> COMMIT(r) -> RELEASE(r+1)
```

`PREPARED` means the worker has candidates for all its components. The coordinator verifies all fixed workers are ready and holder candidate hashes agree for each shared component, then requests installation. Workers acknowledge installation; only after every acknowledgement does the coordinator issue `RELEASE`. Evaluators and workers accept only rounds with the complete release record. Hashes/acknowledgements contain metadata, not model values. Scalar metrics may be collected, but the coordinator never stores parameter tensors or optimizer moments.

No worker starts the next local round or exposes a candidate for evaluation before release. A timeout, coordinator death, worker departure, hash disagreement or partial commit terminates the entire run. A partial installation is not a valid global snapshot, even if a worker received `COMMIT`. There is no promise of Byzantine tolerance, consensus under partition, quorum progress, retrying with fewer workers or restoring a failed round in place. Timeouts use a fixed simulated deadline in Phase 3; real deadlines are set from resource pilot timings before comparison runs and logged. Resume, added in Phase 4, is only from a previously complete disk checkpoint across all workers.

There is no need to retain pre-round Adam states in RAM because a failed round cannot continue. For safe staging, retain old `x,b` until release and store next weights in the `w` buffer (local endpoint is no longer needed after `d` is formed); use one additional `b_next` tensor. The published snapshot marker changes only at release. Release/checkpoint metadata must identify all expected worker state files; a missing file invalidates the checkpoint.

## 5. Standard OSP and controls

**Synchronous OSP:** same fixed masks/initial weights/data, `H=1`, but communicate local gradients *before* AdamW. For coordinate `j`, reduce to `gbar_j=sum owners(g_ij)/c_j`. Compute one norm over unique coordinates of the assembled averaged gradient (each component reducer contributes its squared norm; workers exchange scalar partial sums), clip at 1, then every holder applies identical AdamW to its common weight. Inner moments and step counters start equal and remain equal among holders. No outer momentum or round-reference copy is needed. Use the same barrier; gradients, scalar norm traffic and metadata count. This is the chosen forward OSP reconstruction.

**Full synchronous control:** the same gradient procedure with all workers holding all coordinates. It should agree with a single reference optimizer over the mean gradient of four equal microbatches, within the stated FP32 tolerance.

**Full DiLoCo:** the combined protocol with `S_i` equal to the full model. This is the coverage-one equivalence test, including inner moments, data order, reference copying and Nesterov initialization.

**No outer momentum control:** same local AdamW and aggregation, but `eta_outer=1, mu=0`; therefore `x_next` equals the holder mean of local endpoint weights. Adam states still persist. This tests whether the outer optimizer contributes; it is not a ResIST reproduction.

**H=1 combined control:** the main local-Adam/outer-optimizer protocol with one local step. It is **not standard OSP**: averaging nonlinear Adam steps with distinct moments is different from applying Adam to the averaged gradient, and it adds an outer optimizer. A test must demonstrate this non-equivalence on unequal toy gradients. With plain SGD inner steps, no clipping/decay/momentum, `H=1, eta_outer=1, mu=0` does match holder-normalized synchronous SGD; test that restricted identity separately.

## 6. Full-model evaluation and checkpoints

Only evaluate released boundaries. At scheduled evaluation boundaries all workers wait before the next local round; the evaluator requests the committed reference `x`, never a mutable local endpoint `w`. Release the evaluation barrier only when evaluation finishes. A separate evaluator requests each unique tensor once from its designated holder, loads all six blocks in their original order, verifies component hashes, and runs the full model with dropout off and no optimizer. Its memory is reported separately and included in aggregate host peak. A training worker must not temporarily become this full-model evaluator for a memory comparison. For consistency, full-model baselines also export one full snapshot to the separate evaluator under the primary comparison. Report an additional favorable-baseline accounting where a full-model worker evaluates its resident model without that transfer.

For synchronous O/R, `x` is the logical committed value in the paused parameter storage; evaluation does not require adding a physical DiLoCo reference copy to those baselines.

No extra averaging, fine-tuning, interpolation or subnetwork ensemble is allowed at evaluation. Preserve tied weights. The cost of the first full-model validation, repeated snapshots, final test and any disk checkpoint is included in end-to-end time; network snapshot/checkpoint transfers count as communication, local disk writes are reported as disk I/O rather than fictitious network bytes. Checkpoint complete owned weights, reference, both Adam moments/counters, outer momentum, data/RNG cursors, scheduler position, masks and released round. An uncommitted local endpoint is not a restartable global checkpoint.

## 7. Correctness and memory invariants

1. Every global parameter is covered, exact row budgets hold, aliases share one state, and no worker stores an unowned trainable tensor.
2. At each release all owners agree on `x,b`; during local training there is no claim of a single current union model. Local Adam moments are deliberately allowed to disagree.
3. Each expected contribution affects one round exactly once; no incomplete round produces a reported model or next-round work.
4. Coverage-one follows the full DiLoCo reference; standard OSP follows gradient-before-optimizer semantics. Singleton/no-momentum/sign tests pass. For independent mathematical FP32 references require elementwise `abs(actual-reference) <= 1e-6 + 1e-5*abs(reference)` on bounded test inputs. Ownership, hashes and repeated identical-arithmetic traces are exact checks, not approximate ones.
5. Evaluation uses exactly the named tensors of one released round. Resuming a valid checkpoint reproduces an uninterrupted trace under deterministic CPU execution.

For worker `i` in FP32, five persistent parameter-sized arrays (`w,x,a,v,b`) give `20 P_i` bytes before gradients. A gradient/delta buffer adds `4 P_i`; safe staged `b_next` adds another `4 P_i`: **up to `28 P_i` bytes** for these named buffers, before activations, framework/optimizer temporaries, serialization copies and transport chunks. Free or reuse autograd gradient storage before constructing deltas; retaining both adds another `4 P_i` and must appear in the ledger. Stream serialization/chunks rather than retaining every sent frame. This is a planning ledger, not a measured total-peak bound. Full DiLoCo gets the identical ledger with `P_i=P`. Synchronous OSP has its own smaller state ledger; it must not be charged unused DiLoCo buffers. Report CPU and accelerator allocations, peak resident process memory, and total unified-memory use without double-counting shared pages. Never infer an OSP memory percentage from paper results or block coverage alone.
