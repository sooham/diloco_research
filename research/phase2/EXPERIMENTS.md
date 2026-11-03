# Bounded experiment contract

Proposed defaults, 2026-11-02. No experiments are authorized by writing this document. Follow the review gates in [PROJECT_PHASES.md](../../PROJECT_PHASES.md): arrays in Phase 3, training baselines in Phase 4, combined training and local transport in Phase 5. All work below is local to the M1 Pro with 16 GB. No paid resources, pretrained-model downloads or large-model performance estimates are part of this contract.

## 1. Questions and evidence

| Intended finding | Concrete comparison or check | What it cannot establish |
|---|---|---|
| The protocol is internally consistent | Phase 3 exact array traces, missing/duplicate-message cases, snapshot checks | Convergence or speed |
| Forward OSP is constructed correctly | Full coverage equals reference; owned-only residency; full-model evaluation; tiny residual training | Reproduction of supplied paper results |
| Smaller local models can preserve quality with infrequent updates | Combined versus full DiLoCo at the same `H`, paired data/initialization | Superiority to a better full-model synchronization interval |
| Savings survive a fair baseline choice | Combined versus both tested full DiLoCo intervals and OSP at a frozen quality threshold | All possible tuning settings or larger models |
| Local updates and outer momentum matter | Combined `H=1`; holder weight averaging with no outer momentum | A novel optimizer or ResIST reproduction |
| Training-state memory actually falls | Allocation audit plus measured tensor peaks and process/host memory | Large-GPU capacity or throughput |
| Worker transport matches the protocol | Separate local processes with byte counters, matching committed traces | Physical WAN bandwidth/latency or multi-machine scaling |

The primary question is communication at comparable full-model quality. Memory, data, compute and time are distinct reported outcomes. A positive communication finding is possible without a demonstrated process-RSS reduction; a **joint** communication-and-memory result requires the additional memory criterion below.

## 2. Models, tasks and data

### Tiny residual sanity task

Use a width-32 residual MLP: input dimension 16, six same-width blocks `x + W2(GELU(W1(LayerNorm(x))))`, hidden expansion 2, and a two-class output head. Share stem, blocks 0/5, final norm/head; interior masks follow the protocol. Generate 4,096 fixed training vectors and 1,024 separate validation vectors from a seeded standard normal. Label by the sign of `x[0] + 0.5*x[1] - 0.25*x[2]`. Batch 16 per worker. Use this for loss reduction, overfit-a-fixed-batch, checkpoint and assembly tests; do not tune a publication claim on its accuracy. Maximum eight runs, 128 local steps each, two cumulative laptop hours. Coverage-one and unequal-holder tests belong mainly in arrays, not an expanded model-training sweep.

### Small language-model screen

- Six pre-LayerNorm causal Transformer blocks; width 128; four attention heads; FFN width 512 with GELU; learned positions for context length 128; LayerNorm epsilon `1e-5`; no dropout; tied token embedding/output projection; no output bias. A block contains its attention, FFN and two norms. Biases are included in linear layers. First/last blocks, embeddings/positions, final norm and head are shared. Approximate size is 1.2 million parameters; record exact unique counts from the actual implementation before runs.
- Task: next **UTF-8 byte** prediction, vocabulary exactly 256. No learned tokenizer, unknown token, pretrained weights or text normalization. Use [`Salesforce/wikitext`, `wikitext-2-raw-v1`](https://huggingface.co/datasets/Salesforce/wikitext/blob/main/README.md), whose card records train/validation/test splits and CC BY-SA 3.0/GFDL licensing. In Phase 4 pin dataset revision and file hashes, retain attribution and preprocessing manifest; do not put the corpus in Git. The corpus is a convenient small screen, not a representative language-model benchmark suite.
- Concatenate text rows in the supplied order with one newline separator, UTF-8 encode once, and record byte count/hash. Keep official train, validation and test separate. Split official validation at its midpoint **row index**: first half is `tune`, second half is `monitor`; no example or context crosses that boundary. Official test remains unopened for metrics until configurations, target and analysis rules are frozen.
- Produce nonoverlapping segments of 129 bytes: first 128 are inputs and last 128 are shifted targets. Count 128 loss-bearing positions per segment. Drop an incomplete segment; report discarded bytes. Partition shuffled training segment IDs round-robin among four workers, reshuffle per epoch with a recorded seed, and cycle if necessary. All methods see exactly the same ordered batches for a given seed/worker/local-step index. This is a randomized common-data regime, not an intentional non-IID study.
- Two segments per worker per optimizer step; four workers therefore consume **1,024 training target bytes per logical step**. At 2,048 steps, total data consumed is 2,097,152 target bytes. Count repeated exposures if epochs repeat. Different subnetworks seeing a position is not four times as many unique corpus bytes; report both exposures and unique segments.
- Measure mean negative log likelihood in **nats per target byte**, summing loss then dividing by the exact target count. Also report bits per byte (`loss/log(2)`) and byte perplexity (`exp(loss)`); never label it word/subword perplexity. Evaluate deterministic fixed prefixes of 131,072 target bytes from `tune` and `monitor` with the same segment policy. The complete official test is the final report split.

All training workers initially execute sequentially as logical workers on CPU for deterministic reference tests. This reduces simultaneous activation memory; it does not establish concurrent memory/throughput. Phase 5 uses separate concurrent processes for measured host peaks and transport. MPS is optional only after correctness and resource checks; compare every measured arm on the same backend/precision, include transfers, and record exact runtime versions. Do not change model width, worker count or batch size selectively for one arm.

## 3. Minimal matrix and tuning

| ID | Model residency | Synchronization/optimizer | Purpose |
|---|---|---|---|
| R | Full | Averaged gradients, AdamW every step | Full synchronous sanity reference |
| O | Forward OSP, `C=1/2` | Holder-averaged gradients, AdamW every step | Standard OSP reconstruction |
| D8, D32 | Full | Local AdamW + outer Nesterov; `H=8,32` | Full DiLoCo baseline frontier |
| C8, C32 | Forward OSP, `C=1/2` | Same local/outer optimizers; `H=8,32` | Proposed combination |
| C1 | Forward OSP, `C=1/2` | Same combined algorithm, `H=1` | Separates infrequent updates from other algorithm changes |
| A | Forward OSP, `C=1/2` | Holder endpoint averaging, `eta_outer=1,mu=0` | Outer-optimizer ablation |

No intervals of 500 steps are transplanted from much larger papers. `H=8,32` provide enough rounds in this small budget. Use one mask arrangement; variability here is over initialization/data, not a claim of robustness to every mask.

**C32 is the primary combined arm; C8 is a predeclared secondary arm.** Report both, even if C32 loses. A secondary positive result does not replace a failed primary result: it supports an exploratory follow-up under a new frozen contract. Both full-model D intervals remain required comparators for the primary decision. This prevents choosing the favorable combined interval after seeing confirmation results.

Inner learning rate: choose from `{3e-4,1e-3}`, independently for R, O, D and C families. Tune D and C at `H=8`; their `H=32` variants inherit that family's chosen rate, giving both the same restricted tuning opportunity. Other settings stay fixed. Schedule by cumulative local-step index: linear warm-up over 128 steps, cosine decay to 10% of peak at step 2,048. Short tuning runs use the same 2,048-step schedule, not a compressed schedule. There is no LR restart on synchronization. C1 and A inherit C's rate; ablations are untuned and are interpreted accordingly.

Sequence and hard caps:

1. **Resource check:** at most four 32-step LM attempts (R, O, D8, then C32 only after Phase 5 opens **and Q has been frozen**). Inspect actual tensor/RSS/host memory and timings. Abort before allocation would exceed a 10 GiB aggregate project memory ceiling, on sustained swapping, or OS memory-pressure warning. Log the measurement source. If defaults do not fit, revise this contract uniformly; do not silently shrink only the baseline or rent hardware. Before Q is frozen, combined integration checks may inspect finite/nonfinite state and protocol invariants on synthetic fixtures only, not LM quality.
2. **Baseline tuning and target:** R/O/D each get two 256-step trials, seed 0. Select rate by mean of the last two `tune` evaluations, tie goes to smaller rate. Run D8 and D32 to 2,048 steps, seed 0, with the chosen D rate. Freeze the threshold as below **before reading any combined-method quality**.
3. **Combined tuning:** C gets the same two 256-step trials at `H=8`, seed 0, using `tune` only. No additional optimizer sweep if it loses. Learning-rate selection, masks and both `H` values are frozen before confirmation runs.
4. **Confirmation:** O, D8, D32, C8 and C32 each run seeds **1,2,3**, up to 2,048 steps. One R run at seed 1 remains a sanity reference. Each seed pairs identical full initialization and data streams across all methods. Run order rotates across seeds to reduce thermal/order bias; no parallel experiments compete for the laptop.
5. **Two diagnostic ablations:** C1 and A each get one seed-1 run, up to 2,048 steps. A uses `H=32`, matching the primary C32 arm. These are explanations of observed behavior, not independent confirmation of a tuned winner.
6. **Optional overlap diagnosis:** if both `C=1/2` combined arms miss quality while O is stable, permit just three seed-0 diagnostic runs at `C=3/4`: O, C8, C32, with inherited rates. This cannot produce a confirmed positive claim. Any repeated `C=3/4` study requires a revised frozen contract. No additional coverage values or mask search.
7. **Transport/memory check:** two runs total: one D32 and one C32, each 128 steps, seed 1, using four concurrent processes and `C=1` versus `C=1/2` respectively. Both use the same direct local transport and measurement path after deterministic reference traces pass. Include initialization, inner-step, synchronization/staging and evaluation peaks. This supports the primary arm's resource accounting, not another learning sweep. It does not establish a secondary C8 process-memory claim without an additional preallocated/reviewed measurement.

Total LM attempt ceiling per complete study: **40**, including resource checks, tuning, baseline target runs, confirmation, ablations, optional diagnosis, transport and failed/restarted attempts. Planned allocations above use at most 37; remaining attempts are for documented execution failures, not more tuning. A resumed process belongs to its original attempt and retains all consumed time/steps; restarting from scratch consumes another attempt. Cap every LM attempt at 2,048 optimizer steps and two elapsed hours, and all LM work across Phases 4–5 at **24 active laptop hours**, including preparation, tuning/calibration, synchronization, evaluation, checkpointing, failed runs and retries. The tiny residual stage has its separate two-hour cap. No restart resets either study budget. A resource/time cap may leave the study inconclusive. These caps bound future work; they are not throughput predictions or promises that every row will finish. Exceeding a cap requires reviewing a revised contract, not paid provisioning.

## 4. Freeze quality before examining the proposal

Let `L_D8` and `L_D32` be seed-0 full-model **monitor** losses averaged over their last two evaluations (steps 1,920 and 2,048). Require both runs to be finite and the better run to improve monitor loss by at least 0.1 nats/byte from initialization. Otherwise the task has not established a useful baseline; debug or revise, and do not judge the proposal against a collapsed reference.

Freeze `L_ref=min(L_D8,L_D32)` and target **`Q=L_ref+0.02` nats/byte**. The tolerance `epsilon=0.02` means approximately 2.02% higher byte perplexity. It is a proposed engineering screening margin, chosen before outcomes; it is not a published equivalence standard, a user-confirmed numeric target or a powered statistical guarantee. Store the source baseline IDs, full metrics, threshold and analysis revision before accessing combined results. Test data never selects the target.

Evaluate `monitor` only at step 0 and every 128 local steps, always at committed boundaries for all tested `H`. A run reaches `Q` when **two consecutive scheduled evaluations** are at or below `Q`. Charge all work and communication through the second evaluation. This prevents counting a single lucky crossing and includes confirmation overhead. No smoothing, extrapolated crossing, post-hoc easiest target or skipping evaluation traffic. A run that never reaches Q within its token/time budget is right-censored: report `not reached`, with the last measured cost and reason. Never turn its last cost into a successful time/bytes-to-quality value. Unexpected numerical failure is a failure, not a favorable censoring event.

Freeze final checkpoint selection before accessing test metrics: each method/seed uses its step-2,048 committed model (or its last committed model if resource-censored, clearly marked incomplete). Evaluate the official test once per selected checkpoint and report all rows, including failures. No test-based retuning or replacement. For definitive matched-token quality statements require complete endpoints; an incomplete run may still have reached the monitor target but cannot silently substitute a lower-token endpoint.

## 5. Decision rule and uncertainty

Report all paired seed results, mean, sample standard deviation and range. Show paired final test differences `L_C-L_D` for each full-model DiLoCo comparator. For each comparison let `d_s=L_C,s-L_D,s`, `mean_d=mean(d_s)` and `sd_d` be the sample standard deviation across seeds 1,2,3. The quality screen uses the one-sided 90% paired Student-t upper bound **`U=mean_d + 1.885618084*sd_d/sqrt(3)`** (two degrees of freedom). Require `U<=0.02` for both D8 and D32, plus the per-seed guard below. Three seeds and the approximate t assumptions support only a descriptive local screen, not a powered equivalence conclusion. If U exceeds 0.02, quality preservation is insufficiently established; this is not proof of inferiority. Do not widen epsilon after seeing the interval.

**Primary communication feasibility positive in this tested setting** requires C32 to satisfy all of the following. Apply the same tabulated screen to C8 as a secondary finding, without substituting it for C32:

- All three seeds reach Q without numerical/protocol failure, both paired upper bounds satisfy `U<=0.02` nats/byte, and no individual paired endpoint-test difference exceeds `+0.04`. Require complete 2,048-step endpoints for these quality tests. These are descriptive screening rules with the uncertainty limitation stated above.
- For each seed with both D arms reaching Q, compare against the **smaller** bytes-to-Q of D8/D32. Median paired total-application-byte ratio is at most **0.80**, with every paired ratio below 1.0. Both D arms must attain Q in all three seeds for the primary best-tested-baseline claim. If a D arm is censored, report only the narrower comparison with attaining arms and mark the primary decision incomplete. A single same-H win alone supports only the narrower same-H finding.
- Repeat the byte decision under the favorable full-baseline evaluation policy (evaluate resident full model, no snapshot export). Report the result both ways. If savings disappear under that policy, the claim depends on the evaluation deployment and is not an unconditional positive result.

The 20% byte threshold is a proposed useful-effect screen, not inherited from the superseded Phase 1 scheduler target. Report the full quality/communication frontier even when this binary screen fails. The central hypothesis can be negative at these settings or inconclusive under the cap without being disproved universally.

Compare O separately: report each C/O bytes-to-Q ratio and the same 0.80 median/all-ratios-below-1 screen when O attains Q in all seeds. This is a **secondary savings-versus-standard-OSP claim**, not a condition of the primary full-DiLoCo question. If O is cheaper, state explicitly that adding local/outer updates did not improve on OSP in total communication at this target. If O is censored, do not claim a finite savings ratio against it.

**Joint memory result:** additionally require at least **10% lower maximum per-training-worker peak live tensor bytes** than the compared full DiLoCo arm, measured with concurrent processes and including activations, optimizer/reference/staging state, serialization/transport buffers and temporary tensors. The allocated concurrent probe compares C32 with D32 and supports a memory finding for that probe's shapes, backend and phases; it is not a measured concurrent full-run peak. Also report per-process peak RSS and total host peak; do not claim process-level or machine-level savings if those measures do not decrease. Small models may be dominated by runtime overhead. Persistent parameter-state arithmetic alone cannot pass this measured criterion.

Always report total target bytes consumed, estimated training/evaluation FLOPs and elapsed time to Q. A communication win purchased with additional compute/data/time remains a trade-off, stated prominently; do not hide it behind a per-step ratio. No speedup claim follows from a byte-only win.

## 6. Fair data and compute comparisons

Primary quality curves share total training-target-byte counts, architecture, seed, masks within each family, batch size, initialization, precision and data-stream order. The lower number of holders per interior parameter is a real change in effective gradient/data exposure; log `c_j` and do not describe masked training as identical optimization with cheaper communication.

Report a secondary compute-matched comparison at a budget fixed from the implementation's structural FLOP ledger: the estimated training FLOPs required by the `C=1/2` model family for 2,048 steps. Read each method's last scheduled evaluation at or below that budget, and give its actual FLOPs and training bytes. Do not interpolate a fictitious model between checkpoints. The grid may leave slightly different consumed FLOPs; show the difference. No extra data or extended run is granted secretly to the subnetwork model. A later experiment allowing longer subnetwork training must freeze its new data/step cap first.

The FLOP ledger counts actual executed projections, attention matrices, FFN, output head, forward/backward, optimizer and aggregation arithmetic under one convention (multiply-add = two FLOPs). Mark backward estimates and unsupported operators; validate major matrix terms against a profiler where available. Count full-model evaluation compute separately and in total. Do not multiply full compute by mask coverage: shared components and attention/head costs remain. Report observed CPU/device execution time as well as this estimate. Sequential logical-worker elapsed time is a laptop measurement, not parallel throughput.

## 7. Communication, time and artifact accounting

Keep three separate communication measures:

1. **Logical tensors:** sum sizes of mathematical per-holder inputs/outputs. Useful for algorithm inspection; includes local contributions and is not a network total.
2. **Application bytes sent:** exact serialized length of each message crossing a worker/evaluator/coordinator boundary, counted once at the sender, broken down into training tensor payloads, headers/control/scalar norms, snapshot/evaluation, checkpoint/restart and retries. Local in-process copies are a separate counter; in the simulator, label boundary costs as modeled application bytes.
3. **Topology/wire bytes:** transport-observed bytes sent on the measured links/interfaces, including framing and retransmissions, with a stated collection convention. Do not sum send and receive counters as if they were independent transmissions. Loopback counters may count a packet twice; document correction/limitations. Application bytes, network-interface bytes and physical-link traffic are not interchangeable.

For the specified reduce-to-holder then broadcast-of-mean topology, FP32 tensor payload per training round across all senders is exactly

```text
B_round_tensor = 2 * 4 * sum_j (c_j - 1)
```

where `j` ranges over unique scalar parameters, not blocks, and singleton holders contribute zero. Equivalently sum `2*4*(c_component-1)*P_component`. Full DiLoCo has `2*4*(n-1)*P`. With shared fraction `s=P_shared/P` and uniform interior count `c`, the training-round payload ratio is `[s*(n-1)+(1-s)*(c-1)]/(n-1)`. This is not `C`. Full-model assembly on a separate evaluator adds `4P` payload per snapshot, plus metadata, to every arm under the common policy. If already resident full-model evaluation is used, report its lower cost separately.

Headers, barriers, scalar norm exchanges and snapshots are additional. A holder all-reduce using a different topology must supply its own trace/counter; dense all-worker zero padding is charged its actual dense traffic. The chosen worker reducers can create hotspots, so report total sent bytes, maximum bytes by worker, message counts and waiting time; do not infer elapsed time from aggregate bytes divided by a nominal bandwidth.

Measure wall time from start of worker initialization to completion of the confirming evaluation, including synchronization, assembly, evaluation, checkpoint and restart work actually performed. Report data-preparation/setup time separately and add it in a full launch-to-report total. Split compute, transfer, wait and evaluation time where possible without double counting overlap. No artificial network delay is needed for the first learning screen. Later emulation must calibrate bandwidth/latency separately and distinguish injected delays from four workers contending for one laptop.

Per-run artifacts: frozen config/manifest and hashes; commit/runtime/backend; seeds and dataset revision/hash; masks and actual parameter counts; complete attempt status; per-step/round timestamps; per-evaluation loss/counts and checkpoint hash; byte counters by category/worker; tokens/FLOPs; tensor/RSS/host peak; clipping/nonfinite diagnostics; checkpoint file manifest and failure reason. A study ledger also totals tuning, failed and censored work. Publish loss versus bytes, tokens, FLOPs and time; tables give bytes/time/data/compute to Q with censored cells explicit.

## 8. Stop and follow-up gates

- Invariant failure, nonfinite state, missing owner, wrong-version commit, incomplete snapshot or unexplained byte/memory discrepancy: stop the affected study and fix the implementation before judging convergence.
- Full DiLoCo cannot meet the useful baseline gate, or standard OSP reconstruction collapses: diagnose those baselines first. Do not rename a broken baseline a win.
- Combined fails both H values: report the negative/censored results; the optional C=3/4 diagnosis is the only preallocated expansion. Persistent failure ends this configuration's study.
- Quality passes but total savings vanish, shared components dominate, or needed extra training erases savings: the efficiency hypothesis fails at this setting. Do not remove shared components or exclude assembly to rescue it.
- Positive local findings justify preparing a larger experiment proposal, not renting GPUs. Paper claims need broader tasks/scales, enough repetitions for the chosen margin, direct multi-machine measurements for network claims, and a separate novelty assessment. Phases 6–8 still require an agreed spending cap and measured pilot costs.
