# Can overlapping subnetworks reduce DiLoCo communication at comparable language-model quality?

**An experimental study of two 12-block Transformers on English C4**  
Research report for principal-investigator review · 15 December 2026 · Stages A–D complete · Stage E complete at 150M

> **Evidence through 15 December 2026 at 10:22 Mexico City time.** The report covers 44 screening and confirmation runs, their 24 holdout evaluations and all 12 longer runs at 150M. The 400M extension has no completed results in this snapshot. [Frozen report sources](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports) · [Full B–E design](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/RESEARCH_PLAN.md) · [Numerical evidence](data/runs.csv)

## Abstract

We trained two causal Transformers with 151.2 million and 388.9 million parameters on bounded selections of English C4. Four GPUs either trained full copies of the model or trained different, overlapping subsets of its 12 blocks. We asked whether smaller updates could save at least 20% of modeled training communication after allowing full-model DiLoCo to synchronize less frequently. The comparison also required acceptable training compute, data consumption and held-out quality.

Both single-seed screens selected 50% coverage with synchronization every 200 local updates. Across three new paired seeds, this configuration reduced median modeled training transfer to a common validation threshold by **28.9% at 150M and 27.9% at 400M**. At the selected checkpoints, full DiLoCo achieved lower held-out loss in all 18 paired comparisons. Against the cheapest reference, the mean deficits were **0.0968 and 0.0448 nats per token**. Both exceeded the study's allowance. Much of the gap was already present on the validation monitor at stopping.

At the four fixed communication budgets in the two screens, 75% coverage gave the lowest loss, with extra training data and one run-supervision caveat. In the longer 150M study, full DiLoCo synchronizing every 400 updates was the cheapest reference at all five quality targets. All four full-model configurations reached the primary late target. None of the eight combined configurations reached it by 10,000 updates. **The 50% strategy failed independent confirmation at both sizes.** The longer study shows how the target loss and the choice of reference interval affect the apparent benefit.

## Introduction and guide to Stages A–E

Four GPUs train a language model to predict the next token of English C4 web text. Both model sizes use 12 Transformer blocks in sequence. In **DiLoCo**, each GPU trains a full copy for several local updates before the workers exchange changes to the weights. In **subnetwork data parallelism (SDP)**, different workers train overlapping subsets of the blocks. Combining the two lets workers exchange smaller updates less frequently. If the assembled model learns more slowly, extra rounds of communication can erase the savings.

The study asks how many bytes it takes to reach a given **full-model validation loss**. Lower loss means better predictions. We call a fixed loss threshold **Q** and require two consecutive scheduled scores at or below it. Reaching Q establishes a common stopping rule. The independent holdout test then asks whether prediction quality at those checkpoints is close enough. Each reported communication saving uses a model of tensor transfer. Section 3 explains what this measure counts.

### What each stage contributes

A **seed** controls random choices such as initialization and the order of training examples. Using the same seed across methods allows a paired comparison. Using new seeds in Stage D tests whether the selected configuration works again.

| Stage | Experiment | How its results are used |
|---|---|---|
| **A · Verify** | Four small correctness tests and eight short probes on four GPUs, seed 17 | Check synchronization, restart, full-model reconstruction, memory and accounting. Probe scores stay out of calibration. |
| **B · Screen 150M** | 11 runs, seed 101, two training shards of C4 | Use three full-model runs to set the 150M target. Compare six combined configurations and two synchronous controls. Select one combined configuration for confirmation. |
| **C · Screen 400M** | 9 runs, seed 101, the same two shards | Repeat the nine infrequently synchronized configurations at 400M. Set a separate loss target and select a candidate for this size. |
| **D · Confirm** | 24 fresh runs on the same two shards, using seeds 202, 303 and 404 | For each size and seed, compare the selected candidate with three full references. Score the 24 chosen checkpoints once each on held-out C4. |
| **E · Extend** | 12 runs per size planned, seed 101, four training shards and 10,000 updates per run | Add a longer interval and five targets, Q1 through Q5. Q4 is primary. The 150M results are complete. This separate experiment leaves the Stage D selections unchanged. |

### How to read a run ID

**Coverage** is the fraction of the 12 blocks trained by each GPU. The size labels **150M** and **400M** refer to approximate full-model parameter counts. The letter in a screening ID names the stage. The number identifies a configuration within that stage. The column gives **H**, the number of local updates between synchronizations. Each cell below names a run or, for Stage E, a configuration planned for each model size.

| Stage | Coverage and method | H50 | H100 | H200 | H400 |
|---|---|---|---|---|---|
| B / C | 100% · full DiLoCo, 12 blocks | B1 / C1 | B2 / C2 | B3 / C3 | — |
| B / C | 75% · combined, 9 blocks | B4 / C4 | B5 / C5 | B6 / C6 | — |
| B / C | 50% · combined, 6 blocks | B7 / C7 | B8 / C8 | B9 / **C9** | — |
| E | 100% · full DiLoCo, 12 blocks | E1 | E2 | E3 | E4 |
| E | 75% · combined, 9 blocks | E5 | E6 | E7 | E8 |
| E | 50% · combined, 6 blocks | E9 | E10 | E11 | E12 |

For example, **C9** is the 400M combined run in which each GPU trains six blocks and synchronizes every 200 updates. To isolate the effect of coverage at that interval, compare it with **C6** (nine blocks) and **C3** (all 12). **B9** is its 150M counterpart. The two additional 150M controls synchronize every update. **B10** uses full-model distributed data parallelism (DDP) and **B11** uses 50% SDP.

In the run table, **C4** means the fourth Stage C configuration. **English C4** always means the text dataset.

The ledger entry `D-C-202-C9` means a new Stage D run using the Stage C model size, seed 202 and the C9 configuration. In the extension, `E-150M-11` is shortened to **E11** when the size is clear. Adding H400 changes the numbering, so E11 has the same coverage and interval as B9 and C9. Every extension run starts from step zero.

Sections 1–3 explain the model, data and comparisons. Sections 4–6 compare the screens. Sections 7 and 8 report confirmation and the longer experiment. Sections 9–10 discuss limitations and conclusions. The appendices contain the checkpoint ledger, original plots and reproduction instructions.

## 1. Models and dataset

### 1.1 What is being trained?

The task is next-token prediction. A segment contains 1,025 consecutive token IDs. The model sees the first 1,024 positions and predicts the last 1,024, shifted by one. A causal attention mask prevents a position from reading future tokens. For each target, the model assigns a probability to the correct next token. We average the negative natural logarithm of this probability across scored targets. The result is **loss in nats per target token**, where lower is better. Perplexity is the exponential of this loss. A difference of +0.02 nats corresponds to about 2.02% higher perplexity at the same tokenizer.

Both models are decoder-only Transformers. An embedding maps each token ID to a vector. Each of 12 residual blocks applies pre-normalized multi-head self-attention, then a pre-normalized gated feed-forward network. A final RMS normalization precedes the vocabulary projection. The projection shares weights with the input embedding. Rotary position embeddings (RoPE, base 10,000) encode order in the attention queries and keys. There is no learned position table. The projections have no bias and the attention dropout probability is zero.

![One pre-normalized decoder block. Attention uses rotary queries and keys and a causal mask. A gated feed-forward layer follows. Each sublayer adds its input back to its output.](figures/01-transformer.png)

*Figure 1a. One of the 12 decoder blocks. Each row starts with root mean square normalization (RMSNorm). A residual path carries the input around that row and adds it back at the plus sign. Every worker that owns the block runs both rows. A worker that skips the block passes x through unchanged. Full-model evaluation runs all 12 blocks.*

In the first row, each token's **query** (Q) is compared with the **keys** (K) of the positions it may read. The resulting attention weights mix the **values** (V) across those positions. Here Q is an attention vector. In the experiment tables Q denotes a loss threshold. The second row operates separately on each position. Its SiLU activation transforms the gate, which scales each channel of the value branch before projection back to the model width. The two additions preserve the shape of the input, so a worker can omit an entire block without changing the input shape expected by the next block.

| Property | 150M | 400M |
|---|---:|---:|
| Exact unique trainable parameters | 151,181,184 | 388,929,024 |
| Transformer blocks | 12 | 12 |
| Residual width | 896 | 1,536 |
| Attention heads × head dimension | 16 × 64 | 12 × 128 |
| Concatenated attention width | 1,024 | 1,536 |
| SwiGLU intermediate width per branch | 2,432 | 4,096 |
| Packed gate and value output width | 4,864 | 8,192 |
| Context / vocabulary | 1,024 / 32,000 | 1,024 / 32,000 |
| Shared token weights and final norm | 28,672,896 | 49,153,536 |
| Unique parameters in one block | 10,209,024 | 28,314,624 |

Two implementation details matter for replication. At 150M the attention projection maps 896 residual channels to 1,024 attention channels. Also, the catalog's nominal MLP ratio of four is a parameter-budget convention. The gated branch width is 8/3 times residual width rounded upward to a multiple of 128. The two branches are projected together, one passes through SiLU, their outputs are multiplied elementwise, and a final projection returns to the residual width. The shape calculations above follow the [model implementation](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/models.py) and [parameter shapes](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/ownership.py).

### 1.2 English C4 and separation of data roles

The study uses English text from the pinned **allenai/c4** revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`. A T5-Small SentencePiece model with 32,000 vocabulary entries tokenizes the text with end-of-sequence insertion. Its revision is `df1b051c49625cf57a3d0d8d3863ed4d13564fe4`. The tokenizer hash and exact file selections are in the [two-shard manifest](data/B-manifest.json) and [four-shard manifest](data/E-manifest.json).

| Data role | English C4 files | Prepared selection | What the experiment used |
|---|---|---|---|
| B, C and D training | Train 00000–00001 of 01024 | 712,635 rows, 359,915,374 token IDs | 351,136 packed segments, 359,530,496 usable training targets |
| E training | Train 00000–00003 of 01024 | 1,425,269 rows, 720,393,633 token IDs | 702,823 packed segments, 719,650,816 usable training targets |
| Monitor | Validation 00000 of 00008 | First 8 MiB of source text, 1,910 segments | Fixed first 512 segments for each scheduled full-model observation |
| Tuning reserve | Validation 00001 of 00008 | First 8 MiB, 1,910 segments | No tuning in the reported comparisons |
| Holdout | Validation 00002 of 00008 | First 8 MiB, 1,900 segments | Fixed first 512 segments, scored once per frozen D endpoint |

The experiment samples bounded prefixes of the corpus. A split's last source document can be truncated at the byte limit. Prepared token counts include IDs lost to packing and the one-token prediction shift. A **training target** counts one predicted token. A full-model observation covers 512 × 1,024 = **524,288 targets**. Training and validation use separate files. The validation files are a division made for this study, with one split reserved for monitoring and another for the final test. A fresh training seed does not produce a fresh validation corpus.

C4 stands for the Colossal Clean Crawled Corpus. Each row stores web text. The model predicts subword units learned by the existing tokenizer, so an example containing 1,024 tokens generally differs in length from an example containing 1,024 words.

The [sampler](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/data.py) shuffles blocks of 65,536 packed segments and their internal order using the seed. Workers receive disjoint positions within each global update. Paired arms see the same prefix of training examples at equal step counts within the same cache and seed. Cycling is disabled. Different arms and seeds can reuse corpus material across separate runs. Changing cache length can change the permutation, so E restarts at update zero. We do not concatenate its curves with B or C.

### 1.3 What counts as one update?

All jobs used one four-GPU host with four NVIDIA GeForce RTX 5090s, one worker per GPU and one job at a time. An effective local batch contains 16 sequences. A global step means every worker completed one optimizer update. It contributes **4 × 16 × 1,024 = 65,536 training targets**. This is a small-batch screen relative to the project's older 512-sequence-per-worker preset. The smaller batch changes the number of weight updates per token.

| Common setting | Executed value |
|---|---|
| Local microbatch | 16 sequences at 150M, 8 at 400M with two accumulated microbatches |
| Numerics | BF16 arithmetic under autocast, FP32 parameters, optimizer state and synchronized tensors |
| Inner optimizer | AdamW, betas 0.9 and 0.95, epsilon 10⁻⁸, matrix decay 0.1, vector decay 0 |
| Gradient clipping | Norm limit 1.0, applied locally for DiLoCo and combined, after gradient averaging for synchronous controls |
| Learning rate at update *u* | 0.0004 × min(*u*/1,000, 1), starting at 0.0000004 and constant from update 1,000 |
| Outer update | Nesterov, learning rate 0.7 and momentum 0.9 for DiLoCo and combined |
| Execution | Flash attention, compiled local features, fused cross-entropy, NCCL collectives and evaluation microbatch 4 |
| Recorded stack | PyTorch 2.9.1+cu128, CUDA 12.8, NCCL 2.27.5, driver 615.71.09 |

**Protocol history.** The executed amendment followed inspection of earlier seed-101 data. It ranks training costs alone, uses local-update warmup with a constant learning rate thereafter and reconstructs partial models on one evaluator. The earlier cosine schedule and compute-normalized warmup are absent from these trajectories. Equal tokens imply equal learning-rate progression. At equal compute a cheaper step can finish warmup sooner. These changes preclude isolating the effect of any one amendment from a comparison with the superseded experiments. This report uses only the replacement trajectories and their subsequent extension. [Frozen A–D plan](https://github.com/sooham/diloco_research/blob/a6d9b60675beb16807cde1300a1c1fb0273920cb/osp_gpu/RESEARCH_PLAN.md) · [Executed rules](data/rules.json)

## 2. Why combine subnetworks and infrequent synchronization?

The name **DiLoCo** refers to distributed low-communication training. A worker can communicate less often, send fewer tensor elements per synchronization, or combine both strategies. Each strategy can also change how quickly the model learns. We therefore ask how much communication buys a given **full-model** loss. An **arm** is one combination of model size, method, coverage and synchronization interval. A **trajectory** is one arm's sequence of observations under one seed.

### 2.1 Four methods and the meaning of H

| Method | What each worker trains | What is synchronized | Frequency |
|---|---|---|---|
| Distributed data parallelism (DDP) | All 12 blocks | Gradients over all workers | Every update |
| Subnetwork data parallelism (SDP) | Six selected blocks in the B control | Gradients over holders of each tensor | Every update |
| DiLoCo | All 12 blocks | Changes since the previous synchronized weights | Every H local updates |
| DiLoCo + SDP, called **combined** | Nine or six selected blocks | Changes among holders of each tensor | Every H local updates |

H200 means that each GPU takes 200 local optimizer steps before one synchronization. The project uses SDP for the overlapping subnetwork implementation. The [project's OSP evidence audit](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/research/phase1/OSP_EVIDENCE.md) distinguishes the source manuscripts and their claims. The results below concern this implementation.

For a tensor, let *x* be its last synchronized value and *wᵢ* its value after local training on worker *i*. The workers that own this tensor are its **holders**. They average the changes *x − wᵢ* to obtain *g*. Each holder then applies the same outer update, with momentum buffer *b*.

```text
g       = mean over holders of (x − wᵢ)
b_next  = 0.9 b + g
x_next  = x − 0.7 (g + 0.9 b_next)
```

Local AdamW moments persist on each worker. They are never averaged between holders. A synchronous gradient control uses a different update rule from this outer optimizer, even if synchronization is frequent. [Optimizer and synchronization code](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/algorithms.py)

### 2.2 What 50% coverage actually means

Coverage is the fraction of the **blocks** held by each worker. A missing block acts as the identity on that worker's forward path. Every block still trains somewhere. The masks are fixed across seeds, intervals and corresponding controls. Every worker also holds the embedding, tied output weights and final normalization.

![Actual worker-to-block assignment at full, 75% and 50% coverage](figures/01-masks.png)

*Figure 1b. Block assignments across the four workers. For example, worker 0 at 50% executes blocks 1, 2, 3, 7, 10 and 11 in that order. The other workers supply the six missing blocks during full-model reconstruction. The assignments balance ownership counts, but different holders can send different inputs into the same block.*

| Coverage | Blocks per worker | Workers per block | Shared blocks per worker pair | Missing on worker 0 |
|---|---:|---:|---:|---:|
| Full | 12 | 4 | 12 | 0 |
| 75% | 9 | 3 | 6 | 3 |
| 50% | 6 | 2 | 2 | 6 |

Full-depth evaluation measures whether the separately trained blocks work in sequence. At a synchronized state, full DiLoCo replicas score disjoint monitor slices. For a partial model, worker 0 copies its own synchronized weights and receives each missing tensor once from a designated holder. It evaluates a temporary 12-block model on the entire monitor prefix and discards it. Additional subnetwork slice scores are diagnostics. They cannot substitute for the full model on the target.

Before screening, [Stage A](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_a/README.md) passed four small configurations and eight probes. Full-coverage combined and DiLoCo H50 had identical released state hashes and losses. The two partial restart checks were exact. Independent reconstruction differed by at most 0.00048 nats/token within a 0.002 tolerance. These tests support numerical and accounting correctness. Their seed-17 losses do not enter calibration.

## 3. Comparisons, units and numerical targets

### 3.1 Distinguishing cost measures

For a synchronized FP32 tensor of size *s* bytes held on *k* workers, the idealized reduction and redistribution costs **2(k−1)s**. The training operand counter instead sums the input tensor sizes submitted to NCCL, **ks**. For four holders the two measures are 6*s* and 4*s*. For two holders they are both 2*s*. Reducing holder count therefore changes the relation between submitted operands and idealized payload. Neither measure establishes traffic on physical PCIe or inter-machine links.

For *S* steps, the training payload is the sum over tensors per round multiplied by the number of completed rounds, floor(*S* / *H*). Synchronous controls add a scalar gradient-norm reduction, 48 modeled bytes and 32 operand bytes per update. Training budgets exclude validation, reconstruction, extra diagnostic passes, initialization, sockets, checkpoint coordination and holdout evaluation. Section 6 examines a second convention that adds reconstruction. All GB are decimal (10⁹ bytes). GPU memory uses binary GiB.

| Size | Coverage | Parameters per worker | TFLOPs per step at H100 | Modeled GB per sync | Operand GB per sync | Rebuild GB per monitor |
|---|---|---:|---:|---:|---:|---:|
| 150M | 100% | 151,181,184 | 69.3434 | 3.628348 | 2.418899 | 0.000000 |
| 150M | 75% | 120,554,112 | 54.8266 | 2.648282 | 1.928866 | 0.122508 |
| 150M | 50% | 89,927,040 | 40.3098 | 1.668216 | 1.438833 | 0.245017 |
| 400M | 100% | 388,929,024 | 167.7864 | 9.334297 | 6.222864 | 0.000000 |
| 400M | 75% | 303,985,152 | 130.6725 | 6.616093 | 4.863762 | 0.339775 |
| 400M | 50% | 219,041,280 | 93.5585 | 3.897889 | 3.504660 | 0.679551 |

FLOPs are estimates of floating-point operation counts. A TFLOP is 10¹² operations and a PFLOP is 10¹⁵. The [estimator](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/metrics.py) counts matrix multiplications for active blocks, dense attention and the tied output projection. With aggregate forward cost *F*, aggregate owned parameters *A* counting replicas and unique parameters *P*, the local-update estimate is *S* × (3*F* + 16*A*) + floor(*S* / *H*) × (8*A* + *P*). For the gradient controls the round term becomes *A* + 4*P*. Computation is aggregated across four workers. It is distinct from hardware throughput and excludes evaluation.

**Worked example.** C9 at 3,600 updates has synchronized 18 times. Each round costs 3.897889 GB, yielding 70.162 GB. C3 at 2,000 updates has synchronized 10 times at 9.334297 GB, yielding 93.343 GB. Thus the saving is 1 − 70.162/93.343 = **24.8%**. The candidate processed 235.93M targets against 131.07M. A cheaper update can be offset by more updates.

### 3.2 Four questions from the same curves

| Comparison | Quantity fixed | Quantity read from the curve | Main interpretation |
|---|---|---|---|
| **IsoValidationLoss** | A model-specific full-model validation threshold | Training GB, operand GB, PFLOPs and targets through qualification | How expensive is a specified quality milestone? |
| **IsoFLOPs** | Estimated training operations | Latest full-model loss within the compute limit | Can cheaper steps offset lost learning per step? |
| **IsoCommunication** | Modeled training payload, then a separate NCCL operand budget | Latest full-model loss inside each limit | Which configuration does best when communication is scarce? |
| **IsoTokens** | Same number and order of training targets | Full-model loss at exactly the common step | How much data efficiency changes with coverage |

For a fixed budget, each arm contributes the **latest actual evaluation** within the limit. Only FLOPs permit relative tolerance 0.00001 (0.001%). A run capped early can leave budget unused. Step zero means no trained observation fit. No checkpoint is interpolated. When summarizing a family, we take the lowest of those arm-level losses, so the winning H can vary across budgets. Such a comparison describes the best observed options conditional on the grid. Choosing a single arm prospectively is a harder task. Time and memory describe operational feasibility. There is no equal-wall-time ranking.

### 3.3 B and C targets and decision rule

Three full-model references train first on seed 101. For each architecture, freeze **Q = median of their step-1,600 monitor losses + 0.02** before any combined result for that architecture. The buffer defines a milestone. A separate holdout noninferiority margin in D happens to have the same numerical value.

| Stage | H50 loss | H100 loss | H200 loss | Frozen Q | Cheapest DiLoCo GB to Q | 80% ceiling in GB |
|---|---:|---:|---:|---:|---:|---:|
| B · 150M | 4.121752 | 4.206129 | 4.314558 | **4.226129** | 36.283484 | 29.026787 |
| C · 400M | 4.040048 | 4.096970 | 4.193937 | **4.116970** | 93.342966 | 74.674373 |

Qualification requires **two consecutive scheduled full-model evaluations at or below Q**. The cost includes training through the second observation. Monitor at step zero and every 200 updates in B–D. Each observation falls on a synchronization boundary. Rank eligible combined arms by training payload to Q, breaking ties by FLOPs, training targets and slot ID. The denominator is the cheapest qualifying full DiLoCo arm on the same scale and seed. Complete comparisons require all references. A cap with no qualifying pair is a miss. An interrupted or missing trajectory is incomplete. Neither receives an invented crossing.

| Fixed-budget series | B · 150M | C · 400M |
|---|---|---|
| IsoFLOPs, PFLOPs | 83.212059, 124.818089, 166.424118 | 201.343731, 302.015596, 402.687462 |
| IsoCommunication, modeled GB | 43.540181, 87.080362 | 112.011559, 224.023118 |
| IsoCommunication, operand GB | 29.026787, 58.053575 | 74.674373, 149.348746 |
| IsoTokens, steps | 400, 800, 1,200, 1,600, 2,000, 2,400 | Same |
| IsoTokens, million targets | 26.2144, 52.4288, 78.6432, 104.8576, 131.0720, 157.2864 | Same |

The compute limits are 50%, 75% and 100% of DiLoCo H100's 2,400-step cost. The communication limits use its costs at steps 1,200 and 2,400, i.e. 12 and 24 full synchronizations. H100 supplies a unit of budget. H200 is allowed to beat it. E adds H400 and has different caps, sampling intervals and targets.

## 4. Stage B — 150M screening

**Dataset and design.** Seed 101 on the two-shard English C4 cache (00000–00001, 359.53M usable targets). Every arm starts from the paired initialization and follows the same training order. The largest exposure is 275.25M targets at 4,200 updates. Each run scores the fixed 524,288-target monitor every 200 updates, including step zero. There is no holdout scoring. The 11 trajectories completed 5,143 synchronizations and 182 full-model observations. The per-run limit was 18 minutes. Each healthy screen continued to its cap after qualification.

The first three runs were DiLoCo H50, H100 and H200. The next two groups repeat that order at 75% and 50%. B10 and B11 compare full and partial training with synchronized gradients. In the next two tables, **Q step** is the second qualifying update. **Final** is the last observation at the cap. Training costs shown in the middle columns stop at qualification.

| Arm | Method | Q step | Loss at Q | GB to Q | PFLOPs to Q | Targets to Q, M | Cap | Final loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | Full H50 | 1,600 | 4.1218 | 116.11 | 110.95 | 104.86 | 2,400 | 3.9078 |
| B2 | Full H100 | 1,800 | 4.1207 | 65.31 | 124.82 | 117.96 | 2,400 | 3.9517 |
| B3 | Full H200 | 2,000 | 4.1280 | 36.28 | 138.69 | 131.07 | 2,400 | 4.0190 |
| B4 | 75% H50 | 1,800 | 4.1402 | 95.34 | 98.69 | 117.96 | 3,200 | 3.8945 |
| B5 | 75% H100 | 2,000 | 4.1301 | 52.97 | 109.65 | 131.07 | 3,200 | 3.9134 |
| B6 | 75% H200 | 2,200 | 4.1303 | 29.13 | 120.62 | 144.18 | 3,200 | 3.9673 |
| B7 | 50% H50 | 2,600 | 4.1801 | 86.75 | 104.81 | 170.39 | 4,200 | 4.0409 |
| B8 | 50% H100 | 2,800 | 4.1826 | 46.71 | 112.87 | 183.50 | 4,200 | 4.0795 |
| B9 | 50% H200 | 2,800 | 4.1940 | 23.36 | 112.87 | 183.50 | 4,200 | 4.0776 |
| B10 | DDP H1 | 1,600 | 4.0283 | 5,805.36 | 110.95 | 104.86 | 2,400 | 3.8331 |
| B11 | SDP 50% H1 | 2,400 | 4.1788 | 4,003.72 | 96.75 | 157.29 | 2,400 | 4.1788 |

**Selection.** B9 used 23.36 GB to qualify against B3's 36.28 GB. Each B9 synchronization cost 54.0% less, but it needed 14 rounds to B3's ten. The resulting training saving was **35.6%** with 18.6% fewer FLOPs and 40% more training targets. B6 was 0.104 GB above the 80% transfer ceiling. Its loss at qualification was 0.00236 above B3's, versus 0.06599 for B9. This near miss matters because small changes in the evaluation grid can affect which configuration passes a hard threshold.

**The controls identify a cost of reducing depth.** At 2,400 updates DDP reached 3.8331, while synchronous 50% SDP reached 4.1788. The +0.3457 gap appeared even with gradient synchronization at every update. This makes infrequent communication an insufficient explanation on its own. Architecture, local objectives and gradient sharing still change together. DDP used 8,708.04 GB and SDP 4,003.72 GB through their caps. Neither could buy its first scheduled trained observation inside the two DiLoCo communication budgets. Their step-zero entries cannot establish relative learning at those budgets.

**What changes across comparisons?** At half the compute limit B7 beat the best DiLoCo loss by 0.0619. At the full compute limit B4 trailed by 0.0039. At both fixed transfer budgets a 75% arm beat every DiLoCo arm. By contrast, at every matched token count full DiLoCo achieved the lowest loss among the infrequently synchronized arms. Spending less per step can help under a compute or transfer cap even when each training example produces less progress.

[Stage B report](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/README.md) · [IsoFLOPs](original/B-isoflops.png) · [IsoCommunication](original/B-isocommunication.png) · [IsoTokens](original/B-isotokens.png) · [All B budget observations](data/B-budgets.csv)

## 5. Stage C — 400M screening

**Dataset and design.** Seed 101 on the same English C4 train shards 00000–00001 and monitor selection as B. The identical packing and batch size permit direct token-count comparisons. The 50% arms can consume up to 288.36M training targets at 4,400 updates. The microbatch drops from 16 to 8 to fit the larger model, leaving the effective batch unchanged. The nine runs contributed 350 rounds and 159 observations, with 35 minutes available per run. No synchronous controls or holdout evaluations were run in C. C has its own threshold of 4.116970.

| Arm | Method | Q step | Loss at Q | GB to Q | PFLOPs to Q | Targets to Q, M | Cap | Final loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | Full H50 | 1,600 | 4.0400 | 298.70 | 268.46 | 104.86 | 2,400 | 3.8590 |
| C2 | Full H100 | 1,800 | 4.0316 | 168.02 | 302.02 | 117.96 | 2,400 | 3.9026 |
| C3 | Full H200 | 2,000 | 4.0447 | 93.34 | 335.57 | 131.07 | 2,400 | 3.9532 |
| C4 | 75% H50 | 2,000 | 4.0357 | 264.64 | 261.35 | 131.07 | 3,200 | 3.8534 |
| C5 | 75% H100 | 2,000 | 4.0574 | 132.32 | 261.34 | 131.07 | 3,200 | 3.8613 |
| C6 | 75% H200 | 2,200 | 4.0564 | 72.78 | 287.48 | 144.18 | 3,200 | 3.9264 |
| C7 | 50% H50 | 4,400 | 4.1131 | 343.01 | 411.66 | 288.36 | 4,400 | 4.1131 |
| C8 | 50% H100 | 3,400 | 4.0829 | 132.53 | 318.10 | 222.82 | 4,400 | 4.0361 |
| C9 | 50% H200 | 3,600 | 4.0618 | 70.16 | 336.81 | 235.93 | 4,400 | 4.0048 |

**C9 wins on the specified cost. C6 changes the interpretation.** C9 used 70.16 GB. C6 spent 72.78 GB and reached Q 1,400 updates earlier. Relative to C9, C6 used 38.9% fewer targets, 14.6% fewer estimated FLOPs and 15.2% fewer training operands. Its loss was 0.00541 lower. The extra modeled transfer was 2.62 GB, less than one additional C9 synchronization (3.90 GB). Both C6 and C9 cleared the 20% modeled saving against C3. The protocol selected C9 by the smaller byte count. These findings motivate studying the alternatives separately.

**C6 supervision exception.** The outer launcher exited with status 143. The same training child and four workers continued to 3,200 updates with no new session or restart. Replacement supervision left a 34.37-second telemetry gap and the child's operating-system exit status is unknown. The terminal report, 16 rounds, 17 monitor observations, counters, TensorBoard series and four checkpoint hashes were checked. This analysis includes C6 with incomplete supervision. Excluding it leaves the reference set and C9 selection unchanged. At 112.01 GB, however, the best remaining combined loss becomes 4.0048 (C9), **0.0516 worse** than C3, instead of C6's 0.0268 improvement. At 224.02 GB C5 still wins. [Recovery record](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/runs/C6/README.md)

**Optimization and assembly.** C7, the 50% H50 configuration, qualified only at the final observation. C8 and C9 qualified earlier. At their own caps, the assembled loss minus mean subnetwork slice loss was approximately +0.066, +0.032 and −0.014 for C7, C8 and C9. The sign changes across intervals. The local models score disjoint slices, so this comparison cannot identify a causal penalty from assembling blocks. At 2,400 updates C9 still trailed its full H200 counterpart by 0.2467 nats/token.

[Stage C report](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/README.md) · [IsoFLOPs](original/C-isoflops.png) · [IsoCommunication](original/C-isocommunication.png) · [IsoTokens](original/C-isotokens.png) · [All C budget observations](data/C-budgets.csv)

## 6. Reading the two screens together

### 6.1 Why a larger model did not increase the observed saving

The shared embedding and final norm account for about 19.0% of the small model and 12.6% of the larger one. At 50% coverage the modeled per-round saving improves from 54.0% to 58.2%. But the relative number of rounds to Q rises from 14/10 to 18/10. Multiplying these factors explains the observed reversal. The transfer ratio rises from 0.644 to 0.752. The operand ratio rises from 0.833 to 1.014. Parameter counts alone therefore give the wrong prediction about which scale saves more **to this milestone**.

| Selected 50% H200 relative to full H200 at Q | B · 150M | C · 400M |
|---|---:|---:|
| Change in modeled training payload | −35.6% | −24.8% |
| Change in training NCCL operands | −16.7% | +1.4% |
| Change in estimated training FLOPs | −18.6% | +0.4% |
| Change in training targets | +40.0% | +80.0% |
| Monitor loss gap, combined minus full | +0.0660 | +0.0171 |
| Peak allocated GPU memory, combined / full, GiB | 6.78 / 11.67 | 9.15 / 16.23 |

The smaller 400M loss gap at qualification is encouraging, but these are two independently calibrated targets on one seed. Comparing absolute losses across sizes does not estimate a scaling law. Section 7 shows how much of the cost ranking survives independent seeds.

### 6.2 Compute, transfer and data exposure give different rankings

![Loss gaps by coverage across three compute budgets and two transfer budgets at both scales](figures/02-budgets.png)

*Figure 2. New comparison using the B/C budget tables. Each colored series is the best H at that coverage minus the strongest full-model result at each budget. Values below zero favor the partial method. Lines connect the discrete budget categories for readability. They do not represent additional observations.*

**IsoFLOPs.** Entries give the winning arm, actual step and loss. The percentage column records how much of the limit the winning combined checkpoint consumed.

| Size | Limit, PFLOPs | Best full | Best combined | Used | Loss gap |
|---|---:|---|---|---:|---:|
| 150M | 83.212 | B1 @ 1,200 · 4.3719 | B7 @ 2,000 · 4.3100 | 96.9% | −0.0619 |
| 150M | 124.818 | B1 @ 1,800 · 4.0486 | B4 @ 2,200 · 4.0300 | 96.6% | −0.0186 |
| 150M | 166.424 | B1 @ 2,400 · 3.9078 | B4 @ 3,000 · 3.9117 | 98.8% | +0.0039 |
| 400M | 201.344 | C1 @ 1,200 · 4.2157 | C4 @ 1,400 · 4.2276 | 90.9% | +0.0118 |
| 400M | 302.016 | C1 @ 1,800 · 3.9820 | C4 @ 2,200 · 3.9921 | 95.2% | +0.0101 |
| 400M | 402.687 | C1 @ 2,400 · 3.8590 | C4 @ 3,000 · 3.8734 | 97.4% | +0.0144 |

For example, at 201.34 PFLOPs C4 used only 90.9% of the allowed compute. The next scheduled observation was too expensive. This discretization matters when interpreting the 0.0118 gap. At H200 alone C9 led C3 by 0.1991 nats at half compute and trailed by 0.0560 at full compute. A comparison restricted to H200 would miss the stronger H50 reference at fixed compute.

**IsoCommunication.** Both accounting conventions are shown. A separate operand limit is calculated from full-model H100's operand count. The two byte columns belong to different comparisons.

| Size | Modeled GB | Full loss | Best combined loss | Operand GB | Full loss | Best combined loss |
|---|---:|---|---|---:|---|---|
| 150M | 43.540 | B3 · 4.0190 | B6 · 3.9673 | 29.027 | B3 · 4.0190 | B6 · 3.9829 |
| 150M | 87.080 | B2 · 3.9517 | B5 · 3.9134 | 58.054 | B2 · 3.9517 | B5 · 3.9394 |
| 400M | 112.012 | C3 · 3.9532 | C6 · 3.9264 | 74.674 | C3 · 3.9532 | C6 · 3.9427 |
| 400M | 224.023 | C2 · 3.9026 | C5 · 3.8613 | 149.349 | C2 · 3.9026 | C5 · 3.8840 |

All four modeled-budget comparisons favor 75% masks when C6 is included. Those combined runs reached 3,200 updates while the winning references reached 2,400. They consumed **33.3% more tokens**, 5.4% more compute in B and 3.8% more in C. They used 97.3% and 94.5% of the modeled limits respectively. The full-model references also hit step caps. These wins tell us what was available under the specified caps. They cannot rule out longer reference training or H400. In the operand comparison, the winning partial checkpoints are at 3,000 updates, with smaller quality advantages.

**IsoTokens.** Among the DiLoCo and combined configurations, H50 gave both the best full and the best partial loss at every common step in each scale. The best partial arm always had 75% coverage. Synchronous controls are separate.

| Updates | Targets, M | B1 full | B4 75% | B10 DDP | B11 SDP | C1 full | C4 75% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 26.2144 | 5.5551 | 5.6254 | 5.4203 | 5.7687 | 5.3608 | 5.4593 |
| 800 | 52.4288 | 4.8294 | 4.9200 | 4.6703 | 5.0834 | 4.6142 | 4.7549 |
| 1,200 | 78.6432 | 4.3719 | 4.4686 | 4.2371 | 4.6507 | 4.2157 | 4.3421 |
| 1,600 | 104.8576 | 4.1218 | 4.2143 | 4.0283 | 4.3949 | 4.0400 | 4.1459 |
| 2,000 | 131.0720 | 3.9873 | 4.0788 | 3.9097 | 4.2648 | 3.9328 | 4.0357 |
| 2,400 | 157.2864 | 3.9078 | 3.9962 | 3.8331 | 4.1788 | 3.8590 | 3.9574 |

At the largest common exposure, varying H reveals a consistent pattern.

| Same-H gap at 157.2864M targets | H50 | H100 | H200 |
|---|---:|---:|---:|
| 150M · 75% | +0.0885 | +0.0818 | +0.0598 |
| 150M · 50% | +0.3051 | +0.2884 | +0.2394 |
| 400M · 75% | +0.0985 | +0.0745 | +0.0611 |
| 400M · 50% | +0.3624 | +0.2938 | +0.2467 |

Larger H corresponds to a smaller **relative** gap here. The full baseline also gets worse as H increases. For instance, C1 scored 3.8590 and C3 scored 3.9532 at the same 2,400 updates. A narrower gap alone does not demonstrate that increasing H improves partial training.

### 6.3 Sensitivity to the definition of quality and communication

**Additional analysis.** For the first check, keep the full H200 reference at its second qualifying observation. Find the first single combined observation at least as good as its *actual* loss. This checks how much the common threshold allowed the two arms to differ. It changes the candidate's stopping rule and cannot establish sustained equivalence. For the second check, add the recorded one-way tensor transfers required to assemble the full model at every monitor pass through the chosen step, including initialization. The full replicas already hold all blocks. Control, checkpoint and holdout costs remain outside this sensitivity check.

![At both scales the accounting choice and the specified quality level change the size of the saving](figures/03-accounting.png)

*Figure 3. New accounting comparison. Each point uses the corresponding full H200 cost as denominator. The row for operands counts submitted training tensor bytes. Other rows show modeled training transfer, with reconstruction explicitly added where indicated.*

| Arm | Full loss to match | First matching step | Actual matched loss | Saving in training GB | With rebuild | Operand change | Token change | FLOP change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B6 | 4.127966 | 2,400 | 4.078819 | 12.4% | 8.0% | −4.3% | +20.0% | −5.1% |
| B9 | 4.127966 | 3,600 | 4.113808 | 17.2% | 4.4% | +7.1% | +80.0% | +4.6% |
| C6 | 4.044704 | 2,400 | 4.014342 | 14.9% | 10.2% | −6.2% | +20.0% | −6.5% |
| C9 | 4.044704 | 3,800 | 4.044616 | 20.7% | 6.1% | +7.0% | +90.0% | +5.9% |

B9 gives up most of its apparent saving at a closer loss match. C9 still saves 20.7% of training payload at step 3,800, but exceeds the token allowance with 90% more targets. Its monitor loss beats C3's by just 0.000088 nats. The grid does not establish when between observations a crossing occurred. Neither 50% H200 configuration reaches its full H200 reference's **2,400-step final loss** within its own screen.

At the original Q in C, adding reconstruction changes which candidate is cheaper. C6 adds 12 × 0.339775 GB for 76.85 GB overall. C9 adds 19 × 0.679551 GB for 83.07 GB. Against C3's 93.34 GB, the revised savings are **17.7% and 11.0%**. This is a useful engineering sensitivity. It leaves the stipulated training-only winner unchanged. [Accounting calculations](data/BC-accounting.csv)

**Monitoring cadence.** On the recorded 400-update subsets B9 qualifies at 3,200 and B3 at 2,400 (ratio 0.613). C9 qualifies at 4,000 and C3 at 2,400 (0.696). The 800-update subsets lack the necessary H200 reference pair in both sizes, and C9 also lacks a pair. These are counterfactual observation schedules on the same training runs. They do not simulate a changed optimization path or a different evaluation implementation.

### 6.4 An additional test of all three cost requirements together

At each full H200 observation from 1,200 to 2,400 updates, consider every trained observation from all six combined configurations. Retain those consuming at most 80% of that reference's transfer, 110% of its FLOPs and 180% of its targets. Report the **lowest observed** loss among them. This post hoc test deliberately favors the candidate. It can switch arms or checkpoints after seeing their outcomes. It does not use holdout data or apply the two-observation stopping rule.

![Best observed quality difference under the three simultaneous cost constraints at seven full-model checkpoints](figures/04-joint.png)

*Figure 4. New exploratory budget check. The filled region favors the candidate. Each label identifies the best admissible checkpoint's arm. At 400M the dashed line omits C6. The connecting lines only guide the eye.*

At the 1,600-step full-model checkpoint the best candidates led by 0.0933 and 0.0253 nats at 150M and 400M. At 2,000 steps the best eligible observations trailed by 0.0185 and 0.0117. At 2,400 steps the gaps were +0.0174 for B6 and +0.0277 for C6, increasing to +0.0560 in C without C6. These small monitor differences do not constitute a formal holdout test. They show why conclusions depend on how far training has progressed. [All constraints and selected observations](data/BC-joint.csv)

## 7. Stage D — Independent confirmation and held-out quality

### 7.1 Design and data

**Dataset.** D reuses English C4 train shards 00000–00001, the same tokenizer and the same 524,288-target monitor as B and C. The new seeds 202, 303 and 404 change initialization and training order. Within each seed and architecture the four arms are paired. Their training examples come from the same underlying corpus. Each selected checkpoint was evaluated once on the first 512 packed segments of validation shard 00002. The 24 evaluations each cover the same 524,288 held-out targets. They are repeated measurements on a fixed sample.

**Frozen choices.** The [selection record](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/protocol/selections.json) fixes B9 and C9, both 50% H200. The three references remain H50, H100 and H200. The threshold remains 4.226129 at 150M and 4.116970 at 400M. The order was randomized within each seed and scale with permutation seed 61739. D stops each trajectory at the first qualifying pair, subject to the corresponding B/C limits. All 24 reached Q. Together they produced 500 synchronizations and 305 monitor observations. The [holdout gate](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/protocol/holdouts.json) bound all 24 checkpoint hashes before any held-out scoring. A separate evaluator assembled each full model on GPU 0. No held-out loss informed a choice of coverage, interval or training step.

The proposal for E preceded confirmation. D and its holdout evaluations ran before E to preserve the original A–D time limit of 22 hours 39 minutes. E has a separate 18-hour allocation. H400 in E cannot be added retroactively to D's reference set.

### 7.2 Prespecified decision criteria

1. **Training transfer.** For each paired seed, divide combined training bytes by the minimum training bytes to Q among the three qualifying references. Every ratio must be below 1 and the median at most 0.80.
2. **Resources.** Using that same baseline per seed, require a median FLOP ratio at most 1.10 and a median training-target ratio at most 1.80.
3. **Held-out quality.** For each reference interval separately, calculate the paired difference *d* = combined loss − full loss on each seed. The one-sided 90% Student-*t* upper bound is **mean(*d*) + 1.8856 × sample SD(*d*) / √3**. It must be at most +0.02 nats/token. Every individual difference must be at most +0.04.
4. **Completeness.** A complete positive claim needs all paired references, checkpoints and holdout scores. An infrastructure failure cannot be counted as a convergence failure.

The unit of replication is the paired training seed. There are three replicates per architecture and reference. The same combined arm enters three comparisons per seed. Treating the 18 differences as 18 independent replications would overstate precision. The *t* calculation relies on assumptions about the seed differences that cannot be checked well with three seeds.

### 7.3 Training costs and quality

H200 was the cheapest reference for every seed at each size. “Full GB” and “50% GB” below are training transfer costs at each arm's own qualifying step. Relative costs use the full-model value as denominator. The final two columns are paired loss differences.

| Size | Seed | Full GB | 50% GB | GB ratio | Operand ratio | FLOP ratio | Token ratio | Monitor gap | Holdout gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150M | 202 | 39.91 | 25.02 | 0.627 | 0.811 | 0.793 | 1.364 | +0.1183 | +0.1155 |
| 150M | 303 | 39.91 | 30.03 | 0.752 | 0.973 | 0.951 | 1.636 | +0.1026 | +0.1008 |
| 150M | 404 | 39.91 | 28.36 | 0.711 | 0.919 | 0.898 | 1.545 | +0.0720 | +0.0741 |
| 400M | 202 | 93.34 | 70.16 | 0.752 | 1.014 | 1.004 | 1.800 | +0.0305 | +0.0353 |
| 400M | 303 | 102.68 | 74.06 | 0.721 | 0.973 | 0.963 | 1.727 | +0.0398 | +0.0378 |
| 400M | 404 | 102.68 | 70.16 | 0.683 | 0.922 | 0.912 | 1.636 | +0.0582 | +0.0613 |

| Size | Median training saving | Median operand saving | Median FLOP change | Median token change | With monitor reconstruction¹ |
|---|---:|---:|---:|---:|---:|
| 150M | 28.9% | 8.1% | −10.2% | +54.5% | 17.9% |
| 400M | 27.9% | 2.7% | −3.7% | +72.7% | 14.6% |

¹ Additional calculation using the same endpoints. Add the one-way monitor reconstruction bytes, including step zero, to modeled training transfer for both arms. Take the median of paired percentage savings. The median saving falls from 28.9% to 17.9% at 150M and from 27.9% to 14.6% at 400M, below the 20% goal at both scales. Physical-link traffic remains unknown.

Both models passed the stipulated training-transfer, FLOP and token checks. The memory reduction also persisted. Median peak allocated memory fell from 11.67 to 6.78 GiB at 150M and from 16.23 to 9.15 GiB at 400M. Median supervised durations at the different stopping points were 343 and 341 seconds for full and combined at 150M, then 750 and 762 seconds at 400M. These durations include initialization, monitoring and checkpointing. They are operational observations at different losses.

| Size | Full reference | Seed 202 | Seed 303 | Seed 404 | Mean | Sample SD | Upper 90% | Maximum |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 150M | H50 | +0.14620 | +0.12617 | +0.09247 | +0.12161 | 0.02715 | +0.15117 | +0.14620 |
| 150M | H100 | +0.14102 | +0.11852 | +0.09119 | +0.11691 | 0.02495 | +0.14407 | +0.14102 |
| 150M | H200 | +0.11546 | +0.10076 | +0.07407 | +0.09676 | 0.02098 | +0.11960 | +0.11546 |
| 400M | H50 | +0.08824 | +0.05738 | +0.07774 | +0.07445 | 0.01569 | +0.09153 | +0.08824 |
| 400M | H100 | +0.04821 | +0.00644 | +0.02860 | +0.02775 | 0.02090 | +0.05050 | +0.04821 |
| 400M | H200 | +0.03531 | +0.03782 | +0.06125 | +0.04480 | 0.01431 | +0.06037 | +0.06125 |

![Held-out gaps, their means and one-sided upper bounds against H50, H100 and H200 for both sizes](figures/05-holdout.png)

*Figure 5. Each dot represents a seed-paired holdout difference. The three seeds are slightly offset vertically. Diamonds denote means. The right tick ends the one-sided bound. Every architecture-by-reference comparison has an upper bound above 0.02 and at least one individual gap above 0.04.*

**Decision.** Both architectures failed the joint criterion. Against H200, the mean gaps imply approximately 10.2% and 4.6% higher geometric-mean perplexity at the chosen endpoints. The direction was consistent for every pair. With three seeds, the exact magnitude is uncertain. The data establish a failure of the specified quality safeguard, without establishing an intrinsic generalization disadvantage at identical monitor loss.

### 7.4 Why meeting the same threshold allowed different quality

The table averages the combined-minus-H200 gap across the three paired seeds. Each arm is indexed by its own first and second qualifying observation. Those observations occur at different step counts.

| Size | First qualifying monitor | Second qualifying monitor | Holdout at the second checkpoint |
|---|---:|---:|---:|
| 150M | +0.0543 | +0.0976 | +0.0968 |
| 400M | +0.0088 | +0.0428 | +0.0448 |

The gap grows between qualifying observations because DiLoCo improves more over that interval on average. The second monitor gap closely tracks the holdout gap. The evidence points to a **mismatch in the quality of the selected checkpoints**. A test of generalization conditional on identical validation quality would require a different, prospective stopping design. H200 has lower loss but higher modeled training transfer, so it also does not dominate all cost and quality dimensions simultaneously.

[Stage D report](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/README.md) · [Qualification plot](original/D-qualification.png) · [Resource ratios](original/D-ratios.png) · [Holdout plot](original/D-holdout.png) · [Cross-stage IsoValidationLoss](original/BCD-isovalidation.png) · [New paired calculations](data/D-contrasts.csv)

## 8. Stage E — Longer training and a stronger reference

### 8.1 Dataset, status and design

**Dataset.** E uses a new four-shard selection of English C4 (00000–00003). Its 702,823 packed training segments support 10,981 complete global updates without cycling. The two-shard cache would support only 5,486. Each trajectory consumes 640,000 segments or **655,360,000 training targets**. The monitor, tokenizer, architecture, optimizer and effective batch are unchanged. Seed 101 starts each arm from scratch. The expanded cache changes the pool from which the training order is drawn. E has no holdout or tuning evaluations.

**Planned grid.** At each size the first four arms are full DiLoCo H50, H100, H200 and H400. E5–E8 repeat these intervals at 75% and E9–E12 at 50%. Each trajectory continues for 10,000 updates with 200, 100, 50 or 25 synchronizations respectively. Observations at zero and every 400 updates give 26 per complete run. The 24-arm design calls for 624 monitor observations and 2,250 synchronizations.

**Completed at 150M.** The [150M extension report](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/README.md) covers all 12 configurations, 1,125 synchronizations and 312 monitor observations. All runs reached the step cap. The sessions totaled 3.97 hours. Peak allocated GPU memory was 11.67 GiB at full coverage, 9.23 GiB at 75% and 6.78 GiB at 50%. The [published matrix](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e) and [analysis rules](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/extended/protocol.json) specify both sizes. All observed results in this section are for 150M. We report only the planned budgets for the 400M extension.

### 8.2 IsoValidationLoss with five targets

At each calibration update, average the two middle losses of the four full references and add 0.02. Freeze these five thresholds for each scale before its combined runs. Qualification still requires two successive observations, now 400 updates apart. The primary test uses **Q4** at 8,000 updates, leaving 2,000 updates of headroom. Q5 tests a later point with less headroom. The 400M thresholds depend on its own references and were unavailable at this cut.

| Target | Calibration update | 150M threshold | Full H400 step | Full H400 GB | Best combined step | Combined GB | Saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 2,000 | 4.113763 | 2,800 | 25.398 | 3,200 | 21.186 | 16.6% |
| Q2 | 4,000 | 3.787985 | 5,600 | 50.797 | 6,400 | 42.373 | 16.6% |
| Q3 | 6,000 | 3.678531 | 7,200 | 65.310 | 9,600 | 63.559 | 2.7% |
| **Q4** | 8,000 | 3.612487 | 9,200 | 83.452 | Miss | — | — |
| Q5 | 9,200 | 3.591305 | 10,000 | 90.709 | Miss | — | — |

All four full references qualified at every target. H400 minimized full training transfer throughout. **Coverage separates the results sharply.** All four 75% configurations reached Q1–Q3. All four 50% configurations reached Q1 alone. E8, the 75% H400 run, was the cheapest combined option through Q3. It saved 16.6% at Q1 and Q2, then 2.7% at Q3, where it needed 9,600 updates against E4's 7,200. It submitted 6.3% more operand bytes at Q3. No combined configuration met the 20% saving requirement at any of the five targets.

**No combined run scored at or below Q4 even once.** The two-observation requirement therefore cannot explain the late misses. Cost to Q4 and Q5 remains unknown beyond the cap, so neither target has a combined savings ratio.

| 150M arm | Coverage | H | Q1 step | Q2 step | Q3 step | Q4 step | Q5 step | Final loss | Final GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 100% | 50 | 2,400 | 4,000 | 5,600 | 7,600 | 8,400 | 3.563359 | 725.67 |
| E2 | 100% | 100 | 2,400 | 4,000 | 6,000 | 7,600 | 8,000 | 3.549814 | 362.83 |
| E3 | 100% | 200 | 2,800 | 4,400 | 6,400 | 8,000 | 8,800 | 3.555934 | 181.42 |
| E4 | 100% | 400 | 2,800 | 5,600 | 7,200 | 9,200 | 10,000 | 3.582964 | 90.71 |
| E5 | 75% | 50 | 2,400 | 5,200 | 8,400 | — | — | 3.646989 | 529.66 |
| E6 | 75% | 100 | 2,800 | 5,600 | 8,400 | — | — | 3.640589 | 264.83 |
| E7 | 75% | 200 | 2,800 | 5,600 | 8,800 | — | — | 3.634665 | 132.41 |
| E8 | 75% | 400 | 3,200 | 6,400 | 9,600 | — | — | 3.649048 | 66.21 |
| E9 | 50% | 50 | 4,000 | — | — | — | — | 3.905633 | 333.64 |
| E10 | 50% | 100 | 4,000 | — | — | — | — | 3.886867 | 166.82 |
| E11 | 50% | 200 | 4,400 | — | — | — | — | 3.935906 | 83.41 |
| E12 | 50% | 400 | 6,000 | — | — | — | — | 3.950909 | 41.71 |

A dash denotes a completed miss here. The closest 75% result, E7's 3.634665, was 0.022178 above Q4. E4 qualified at step 9,200 with loss 3.599317, 83.452 GB, 637.959 PFLOPs and 602.931M targets. Thus the per-arm Q4 test at 150M requires no more than **66.762 GB, 701.755 PFLOPs and 1,085.276M targets** at qualification. The 10,000-step cap is tighter than the latter token limit. E8 finished with 66.207 GB, under the transfer ceiling, but its loss of 3.649048 missed the target. This illustrates why a low endpoint byte count cannot substitute for a cost to quality.

**Where the reference advantage comes from.** The longer interval requires more updates, but it reduces the number of transfers. The table charges each full reference at its own second qualifying observation for Q4. The cost ordering differs from the quality ordering at 10,000 updates. H100 has the lowest final loss. H400 has the lowest cost to Q4.

| Full 150M arm | Q4 step | Loss | Syncs | Modeled GB | Operand GB | PFLOPs | Targets, M |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 · H50 | 7,600 | 3.595363 | 152 | 551.509 | 367.673 | 527.010 | 498.074 |
| E2 · H100 | 7,600 | 3.590121 | 76 | 275.754 | 183.836 | 527.010 | 498.074 |
| E3 · H200 | 8,000 | 3.597650 | 40 | 145.134 | 96.756 | 554.747 | 524.288 |
| E4 · H400 | 9,200 | 3.599317 | 23 | 83.452 | 55.635 | 637.959 | 602.931 |

**Effect of allowing a longer interval.** At Q3, E8's 63.56 GB would save 45.3% against the 116.11 GB of full H200. Adding H400 reduces the saving to 2.7%. At the actual loss reached by full H400 at step 5,600, E8 first matched it at step 6,000, saving 21.8% on that single-observation diagnostic. E8 never matched H400's step-7,600 loss by its cap. The [800 comparisons against actual reference losses](data/E-anchors.csv) include all 25 post-initialization observations from each of four full references paired with each of eight combined trajectories. Unmatched losses remain in the table.

![At 150M, all H400 loss curves spike at step 4,400. Full DiLoCo leads at five of the six modeled transfer budgets.](figures/06-extension.png)

*Figure 6. The left panel follows the three H400 runs from step 2,400 and shades the interval from 4,000 to 4,800. The right panel compares the lowest available loss for each coverage across all four intervals. An open square means the winning run has reached its step cap. Crossing the dashed Q4 line once is insufficient for qualification.*

### 8.3 IsoFLOPs in E

Calculate the minimum 10,000-step training cost across the **planned** matrix at each scale, even while some trajectories remain unavailable. Use 25%, 50%, 75% and 100% of that minimum. Repeat after excluding 50% coverage to extend the range over which full and 75% can both train. The following limits are design quantities.

| Size and eligibility | 25% PFLOPs | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| 150M · all | 100.774 | 201.549 | 302.323 | 403.097 |
| 150M · full + 75% | 137.066 | 274.133 | 411.199 | 548.265 |
| 400M · all | 233.896 | 467.792 | 701.688 | 935.584 |
| 400M · full + 75% | 326.681 | 653.362 | 980.043 | 1,306.724 |

Each entry gives the run, the last affordable update and its monitor loss. The gap is the best 75% loss minus the best full loss, so a positive value favors full DiLoCo. A dash marks the grid that excludes 50% by design.

| Grid | PFLOPs | Best full | Best 75% | Best 50% | 75% gap |
|---|---:|---|---|---|---:|
| All | 100.774 | E1 @ 1,200 · 4.3760 | E5 @ 1,600 · 4.2266 | E9 @ 2,400 · 4.2278 | −0.1494 |
| All | 201.549 | E1 @ 2,800 · 3.8517 | E5 @ 3,600 · 3.8546 | E9 @ 4,800 · 4.0345 | +0.0029 |
| All | 302.323 | E1 @ 4,000 · 3.7335 | E5 @ 5,200 · 3.7656 | E9 @ 7,200 · 3.9476 | +0.0321 |
| All | 403.097 | E1 @ 5,600 · 3.6594 | E5 @ 7,200 · 3.6983 | E10 @ 10,000 · 3.8869 | +0.0389 |
| Full + 75% | 137.066 | E1 @ 1,600 · 4.1306 | E5 @ 2,400 · 4.0048 | — | −0.1258 |
| Full + 75% | 274.133 | E1 @ 3,600 · 3.7632 | E5 @ 4,800 · 3.7832 | — | +0.0200 |
| Full + 75% | 411.199 | E1 @ 5,600 · 3.6594 | E5 @ 7,200 · 3.6983 | — | +0.0389 |
| Full + 75% | 548.265 | E2 @ 7,600 · 3.5901 | E7 @ 10,000 · 3.6347 | — | +0.0445 |

The 75% family wins at the smallest point on each grid and loses at the other three. At 100.774 PFLOPs, full H50 reaches step 1,200, while 75% H50 reaches step 1,600. Those steps use 82.6% and 87.0% of the allowed compute, respectively. The first budget is sensitive to evaluation spacing and unused compute. At the common 403.097 PFLOP limit, the best 75% result trails by 0.0389. The difference grows to 0.0445 at 548.265 PFLOPs on the longer grid. The 50% family has the lowest computation per update and never leads at the four common limits.

### 8.4 IsoCommunication in E

The limits use 8, 16, 24, 48, 72 and 96 full-model synchronizations. Repeat the analysis with operand bytes. The numbers below apply regardless of the winning H.

| Full sync equivalents | 150M modeled GB | 150M operands GB | 400M modeled GB | 400M operands GB |
|---:|---:|---:|---:|---:|
| 8 | 29.0268 | 19.3512 | 74.6744 | 49.7829 |
| 16 | 58.0536 | 38.7024 | 149.3487 | 99.5658 |
| 24 | 87.0804 | 58.0536 | 224.0231 | 149.3487 |
| 48 | 174.1607 | 116.1071 | 448.0462 | 298.6975 |
| 72 | 261.2411 | 174.1607 | 672.0694 | 448.0462 |
| 96 | 348.3214 | 232.2143 | 896.0925 | 597.3950 |

**Available trajectories.** Each run contributes its latest actual observation within the limit. For each coverage, the table shows the run with the lowest such loss. A dagger in either table marks a run already at its 10,000-update cap. The left half uses modeled transfer. The right half applies the same number of full-model synchronizations as a budget for submitted operands.

| Modeled GB | Full | 75% | 50% | Operand GB | Full | 75% | 50% |
|---:|---|---|---|---:|---|---|---|
| 29.027 | E4 · 3.9452 | E8 · 3.9187 | E12 · 4.0327 | 19.351 | E4 · 3.9452 | E8 · 3.9187 | E11 · 4.2692 |
| 58.054 | E4 · 3.6826 | E8 · 3.6860 | E12 · 3.9509† | 38.702 | E4 · 3.6826 | E8 · 3.7004 | E12 · 3.9509† |
| 87.080 | E4 · 3.5910 | E8 · 3.6490† | E11 · 3.9359† | 58.054 | E4 · 3.5910 | E8 · 3.6490† | E12 · 3.9509† |
| 174.161 | E3 · 3.5650 | E7 · 3.6347† | E10 · 3.8869† | 116.107 | E3 · 3.5650 | E7 · 3.6347† | E10 · 3.9239 |
| 261.241 | E3 · 3.5559† | E7 · 3.6347† | E10 · 3.8869† | 174.161 | E3 · 3.5559† | E7 · 3.6347† | E10 · 3.8869† |
| 348.321 | E3 · 3.5559† | E7 · 3.6347† | E10 · 3.8869† | 232.214 | E3 · 3.5559† | E7 · 3.6347† | E10 · 3.8869† |

**Restricted trajectories.** Here a run must have enough recorded training to spend the entire budget, even if its latest affordable evaluation leaves some of it unused. A dash means no run at that coverage could spend the amount. This restriction can exclude a low-cost method whose training ended below the limit.

| Modeled GB | Full | 75% | 50% | Operand GB | Full | 75% | 50% |
|---:|---|---|---|---:|---|---|---|
| 29.027 | E4 · 3.9452 | E8 · 3.9187 | E12 · 4.0327 | 19.351 | E4 · 3.9452 | E8 · 3.9187 | E11 · 4.2692 |
| 58.054 | E4 · 3.6826 | E8 · 3.6860 | E11 · 4.0386 | 38.702 | E4 · 3.6826 | E8 · 3.7004 | E11 · 4.0468 |
| 87.080 | E4 · 3.5910 | E7 · 3.7362 | E10 · 4.0467 | 58.054 | E4 · 3.5910 | E7 · 3.7483 | E11 · 3.9608 |
| 174.161 | E3 · 3.5650 | E6 · 3.7228 | E9 · 4.0299 | 116.107 | E3 · 3.5650 | E6 · 3.7369 | E10 · 3.9239 |
| 261.241 | E2 · 3.6060 | E6 · 3.6424 | E9 · 3.9252 | 174.161 | E2 · 3.6060 | E6 · 3.6606 | E9 · 4.0050 |
| 348.321 | E2 · 3.5561 | E5 · 3.7242 | — | 232.214 | E2 · 3.5561 | E5 · 3.7354 | E9 · 3.9256 |

At 29.03 GB, E8 reached 3.9187 and E4 reached 3.9452. At 58.05 GB, E4 narrowly led by 0.0034. At 87.08 GB, E8 had spent its entire 66.21 GB trajectory, while E4 could reach step 9,600 and loss 3.5910. Restricting to 75% runs capable of spending that limit leaves E7 at 3.7362. Across both accounting conventions and either eligibility rule, 75% coverage leads at the smallest budget and full DiLoCo leads at the other five. [All observed E budgets](data/E-observed-budgets.csv) · [Exact planned limits](data/E-planned-budgets.csv)

### 8.5 IsoTokens in E

At every one of the 25 scheduled observations after initialization, the lowest loss across all 12 runs came from a full model. The table samples every fifth observation. We compare the best interval at each coverage for the same number of training targets. The gaps subtract the best full-model loss. This is a descriptive comparison of the recorded curves.

| Update | Targets, M | Full | 75% | 50% | 75% gap | 50% gap |
|---:|---:|---|---|---|---:|---:|
| 2,000 | 131.072 | E1 · 3.9920 | E5 · 4.0854 | E9 · 4.3209 | +0.0933 | +0.3289 |
| 4,000 | 262.144 | E1 · 3.7335 | E5 · 3.8264 | E9 · 4.0685 | +0.0930 | +0.3350 |
| 6,000 | 393.216 | E2 · 3.6474 | E5 · 3.7354 | E10 · 3.9943 | +0.0879 | +0.3468 |
| 8,000 | 524.288 | E2 · 3.5815 | E5 · 3.6731 | E10 · 3.9239 | +0.0916 | +0.3424 |
| 10,000 | 655.360 | E2 · 3.5498 | E7 · 3.6347 | E10 · 3.8869 | +0.0849 | +0.3371 |

By the last observation, the best 75% and 50% runs trailed the best full model by 0.0849 and 0.3371 nats per token respectively. The extra updates available to smaller subnetworks at fixed compute help explain why the earliest IsoFLOPs comparison looks more favorable to them. At equal data exposure, the lead disappears.

### 8.6 Can full DiLoCo get the same benefit by doubling H?

The 150M screen selected 50% coverage with H200. Stage E tests that combination again as **E11** and lets a full model synchronize half as often in **E4**. At 10,000 steps, E11 uses 8.0% less modeled transfer than E4. This makes E4 a useful challenge to the original selection. The following table uses actual observations. The rows bounded by E11's compute and transfer are additional comparisons at its endpoint budgets.

| 150M observation | Update | Loss | Modeled GB | Operand GB | PFLOPs | Targets, M |
|---|---:|---:|---:|---:|---:|---:|
| E11 · 50% H200 at cap | 10,000 | 3.935906 | 83.411 | 71.942 | 403.097 | 655.360 |
| E4 · within E11 compute | 5,600 | 3.784157 | 50.797 | 33.865 | 388.323 | 367.002 |
| E4 · within E11 transfer | 8,800 | 3.611974 | 79.824 | 53.216 | 610.221 | 576.717 |
| E4 · qualified at Q4 | 9,200 | 3.599317 | 83.452 | 55.635 | 637.959 | 602.931 |
| E4 · same token count | 10,000 | 3.582964 | 90.709 | 60.472 | 693.433 | 655.360 |

At the same token count, E11 used **41.9% fewer training FLOPs** and 8.0% less modeled transfer. It submitted 19.0% more operand bytes and finished 0.3529 nats/token worse. Even at step 5,600, E4 had lower loss than E11 at step 10,000 while using less compute, less modeled transfer and fewer training tokens. E11 retained the lower peak GPU memory requirement.

The difference between a near match and a strict budget matters. E4's second qualifying observation costs **41.22 MB more** than E11's entire 83.411 GB budget. At that exact limit, E4's last affordable score is 3.611974 at step 8,800. That is its first observation below Q4, so neither method has qualified within the strict limit. The [full comparison](original/E-transfer.png) shows why a small difference in bytes at the cap says little about the loss reached.

### 8.7 How sensitive is the early advantage to one more evaluation?

Between updates 4,000 and 4,400 the full-model loss rose from 3.872 to 4.867 for E4, from 3.919 to 4.861 for E8 and from 4.190 to 5.153 for E12. E12 peaked at 5.419 at step 4,800. All three H400 configurations recovered below their own step-4,000 losses by 5,600. All nine shorter-interval runs improved between 4,000 and 4,400. The [round diagnostics](data/E-diagnostics.csv) show falling average training loss through the jump. E4 already holds all 12 blocks on each GPU. Its spike rules out subnetwork reconstruction as the sole explanation for the shared event. This single seed cannot identify its cause.

**Exploratory sensitivity check.** The first row below repeats the smallest scheduled budget for modeled transfer. The second raises the limit just enough to admit E8's next observation at step 4,400. Each cell gives the lowest loss across intervals after taking the latest eligible observation per run. This check was chosen after seeing the spike and carries no independent confirmatory weight.

| Modeled GB | Best full | Best 75% | Best 50% |
|---:|---|---|---|
| 29.026787 | E4 @ 3,200 · 3.9452 | E8 @ 4,000 · 3.9187 | E12 @ 6,800 · 4.0327 |
| 29.131103 | E4 @ 3,200 · 3.9452 | E7 @ 2,000 · 4.1947 | E12 @ 6,800 · 4.0327 |

A **0.36%** increase in the limit reverses the ranking. E8's newly eligible loss is 4.8614. E12 now leads the combined runs at 4.0327, behind E4 at 3.9452. A larger budget can produce a worse score under a rule that always uses the latest observation. Choosing the best earlier checkpoint would answer a different question. We retain the scheduled results and every observed spike.

## 9. Limitations and experiments that would resolve them

| Limitation | Consequence for interpretation | Most informative next test |
|---|---|---|
| Different rates of improvement between monitor observations | Two arms can meet Q while differing materially in actual loss | Prespecify several reference-loss anchors, evaluate more densely near each and retain a symmetric sustained-attainment rule. Charge any extra monitoring separately. |
| One screening seed and three confirmation seeds | Candidate rankings and upper bounds can vary with the training order | Confirm a newly specified candidate on unused paired seeds. Choose replication from the desired precision for paired loss and resource ratios before collecting results. |
| One mask per coverage with fixed depth and global shared weights | The experiments do not separate effects of skipped depth, overlap pattern and data distribution | Compare balanced alternative masks at identical holder counts and compute. Track early and late block disagreement alongside assembled loss. |
| Unequal step caps and a discrete evaluation grid | An arm can underspend a budget or fail to buy its next evaluation | Examine full H400 and combined arms over a common spending range. Publish actual use, cap indicators and both available and restricted results. |
| One host, modeled transfer and aggregate operands | Topology, collective algorithm, contention and inter-machine latency remain unmeasured | Reconcile application counters with link-level measurements on the intended network before claiming physical savings. |
| Short bounded English C4 selection and repeated validation prefixes | The study cannot establish language, domain or corpus generality | Reserve genuinely new validation and holdout slices before a larger follow-up. Keep their hashes and prohibit selection on held-out data. |

The most useful follow-up is to complete the 400M extension and check whether the 150M ranking and H400 spike recur. Additional seeds with the same data order paired across intervals would help distinguish a repeatable interval effect from a one-seed event. If a candidate remains competitive against full H400 at a prospectively chosen loss, test it under a new paired confirmation protocol. The already scored D holdout cannot supply an independent test for a candidate chosen using these findings.

## 10. Conclusion

The fixed 50% H200 strategy reduced modeled training transfer to an early validation threshold at both model sizes. Its endpoints consistently had worse held-out loss. **It fails the study's practical case for comparable-quality savings.** Requiring closer observed quality, changing the accounting convention and extending the reference interval all reduce the apparent advantage.

The 75% masks gave the lowest loss at each of the four original transfer limits, subject to the C6 supervision caveat. In the longer 150M study, all four 75% runs reached Q3. The four 50% runs reached only Q1. All four full references reached the primary late target. Full H400 was the cheapest reference at each of the five targets. The early Stage E win at a fixed transfer budget proved sensitive to the timing of a loss spike. The strongest defensible conclusion is specific to these masks, endpoints and training budgets. The broader hypothesis remains open, especially for the pending 400M extension and for independently tested alternative designs.

## Appendix A. Evidence inventory and endpoint accounting

The inventory counts only the included trajectories. The same examples recur across seeds and arms. Totals measure repeated exposure. B includes two synchronous controls, which account for 4,800 of its 5,143 rounds.

| Stage | Runs | Local updates summed over runs | Syncs | Monitor passes | Training targets, M | Training PFLOPs | Training GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 11 | 34,200 | 5,143 | 182 | 2,241.3312 | 1,796.68 | 13,558.37 |
| C | 9 | 30,000 | 350 | 159 | 1,966.0800 | 3,697.49 | 2,125.36 |
| D | 24 | 56,200 | 500 | 305 | 3,683.1232 | 5,566.35 | 2,837.95 |
| E (150M) | 12 | 120,000 | 1,125 | 312 | 7,864.3200 | 6,579.19 | 2,979.32 |
| Total | 56 | 240,400 | 7,118 | 958 | 15,754.8544 | 17,639.71 | 21,500.99 |

Training steps are counted once across the four workers. Training FLOPs and communication sum their work. The 56 trajectories contribute 958 scheduled monitor observations in total. The following totals use the final cumulative counters of each included run. Repeatedly summing cumulative monitor rows would overcount.

| Stage | Full monitor PFLOPs | Extra subnetwork PFLOPs | Reconstruction GB | Recorded socket MB through last observation |
|---|---:|---:|---:|---:|
| B | 33.650 | 15.946 | 25.604 | 72.480 |
| C | 71.131 | 34.981 | 64.218 | 10.427 |
| D | 96.550 | 20.164 | 52.400 | 18.601 |
| E (150M) | 57.686 | 26.381 | 38.223 | 28.727 |
| Total | 259.016 | 97.472 | 180.444 | 130.235 |

A full monitor pass costs an estimated 0.184890 PFLOPs at 150M and 0.447364 at 400M. Holdout adds 24 separate evaluations or 12,582,912 scored targets across runs and 7.587 estimated PFLOPs. Socket volumes above exclude activity after the last observation. They do not give a complete end-to-end traffic measurement. [Exact monitor series](data/observations.csv) · [Per-run resources, status and source report hashes](data/runs.csv)

### A.1 D checkpoint ledger

Rows list the recorded randomized position within each seed and size. The order in the table follows the run identifiers for easy pairing. All rows passed the crossing gate. Holdout scores refer to the **same checkpoint** as the second monitor loss. B/C suffixes identify the templates used to generate the fresh D configurations.

| Run | Order | Step | First loss | Second loss | Held-out loss | Perplexity | Training GB | PFLOPs | Targets, M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D-B-202-B1 | 1 | 1,800 | 4.1410 | 4.0621 | 4.0325 | 56.40 | 130.62 | 124.82 | 117.96 |
| D-B-202-B2 | 3 | 2,000 | 4.1399 | 4.0675 | 4.0377 | 56.69 | 72.57 | 138.69 | 131.07 |
| D-B-202-B3 | 2 | 2,200 | 4.1533 | 4.0869 | 4.0632 | 58.16 | 39.91 | 152.56 | 144.18 |
| D-B-202-B9 | 4 | 3,000 | 4.2187 | 4.2052 | 4.1787 | 65.28 | 25.02 | 120.93 | 196.61 |
| D-B-303-B1 | 4 | 1,800 | 4.1405 | 4.0607 | 4.0377 | 56.69 | 130.62 | 124.82 | 117.96 |
| D-B-303-B2 | 1 | 2,000 | 4.1387 | 4.0684 | 4.0453 | 57.13 | 72.57 | 138.69 | 131.07 |
| D-B-303-B3 | 2 | 2,200 | 4.1475 | 4.0835 | 4.0631 | 58.15 | 39.91 | 152.56 | 144.18 |
| D-B-303-B9 | 3 | 3,600 | 4.1888 | 4.1861 | 4.1638 | 64.32 | 30.03 | 145.12 | 235.93 |
| D-B-404-B1 | 1 | 1,800 | 4.1486 | 4.0677 | 4.0438 | 57.04 | 130.62 | 124.82 | 117.96 |
| D-B-404-B2 | 4 | 2,000 | 4.1390 | 4.0717 | 4.0450 | 57.11 | 72.57 | 138.69 | 131.07 |
| D-B-404-B3 | 3 | 2,200 | 4.1508 | 4.0842 | 4.0622 | 58.10 | 39.91 | 152.56 | 144.18 |
| D-B-404-B9 | 2 | 3,400 | 4.2070 | 4.1562 | 4.1362 | 62.57 | 28.36 | 137.05 | 222.82 |
| D-C-202-C1 | 1 | 1,800 | 4.0538 | 3.9989 | 3.9716 | 53.07 | 336.03 | 302.02 | 117.96 |
| D-C-202-C2 | 3 | 1,800 | 4.1038 | 4.0365 | 4.0116 | 55.24 | 168.02 | 302.02 | 117.96 |
| D-C-202-C3 | 2 | 2,000 | 4.1166 | 4.0509 | 4.0245 | 55.95 | 93.34 | 335.57 | 131.07 |
| D-C-202-C9 | 4 | 3,600 | 4.1044 | 4.0814 | 4.0598 | 57.96 | 70.16 | 336.81 | 235.93 |
| D-C-303-C1 | 2 | 1,800 | 4.0493 | 3.9868 | 3.9626 | 52.59 | 336.03 | 302.02 | 117.96 |
| D-C-303-C2 | 4 | 1,800 | 4.1141 | 4.0379 | 4.0136 | 55.34 | 168.02 | 302.02 | 117.96 |
| D-C-303-C3 | 3 | 2,200 | 4.0557 | 4.0027 | 3.9822 | 53.63 | 102.68 | 369.13 | 144.18 |
| D-C-303-C9 | 1 | 3,800 | 4.0609 | 4.0425 | 4.0200 | 55.70 | 74.06 | 355.52 | 249.04 |
| D-C-404-C1 | 1 | 1,800 | 4.0468 | 3.9809 | 3.9616 | 52.54 | 336.03 | 302.02 | 117.96 |
| D-C-404-C2 | 3 | 1,800 | 4.1099 | 4.0353 | 4.0107 | 55.19 | 168.02 | 302.02 | 117.96 |
| D-C-404-C3 | 2 | 2,200 | 4.0572 | 4.0010 | 3.9781 | 53.41 | 102.68 | 369.13 | 144.18 |
| D-C-404-C9 | 4 | 3,600 | 4.0907 | 4.0592 | 4.0393 | 56.79 | 70.16 | 336.81 | 235.93 |

### A.2 Executed endpoints for B and C

A row below uses the final step cap, even when qualification happened earlier. This distinguishes full trajectories from the costs through Q in Sections 4 and 5.

| Arm | Updates | Syncs | Final loss | Training GB | Operand GB | PFLOPs | Targets, M |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | 2,400 | 48 | 3.9078 | 174.16 | 116.11 | 166.42 | 157.29 |
| B2 | 2,400 | 24 | 3.9517 | 87.08 | 58.05 | 166.42 | 157.29 |
| B3 | 2,400 | 12 | 4.0190 | 43.54 | 29.03 | 166.42 | 157.29 |
| B4 | 3,200 | 64 | 3.8945 | 169.49 | 123.45 | 175.45 | 209.72 |
| B5 | 3,200 | 32 | 3.9134 | 84.75 | 61.72 | 175.45 | 209.72 |
| B6 | 3,200 | 16 | 3.9673 | 42.37 | 30.86 | 175.44 | 209.72 |
| B7 | 4,200 | 84 | 4.0409 | 140.13 | 120.86 | 169.30 | 275.25 |
| B8 | 4,200 | 42 | 4.0795 | 70.07 | 60.43 | 169.30 | 275.25 |
| B9 | 4,200 | 21 | 4.0776 | 35.03 | 30.22 | 169.30 | 275.25 |
| B10 | 2,400 | 2,400 | 3.8331 | 8,708.04 | 5,805.36 | 166.43 | 157.29 |
| B11 | 2,400 | 2,400 | 4.1788 | 4,003.72 | 3,453.20 | 96.75 | 157.29 |
| C1 | 2,400 | 48 | 3.8590 | 448.05 | 298.70 | 402.69 | 157.29 |
| C2 | 2,400 | 24 | 3.9026 | 224.02 | 149.35 | 402.69 | 157.29 |
| C3 | 2,400 | 12 | 3.9532 | 112.01 | 74.67 | 402.69 | 157.29 |
| C4 | 3,200 | 64 | 3.8534 | 423.43 | 311.28 | 418.15 | 209.72 |
| C5 | 3,200 | 32 | 3.8613 | 211.71 | 155.64 | 418.15 | 209.72 |
| C6 | 3,200 | 16 | 3.9264 | 105.86 | 77.82 | 418.15 | 209.72 |
| C7 | 4,400 | 88 | 4.1131 | 343.01 | 308.41 | 411.66 | 288.36 |
| C8 | 4,400 | 44 | 4.0361 | 171.51 | 154.21 | 411.66 | 288.36 |
| C9 | 4,400 | 22 | 4.0048 | 85.75 | 77.10 | 411.66 | 288.36 |

## Appendix B. Figure index, data and reproducibility

**Figures 1a and 1b** illustrate the implemented Transformer block and the recorded worker assignments. **Figures 2–6** use the observed training and evaluation records. The 18 original study plots are linked below and included unchanged in the offline bundle. Each online link points to a specific archived revision.

| Stage | Plot | Local copy | Pinned source |
|---|---|---|---|
| B | IsoCommunication | [PNG](original/B-isocommunication.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/plots/isocommunication.png) |
| B | IsoFLOPs | [PNG](original/B-isoflops.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/plots/isoflops.png) |
| B | IsoTokens | [PNG](original/B-isotokens.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/plots/isotokens.png) |
| C | IsoCommunication | [PNG](original/C-isocommunication.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/plots/isocommunication.png) |
| C | IsoFLOPs | [PNG](original/C-isoflops.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/plots/isoflops.png) |
| C | IsoTokens | [PNG](original/C-isotokens.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/plots/isotokens.png) |
| D | Paired holdout differences | [PNG](original/D-holdout.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/plots/holdout.png) |
| D | Stopping checkpoints | [PNG](original/D-qualification.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/plots/qualification.png) |
| D | Paired costs | [PNG](original/D-ratios.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/plots/ratios.png) |
| B–D | IsoValidationLoss and endpoint gaps | [PNG](original/BCD-isovalidation.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_study/isovalidation.png) |
| E · 150M | Full-model loss over modeled training transfer | [PNG](original/E-transfer.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/transfer.png) |
| E · 150M | Training GB and savings at Q1–Q5 | [PNG](original/E-costs.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/costs.png) |
| E · 150M | Actual qualifying loss gaps | [PNG](original/E-gaps.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/gaps.png) |
| E · 150M | Transfer ratios at matched observed losses | [PNG](original/E-matched.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/matched.png) |
| E · 150M | Full-model loss over training compute | [PNG](original/E-compute.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/compute.png) |
| E · 150M | IsoFLOPs at both sets of budgets | [PNG](original/E-flops.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/flops.png) |
| E · 150M | IsoCommunication by modeled training transfer | [PNG](original/E-communication.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/communication.png) |
| E · 150M | IsoCommunication by training NCCL operands | [PNG](original/E-operands.png) | [GitHub](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/plots/operands.png) |

The evidence snapshot is [`7c6b2b2d3e8378a7e852e5db320d61c3a13af425`](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425). This is the publication revision. The training host recorded base revision `d819ad21f3668017e7df97991b3f010ac0f527e5` with source-file hashes frozen in the individual matrices. Use those hashes to identify executed sources. The [B/C matrix](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/protocol/matrix.json), [D matrix](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/protocol/matrix.json), [E design](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/RESEARCH_PLAN.md#stage-e), [150M E target record](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/protocol/150M-Q.json) and [400M E matrix](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/400M/protocol/matrix.json) specify the configurations.

- **Primary reports.** [B, 150M](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/README.md) · [C, 400M](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/README.md) · [D, confirmation](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/README.md) · [Threshold analysis](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_study/README.md) · [E, 150M](https://github.com/sooham/diloco_research/blob/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/README.md) · [E, individual runs](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/runs).
- **Underlying outputs.** The source folders contain timestamped attempts, per-round logs, checkpoint manifests, rank and transport information, and TensorBoard events for [B](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_b_150m/tensorboard), [C](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_c_400m/tensorboard), [D](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_d/tensorboard) and [E](https://github.com/sooham/diloco_research/tree/7c6b2b2d3e8378a7e852e5db320d61c3a13af425/osp_gpu/reports/stress_e/150M/tensorboard). Access to the source repository may be required.
- **Offline data.** [Source checksums](data/provenance.json) · [All method profiles](data/profiles.json) · [Frozen targets](data/targets.json) · [B costs](data/B-to_q.csv) · [C costs](data/C-to_q.csv) · [Family comparisons](data/BC-family.csv) · [D endpoint scores](data/D-holdout.csv) · [D paired bounds](data/D-paired.csv) · [E target crossings](data/E-targets.csv).
- **Reproduction.** The [extraction script](analysis/extract.py) checks exported observations and cumulative costs against the pinned run reports. The [comparison script](analysis/compare.py) recalculates crossings, all B/C budget picks, D paired bounds, reconstruction sensitivity, the joint cost test and E tables. The [figure script](analysis/figures.py) renders the seven new PNGs. Existing B/C/D and 150M E reports and their checksum manifests were checked separately. The review uses published measurements and does not rerun any model or access raw text.

To reproduce the derived tables, figures and Markdown from this bundle, run the following commands in the extracted directory. The comparison and manuscript scripts use the Python standard library. The figure script was tested with Matplotlib 3.11.2 and NumPy 2.5.5. The optional HTML build uses Python-Markdown 3.11.3.

```sh
python analysis/compare.py
python analysis/figures.py
python analysis/manuscript.py
python analysis/reader.py
```

To re-extract the input tables and original figures, first run `python analysis/extract.py /path/to/diloco_research` with the pinned publication commit available in the repository. This optional step reads Git objects at that revision. The evidence cutoff includes the complete 150M extension. No values are imputed for the 400M extension.

