# OSP evidence audit

Research date: 2026-11-02. These notes concern the two exact PDFs supplied by the user. **Reported** means stated/measured in the manuscript; **inference** means our reasoning; **unresolved** means documentation or code is needed. No result has been reproduced.

## Anchor and provenance

| Source | Exact local file | SHA-256 | Extent read |
|---|---|---|---|
| M: main manuscript | [624_Overlapping_Subnetwork_Par.pdf](/Users/zafirkhalid/Desktop/624_Overlapping_Subnetwork_Par.pdf) | `e49219a3a4d1ec58802ff5d11107e57269c9a444a1efd15e1812c50d9acbe78f` | 13 PDF pages, including references; method, theory, results and limitations read. |
| S: supplement | [624_Overlapping_Subnetwork_Par_Supplementary Material.pdf](</Users/zafirkhalid/Desktop/624_Overlapping_Subnetwork_Par_Supplementary Material.pdf>) | `58f231b7d0f9caf5842dcfc4092109c04d57e07e3eb71a2b00d5c4e656fbff7a` | 10 PDF pages, appendices A–N and references read. |

Both identify the work as preliminary and under MLSys review, with a “Do not distribute” notice. Public availability and a publication/acceptance date are not established by these files. PDFs remain at their supplied local paths; they were not uploaded or copied into the repository. Text extraction was supplemented by visual inspection of the synchronization protocol and headline profiling table. Page numbers below are one-based PDF pages.

The public [SDP arXiv record](https://arxiv.org/abs/2507.09029) lists v1 on 2025-07-11 and v5 on 2026-05-31. Its title is *Model Parallelism With Subnetwork Data Parallelism*. It has overlapping method/results with these PDFs but must not replace them. In particular, the supplied OSP supplement gives corrected variance accounting, an explicit backward-bias discussion, and synchronization details absent or different in older public text. We do not establish a publication lineage from similarity alone.

The parent reviewer read the [shared conversation](https://chatgpt.com/share/6ae931a1-fd9c-83e9-977f-59344a6d3ace) through the browser; this research pass's web text reader returned no body. The anchor audit supersedes earlier conversational claims where they differ. It does not purport to verify every statement in the conversation line by line.

## Verified assumptions and boundaries

| Topic | Evidence in supplied versions | Research consequence |
|---|---|---|
| Fixed assignment | M §1 p1, §3 pp4–6: masks fixed throughout training; every coordinate must have at least one holder. | Joins, departures, changing masks and owner loss are outside the established method. |
| Data and hardware | M §2 p3 assumes homogeneous setting and access to the full dataset. Ideal theorem A2 requires independent, unbiased gradients at the same parameter vector. | System heterogeneity is a deliberate extension; non-IID learning is not part of this project. |
| Forward residency | S D p3: workers hold only their owned parameters/state, compute subnetworks, reduce gradients, divide by holder count, and update. | This is the relevant no-full-replica regime. Initialization and the updated shared state must agree. |
| Global model meaning | S D p3: the union is well defined because owners are identical after synchronized updates from common initialization. | Asynchronous/local updates break this invariant. Phase 2 must define the model assembled for evaluation and avoid asserting an instantaneous unique union. |
| Shared backbone | M Fig. 2 p3, §3.2 p6; S A p1: embedding/stem, norm/head shared; LLM first and last blocks shared. | Coverage of maskable blocks differs from fraction of all parameters. Shared components can dominate the proposed scheduler. |
| Backward implementation | M §3.2 pp5–6; S C pp2–3, Eq. 9: full forward, masked block Jacobian replaced by identity via stop-gradient. | Earlier-layer gradients can be biased even though forward values are exact. No full-forward-free memory claim applies here. |
| Ideal backward theorem | M §3.1 pp4–5; S B pp1–2: L-smooth objective, unbiased independent gradients with covariance bounded by σ²I, step size ≤1/(2L), holder-normalized mixing. | The theorem concerns an ideal synchronous estimator, not the implemented truncated Jacobians, AdamW, stale gradients, or forward-masked local SGD. |
| Forward objective | M Eq. 3 p5: average loss across fixed masked subnetworks, with diagonal preconditioning from holder counts. | At a common parameter vector it is a surrogate objective, not the full-model loss. Asynchronous owners' differing versions require additional analysis. |
| Communication modes | M §3.2 p6; S D Table 4 p3: forward uses gradient exchange; backward needs unowned parameter refresh if moments remain sharded. | Do not transfer forward-mode byte estimates to backward mode; count all messages/buffers in the extension. |

The ideal theorem's excess-variance expression is `sum_j(1/c_j − 1/n)`, with total bound proportional to `sum_j 1/c_j`. Equality of realized variance requires stronger noise conditions than a covariance upper bound; the general claim is an upper bound. For balanced counts the noise-bound inflation is `1/C`. It is **not a spectral-gap bound on a peer network**. Larger worker counts are numerically checked using mask arithmetic in S Table 3, not large-worker LLM convergence experiments.

## What is measured, and what is not

- **Reported training quality and memory:** M Fig. 1, §4.1 pp2,7; 500M B-OSP at block coverage 0.50 has 40% lower peak memory and validation loss 2.72 versus 2.73; the selected 1B setting saves 28%. M Table 1 p8 gives 1B validation/downstream results. These describe chosen operating points, not all sparsities or arbitrary models.
- **Reported profiling:** M Table 2 p9 compares 4×H100 NVLink and two nodes with two L40 GPUs each over InfiniBand. B-OSP per-step bus volume is 2,253 versus 3,143 MB; time to its FLOP-matched budget is 14.28 versus 14.16 hours intra-node and 65.55 versus 65.03 inter-node. The selected B-OSP+FSDP arm is faster. S K p8 describes 50 warm-up and 100 measured steps; the relationship between these profiling measurements and reported end-to-end walltimes should be confirmed from logs/code.
- **Reported composition:** M Fig. 3 p8; S E pp4–5: 1B B-OSP+FSDP+AC peaks at 9.66 GiB, versus 61.71 GiB DDP and 11.03 GiB FSDP+AC. The 84% comparison uses DDP, not FSDP+AC. S E says graph labels “GB” are actually GiB. Persistent state and peak total memory must not be conflated.
- **Comparison controls:** M §4.1.2 p8, S N pp8–9 explicitly limit the claim to compute/wall-clock comparisons; OSP consumes more tokens for the same compute. Per-step byte savings do not establish the same percentage reduction over a complete run. TP/PP comparisons are memory-only, with communication and step time unmeasured (M p8; S F pp5–6).
- **Limits:** S N pp8–9: largest evaluation 1B; limited architectures; aggressive forward masking can collapse. S G p6 tests inference block deletion in three masks, not worker crashes, training-state recovery or network partitions.
- **Absent from these versions:** an asynchronous owner-to-owner protocol; an unreliable-WAN evaluation; variable membership/state recovery; unequal-memory placement; a decentralized snapshot invariant; evidence that low overlap is safe under arbitrary communication delay. Absence is scoped to these two files, not the literature as a whole.

## Ambiguities to resolve before claiming an anchor reproduction

1. **All-worker collective or holder subgroup?** M Fig. 2 p3 and communication text p6 describe reduction within holders. S D p3 step 3 specifies an all-reduce over all `n` workers with zeros from nonowners. These produce the same mathematical sum but not necessarily the same bytes, residency or barrier dependencies. The sparse-payload implementation and collector's byte convention require code/log inspection. A dense zero-padded collective must not be credited with sparse subgroup bandwidth.
2. **Mask repair pseudocode:** M Algorithm 1 p6 fills each row to `p`, then line 18 selects rows having fewer than `p` entries. None exist after the first phase, so the written repair loop cannot perform the swaps described in prose. Also, all columns cannot equal `ceil(np/m)` when `np/m` is nonintegral. This is a documentation/algorithm mismatch, not a claim that reported masks necessarily failed. Validate exact row budgets and positive per-coordinate coverage when constructing a baseline.
3. **Theory versus implementation:** S C concedes truncation bias but also says the exact forward and normalized averaging are what Theorem 3.1 uses. Those alone do not satisfy A2's unbiased-gradient assumption. The theorem is an ideal-estimator result; a bias-radius/convergence guarantee for the actual implementation is not proved here.
4. **FLOP multiplier:** M §3.2 gives backward mode `3/(1+2C)`; §4 retains a loose “additional 1.5×” description. Use actual compute accounting and the stated mode-specific rule, not that shorthand. Sharing the head/boundary blocks means block count alone is not exact FLOPs.
5. **Optimizer and update wording:** Introductory text mentions parameter averaging; S D specifies gradient reduction before identical optimizer steps. Local Adam plus parameter averaging changes the algorithm. Any extension must specify moments, ordering, initialization and treatment of delayed messages rather than inherit the identical-owner claim.
6. **Related-work overstatement:** M §2 characterizes earlier subnet methods as non-overlapping; [ResIST §2.2](https://arxiv.org/html/2107.00961v2#S2.SS2) explicitly shares blocks and sometimes overlaps partitioned ones. The defensible distinction is fixed structured assignments and the setting, not inventing overlap.

These are Phase 2 inputs. No manuscript was edited, and no ambiguity was silently resolved by assuming an unavailable implementation.
