# Evidence, provenance and reconstruction decisions

Checked 2026-11-02. This is targeted source review for fixed-mask, barriered forward OSP plus local AdamW/outer momentum. It is not an exhaustive novelty search. Manuscript reports, inspected implementation behavior, project choices and future measurements remain distinct. Nothing was installed, imported as an executable package, trained or benchmarked.

## Authoritative OSP anchors

The two user-supplied manuscripts remain authoritative; their paths, SHA-256 fingerprints, page references and broader audit are in [OSP_EVIDENCE.md](../phase1/OSP_EVIDENCE.md). Both hashes were rechecked against the original files in this phase. The method passages in the main manuscript and supplement A/C/D were reread from the existing local text extraction. The originals were not copied into Git or uploaded.

Key evidence: supplement A p1 fixes the shared embedding, first/last Transformer blocks, final norm/head; supplement D p3 describes forward workers storing only owned tensors/state and combining gradients before optimizer updates. The positive-coverage and identical-owner claims require the stated common initialization and identical update ordering. These are manuscript semantics, not a verified source-code reproduction.

| Unresolved manuscript detail | Explicit project reconstruction | Remaining limit |
|---|---|---|
| Holder reductions versus all-worker zero-padded collective descriptions | Worker reducer/broadcast within each holder set; charge actual sender payload and metadata | Does not reproduce the reported NCCL topology or profiling figures |
| Mask repair pseudocode cannot perform the stated repair after rows are full | Explicit cyclic masks with exact row/column counts | No claim to replicate the authors' sampled masks |
| Introductory parameter-averaging wording versus gradient-first supplement protocol | OSP baseline reduces gradients before AdamW; proposed method reduces local endpoint changes | These are deliberately different algorithms |
| AdamW clipping/state/evaluation implementation details unavailable | Identical global averaged-gradient clipping for OSP; persistent local moments for combined method; separately assembled full-model evaluation | Not proof that the authors used these exact choices |
| Sparse mask coverage versus shared parameters, memory and measured bus traffic | Exact parameter/state allocation and per-message ledger | No paper percentage carried into predicted project savings |

The supplied backward-mode theorem is not a convergence guarantee for this forward-masked local-Adam composition. No stability bound, unbiased full-model gradient claim or automatic quality preservation is asserted.

## DiLoCo sources and implementation choice

[DiLoCo v3](https://arxiv.org/html/2311.08105v3), §2/Algorithm 1 and §6.1, supports the inner-AdamW/outer-optimizer structure and persistent separate inner moments. Its §3.1 motivates outer Nesterov defaults, not their optimality for this small model. [OpenDiLoCo v1](https://arxiv.org/html/2407.07852v1), §2, specifies reference-minus-local pseudo-gradients and restoring the reference before the outer step. Those signs and state lifetimes drive our reconstruction. The [PyTorch SGD documentation](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html) explicitly distinguishes its momentum convention; the protocol writes the complete recurrence instead of relying on the name “Nesterov.” Runtime package versions will be selected and recorded during implementation; documentation inspection is not a decision to install PyTorch 2.15.

Inspected repository: **PrimeIntellect-ai/OpenDiloco**, pinned commit **`2d750e58a692ce1424d2a2366b2b3de1f42c9bf1`** (2025-01-13), through the GitHub connector. The following files were read without execution:

| Pinned source | Inspected behavior and decision |
|---|---|
| [train_diloco_torch.py](https://github.com/PrimeIntellect-ai/OpenDiloco/blob/2d750e58a692ce1424d2a2366b2b3de1f42c9bf1/open_diloco/train_diloco_torch.py) | CPU-offloaded reference copies, local AdamW, persistent optimizers, `old-local` delta, average all-reduce, reference restoration, SGD outer step; CUDA/NCCL training and external logging/data/model dependencies. Use as a semantic reference, not a runnable laptop scaffold. |
| [hivemind_diloco.py](https://github.com/PrimeIntellect-ai/OpenDiloco/blob/2d750e58a692ce1424d2a2366b2b3de1f42c9bf1/open_diloco/hivemind_diloco.py) | Targeted read of `DiLoCoOptimizer`, `DiLoCoGradAverager.compute_and_load_pseudo_grad_into_averager` and optimizer/offload paths. Supports separate inner optimizer and offloaded pseudo-gradient mechanism. Full matchmaking, failure and checkpoint paths were not audited. No evidence of built-in heterogeneous holder masks. |
| [requirements.txt](https://github.com/PrimeIntellect-ai/OpenDiloco/blob/2d750e58a692ce1424d2a2366b2b3de1f42c9bf1/requirements.txt) | Pins torch 2.3.1 and a Hivemind commit, with Transformers/datasets/logging dependencies. Do not inherit this entire stack for the deterministic array harness. |
| [LICENSE](https://github.com/PrimeIntellect-ai/OpenDiloco/blob/2d750e58a692ce1424d2a2366b2b3de1f42c9bf1/LICENSE) | Apache License 2.0 text inspected. If source is adapted later, retain its license/attribution and mark modifications; inspect any separately imported dependencies' own licenses. No source was vendored in Phase 2. |
| [README.md](https://github.com/PrimeIntellect-ai/OpenDiloco/blob/2d750e58a692ce1424d2a2366b2b3de1f42c9bf1/README.md) | Maintainer notice says the project is no longer maintained and points to `prime`. The small reference remains useful for semantics; production infrastructure is not needed to test the present question. |

**Choice:** build a small independent deterministic reference, then a minimal PyTorch training harness around native optimizers. Do not fork the entire OpenDiLoCo/Hivemind stack. Preserve correspondence tests against the pinned outer-step equations. If copied code is needed later, record the exact file/revision and license at that time. A source listing is evidence of what is written, not proof that it executes correctly on this laptop.

## Mechanism-specific prior art

| Primary source and inspected location | What already exists | Consequence for this design |
|---|---|---|
| [ResIST v2](https://arxiv.org/html/2107.00961v2), §§2.2–2.3, Fig. 3 | Smaller residual subnetworks, shared/overlapping blocks, several local steps, holder weight averaging and decentralized repartition; masks change between rounds | Partial residency plus overlap plus local training plus decentralized exchange is not a new broad combination. Our fixed masks, LM setting and outer optimizer need evidence, not a “first” claim. |
| [Partial Parameter Updates v1](https://arxiv.org/html/2509.22418v1), §2.2 Algorithm 1 and Appendix A.2 | Fixed overlapping trainable sets, holder-count-normalized local deltas and outer optimization, while retaining the full forward model; layer-wise slicing difficulties reported | The aggregation algebra is particularly close. Our forward-skipped blocks change the objective and residency. That difference creates a feasibility question, not automatic novelty. The served HTML has differing record/manuscript dates; the version URL and access date identify what was inspected. |
| [DisPFL v1](https://arxiv.org/html/2206.00187v1), §3.2 Algorithm 1 | Decentralized intersection/mask-aware mixing, local sparse training and evolving masks, yielding personalized models | Broad peer-to-peer sparse overlap claims are already occupied. Our evaluation must concern a single assembled full model, not personal subnetworks. |
| [GASLoC v1](https://arxiv.org/html/2606.11081v1), §§3.1–3.2 and Appendix F | Local optimizer steps with momentum-accelerated decentralized communication; bandwidth utilization analysis includes simulation | Decentralization plus local updates is established. We do not need to implement gossip to test fixed holder groups, and must not report modeled bandwidth as measured performance. |

These comparisons are sufficient to reject a broad novelty claim and proceed with a **feasibility implementation of an explicitly specified composition**. They do not establish that its exact implementation is unprecedented. The full text of the earlier [IoT partial-gossip source](https://ieeexplore.ieee.org/abstract/document/11353170) remains unavailable in the Phase 1 record; no new access or exhaustive search is claimed here. Resolve material prior-art gaps before asserting protocol novelty or preparing publication claims. The historical scheduler-specific implementation gate does not block this user-confirmed feasibility work: this design proposes no new scheduler, freshness rule, ownership migration or churn mechanism.

## Open issues and evidence gates

| Issue | Resolution point |
|---|---|
| Supplied OSP source code not available/verified; exact experiment semantics still ambiguous | Label the baseline a reconstruction throughout. Author clarification or exact source inspection is required before an anchor reproduction claim. |
| Forward masks can optimize subnetworks while assembled model performs poorly | Full-model quality is the main observed outcome; evaluate every scheduled snapshot. Do not “repair” evaluation with unplanned fine-tuning. |
| Fixed block omission may interact badly with persistent Adam moments or long local intervals | Bounded H comparison and the two optimizer/local-step ablations. Negative results are acceptable. |
| M1 backend determinism, profiler completeness and memory overhead unknown | Resource pilot and CPU reference tests in Phases 4–5; record backend limits rather than predict GPU behavior. |
| Dataset revision, local runtime versions and actual FLOP/tensor ledger not yet frozen | Freeze during Phase 4 preparation, before training comparisons; no corpus was downloaded in this phase. |
| Physical networking and GPU scale/cost unknown | Direct worker networking is a later milestone; measured capped pilot only after preparation and spending approval. |
| Numerical tolerance and useful-effect thresholds are design choices | Parent/user review of Phase 2; later adjustments require a dated contract amendment before new results are examined. |

The project currently has source-backed design decisions and untested hypotheses. There are no measured feasibility, convergence, memory, communication or performance results.
