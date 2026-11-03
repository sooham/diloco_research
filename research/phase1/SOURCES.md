# Phase 1 source register and search limits

Research date: 2026-11-02. This is a targeted primary-source review, not a systematic or exhaustive review. Preprints are treated as author reports, not peer-review certification. A search hit or abstract can rule out a broad novelty claim; it cannot establish absence of a detailed mechanism.

## Method

Four questions guided the search: what the supplied OSP versions actually assume; which methods combine incomplete model residency with local updates; which decentralized systems already address synchronization/heterogeneity; and what minimal, locally falsifiable systems question survives these comparisons.

Search families included exact OSP/SDP titles; DiLoCo variants and asynchronous local SGD; HeteroFL/FedRolex/FjORD/ResIST; decentralized sparse submodels, shared-parameter overlap and scheduling; and SWARM/GWTF/fault tolerance. Recent checks included GASLoC, SparseLoCo revisions, Decoupled DiLoCo and partial-parameter training. Searches were followed by original arXiv HTML, publisher material and an official repository. Secondary discovery pages were not used as evidence for final claims.

The deep-research skill's preferred Firecrawl/Exa tools were unavailable. Available web search/open tools supplied primary documents; local PDF tools read the two user-supplied files. The files' text was read across all pages, and the synchronization and profiling pages were visually checked. No experiments, repository implementation, or paid resources were used. Public HTML was temporarily cached outside the repository for reading, not redistributed.

## Sources used substantively

| Source / verified version | Inspection and precise evidence location | Role / limit |
|---|---|---|
| Supplied OSP manuscript and supplement | All pages; exact paths and hashes in [OSP_EVIDENCE.md](OSP_EVIDENCE.md). | Authoritative anchor; supplied preliminary versions marked “Do not distribute”; public availability not established; no reproduction or code audit. |
| Singh et al., [Model Parallelism With Subnetwork Data Parallelism](https://arxiv.org/html/2507.09029v5), v5, 2026-05-31 | Main method/results and appendices; v1/title/version record also inspected. | Version context only. User supplied the separate OSP files after this discovery. |
| Douillard et al., [DiLoCo: Distributed Low-Communication Training of Language Models](https://arxiv.org/html/2311.08105) | §2 and Algorithm 1, inner/outer optimizers and replica assumptions. | Logical full-replica local-update baseline. |
| Douillard et al., [Streaming DiLoCo with overlapping communication](https://arxiv.org/html/2501.18512) | §2, Algorithms 1–2; §3.1 explicitly labels systems utilization results simulations. | Fragment communication/overlap precedent; distinguish simulation from learning runs. |
| Jaghouar et al., [OpenDiLoCo](https://arxiv.org/html/2407.07852v1), v1 | §2 implementation; §3/global setting and abstract. | Actual geographically distributed training precedent; no source-code execution. |
| [Hivemind official README](https://github.com/learning-at-home/hivemind/blob/master/README.md), accessed 2026-11-02 | Key Features and cited underlying papers; read via GitHub connector. | Infrastructure capabilities, not proof that arbitrary overlapping masks are supported. README is mutable. |
| Ryabinin et al., [Moshpit SGD](https://proceedings.neurips.cc/paper/2021/file/97275a23ca44226c9964043c8462be96-Paper.pdf), NeurIPS 2021 | Abstract, introduction, §4 ALBERT/preemptible training and optimizer-statistics issue. | Decentralized averaging/failure precedent; not an OSP state protocol. |
| Sarfi et al., [Overcoming the Communication-Performance Tradeoff in LLM Pretraining](https://arxiv.org/html/2508.15706v3), v3, 2026-07-23 | §3.2–3.3, Algorithm 1 and version/abstract. Earlier title: Communication Efficient LLM Pre-training with SparseLoCo. | SparseLoCo sparsifies communication, not permanently missing forward-model parameters. |
| Filippova et al., [Partial Parameter Updates for Efficient Distributed Training](https://arxiv.org/html/2509.22418v1) | §2.2, Algorithm 1, trainable-set overlaps and full-forward requirement; experiment overview. | Closest memory/local-update combination. Systems time estimates are not a proof of a working WAN system. |
| Diao et al., [HeteroFL](https://arxiv.org/html/2010.01264v3), v3 | §3.1, aggregation equations and fixed nested subsets. | Central aggregation; heterogeneous local widths. |
| Alam et al., [FedRolex](https://arxiv.org/html/2212.01548v2), v2 | §§3.1–3.3; Appendix A.2 Eq. 11 and A.3. | Rolling coverage/selective aggregation. Weighting and central-server assumptions matter. |
| Horváth et al., [FjORD](https://arxiv.org/html/2102.13451v5), v5 | §§3–4, Eq. 1, Algorithm 1; implementation description. | Ordered nested submodels and resource-specific participation. |
| Dun et al., [ResIST](https://arxiv.org/html/2107.00961v2), v2 | §§2.1–2.3, Fig. 1, aggregation and shared-block construction. | Explicit overlap and local-update precedent; avoid the acronym collision with unrelated Byzantine “RESIST”. |
| Dai et al., [DisPFL](https://arxiv.org/html/2206.00187v1), v1 | §3.2 Algorithm 1, §4.1 evaluation target, Appendix B.6 dropped-client tests. | Decentralized sparse intersection averaging; personalized local outputs, not a single assembled-model evaluation. |
| Cagnasso et al., [GASLoC / Unifying Local Communications and Local Updates for LLM Pretraining](https://arxiv.org/html/2606.11081v1), 2026-06-09 | §§3.1–3.3 and 4.2, Algorithm 1, random peers, flexible local steps, simulation setting. | Closest modern gossip/local-optimizer comparison; no custom-mask extension demonstrated in inspected method. |
| Ryabinin et al., [SWARM Parallelism](https://arxiv.org/html/2301.11913v2), v2 | §3.2 and experiment/appendix overview; model-parallel communication analysis. | Temporary pipelines/rebalancing; communicates activations. |
| Blagoev et al., [Go With The Flow](https://arxiv.org/html/2509.21221v1), v1 | Abstract, introduction, system/method/evaluation structure and pipeline routing model. | Churn/routing precedent. Its reported gains are not transplanted into OSP predictions. |
| Douillard et al., [Decoupled DiLoCo for Resilient Distributed Pre-training](https://arxiv.org/html/2604.21428v1), v1, 2026-04-23 | §§3.1–3.2 Algorithms 1–2; systems/experiment sections and appendix structure screened. | Asynchronous fragmented updates and quorum aggregation already exist. Detailed resilience results not independently audited. |

## Screened novelty threats with shallower coverage

The main report limits these claims to the features stated in the primary abstract or the noted section; it does not claim full technical review.

| Source | Verified feature / follow-up relevance |
|---|---|
| Liu et al., [Asynchronous Local-SGD Training for Language Modeling](https://arxiv.org/abs/2401.09135) | Primary abstract: stale global momentum and worker-specific local-step adjustment. |
| Kale et al., [Eager Updates For Overlapped Communication and Computation in DiLoCo](https://arxiv.org/abs/2502.12996) | Primary abstract: outer communication fully overlapping inner optimization. |
| Cheng et al., [EDiT / A-EDiT](https://arxiv.org/abs/2412.07210) | Primary abstract: local SGD with model sharding, layer-wise synchronization and asynchronous variant. |
| Luo et al., [Hop](https://arxiv.org/abs/1902.01064), v2 | Primary abstract: iteration-gap queues, bounded staleness, backup workers and iteration skipping. |
| Luo et al., [Ripples](https://arxiv.org/abs/1909.08029), v1 | Primary abstract: Partial All-Reduce, static group scheduling, group buffers/division. |
| [Partial Decentralized Gossip-Based Federated Learning Protocol for Heterogeneous IoT Multi-Agents Systems](https://ieeexplore.ieee.org/abstract/document/11353170), DOI 10.1109/ComComAp68359.2025.11353170 | Publisher abstract only; full text not obtained. Explicitly overlaps shared parameters, handles staleness and asynchronous/open membership. This remains a material novelty-screening limitation. |

Additional searches surfaced [CoCoDC](https://arxiv.org/abs/2504.17672), [PALSGD](https://arxiv.org/abs/2504.18454), [Heterogeneous Low-Bandwidth Pre-Training](https://arxiv.org/abs/2601.02360), [Covenant-72B](https://arxiv.org/abs/2603.08163), and the authors' [OverlapSPARTA technical blog](https://blog.exolabs.net/distributed-training/). They were screened at search/abstract level, not used to establish detailed novelty or performance claims. Revisit the relevant subset if Phase 2 proposes adaptive transmission, delay compensation, compression or asynchronous fragment merging.

## Bounded generic-scheduler screen

A second pass specifically tested whether the proposed signal merely restates established scheduling. Search families combined decentralized learning/gossip with age, coverage, topology, bandwidth, adaptive scheduling and overlapping submodels; follow-up queries targeted MATCHA, Age of Update and Consensus Control on arXiv, PMLR and publisher sites. This is a structured screen of those mechanism families, not an exhaustive systematic review. Only the following primary material supports the added conclusions:

| Primary source and inspected location | Decision-relevant finding |
|---|---|
| Wang et al., [MATCHA: Speeding Up Decentralized SGD via Matching Decomposition Sampling](https://arxiv.org/html/1905.09435), §§3–4, Eqs. 5–6; [journal author PDF](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/Matcha-WANG.pdf), concluding discussion | Chooses matching activation probabilities to favor connectivity under a communication budget; schedules can be prepared before training. The paper explicitly generalizes beyond matchings and discusses alternative delay models. Therefore prioritizing holder-graph bridges or optimizing connectivity alone is not a new mechanism. |
| Yang et al., [Age-Based Scheduling Policy for Federated Learning in Mobile Edge Networks](https://arxiv.org/html/1910.14648), §3.3, Algorithms 1–3, Eq. 10 | Central wireless scheduling combines update age with resource cost/channel feasibility. A simple age/cost control is stronger than oldest-first alone. Its exact wireless allocation algorithm is not an owner-gossip implementation. |
| Kong et al., [Consensus Control for Decentralized Deep Learning](https://proceedings.mlr.press/v139/kong21a.html), abstract and opening analysis; [supplement](https://proceedings.mlr.press/v139/kong21a/kong21a-supp.pdf), E.2–E.4 screened | Consensus distance motivates adaptive communication; age/coverage cannot be presumed to measure actual parameter disagreement. Detailed reproduction is beyond this pass. |
| Wang et al., [Discount Yourself: Self-inclusive Freshness-weighted Gossip for Decentralised Learning under Client Outages](https://arxiv.org/abs/2610.28545), v1, 2026-10-20, primary abstract only | Tracks inherited effective lag rather than age and changes self/neighbor aggregation weights. A recent threat to broad freshness claims, not a demonstrated scheduler for fixed structural OSP. Full technical audit remains open if the proposed mechanism incorporates lag or adaptive mixing. |

This screen strengthens the null hypothesis: standard scheduling applied to each holder graph may suffice. Any remaining candidate must show a useful effect from coordinating overlapping graphs competing for shared resources, beyond those adaptations. Even a positive result would require distinguishing an empirical systems characterization from algorithmic novelty. No claim of a previously unknown scheduler is supported now.

## Remaining evidence limits

- The parent reviewer read the shared conversation through a browser; this pass's web text reader could not extract its body. The supplied-paper audit governs the research claims.
- OpenReview forum pages presented a browser-verification screen. No acceptance outcome or review consensus was inferred. Public arXiv HTML provided the comparison manuscript, and user-supplied PDFs provided OSP.
- Code promised in OSP was not supplied or verified. Its exact collective groups, masks, optimizer ordering and walltime accounting remain open.
- No exhaustive citation-graph, patent or all-2026-paper search was performed. “Not found in inspected sources” is the maximum defensible negative claim.
- The IoT full text and detailed scheduling mechanisms in Hop/Ripples require targeted follow-up against the concrete Phase 2 mechanism. Resolve the material IoT coverage gap before a protocol-novelty claim or implementation/spend gate; inability to obtain it does not establish novelty. If standard per-holder scheduling suffices, reject the proposed algorithmic novelty rather than relabel it.

The evidence supports choosing a **conditional, falsifiable candidate** and rejecting the broad “first decentralized overlapping-subnetwork training” claim. It does not yet support claiming a new algorithm, a theorem, or measured superiority.
