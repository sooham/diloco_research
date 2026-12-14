# Two-GPU C4 preliminary check

This is a separately authorized execution check on the user's existing Vast host,
not a continuation of the archived studies. The user approved two workers and
documented implementation choices where original artifacts are unspecified.
No dataset preparation or training takes place on the Mac. All source changes,
configuration, tests, and new research records live in `osp_gpu`.

## What is held constant

The four configurations in `configs/preliminary_*_c4.json` share seed 7, model,
tokenizer, packed corpus, worker sampling, effective batch, precision, inner
optimizer, learning-rate schedule, and monitoring prefix.

The [recorded preliminary runs](reports/preliminary_c4/README.md) used microbatches
of 2 for R, D50, and C50. They used learned positions, LayerNorm and GELU.
The current templates use microbatches of 8 at the same effective batch size
and default to RoPE, RMSNorm, SwiGLU, bias-free projections and residual
initialization scaled by global depth. Use the archived revision to
reproduce the recorded runs. The additional [O configuration](configs/preliminary_o_c4.json)
provides a separate SDP-only check with R's four-update, 300-second limits and
C50's fixed assignment. O averages gradients among holders every update and has
no outer optimizer. For equal training exposure across all four methods, use
the [matched comparison configurations](FULL_C4.md).

| Setting | Preliminary choice | Evidence or limitation |
|---|---|---|
| Model | 3 layers, residual width 896, 16 heads, head dimension 64, vocabulary 32,000 | DiLoCo Table 1, nominal 60M; exact parameter count is reported by validation |
| MLP | Packed SwiGLU, hidden width 2,432 | Reference GELU expansion of 4× |
| Context | 1,024 tokenizer tokens | DiLoCo Table 5; these are not UTF-8 bytes |
| Inner optimizer | AdamW, peak LR 0.0004, matrix weight decay 0.1 | DiLoCo Table 5 |
| Warmup | 1,000 updates | DiLoCo Table 5; deliberately not compressed into the short check |
| Batch | 512 sequences **per worker**, microbatches of 8 | 64 accumulation passes per update, two-worker global batch 1,024 |
| DiLoCo | H=50; outer Nesterov LR 0.7, momentum 0.9 | Published H ablation and selected outer optimizer; private Adam moments persist |
| Initialization/data regime | From scratch, shuffled IID segments | Published ablation choices |
| Workers | Two, one RTX 5070 per worker | Explicit user-approved reduction from the paper's 4+ replicas |
| Transformer details | Pre-RMSNorm, SwiGLU, RoPE, tied embeddings, no dropout | Repository implementation; not a claim of exact Chinchilla reproduction |
| Tokenizer | Public T5-small SentencePiece, 32,000 pieces, EOS after each document | Implementation choice; not the unavailable original DiLoCo tokenizer |
| Other optimizer details | Betas 0.9/0.95, epsilon 1e-8, vector decay 0, clipping 1 | Explicit repository choices; not asserted to be specified by DiLoCo |
| Schedule after warmup | Cosine to 0.1x at update 88,000 | Explicit continuation choice; preliminary runs never reach this part |
| Precision | BF16 forward/backward compute, FP32 parameters/gradients/Adam, FlashAttention | Implementation choice suited to the host |
| Corpus | Bounded prefix of one English C4 training shard; separate validation shard prefix | Operational sample, not a full-C4 benchmark |

The attention projection width is **16 × 64 = 1,024**, independently of the
896-wide residual stream. QKV projects 896→3,072 and the output projects
1,024→896. The model still uses the same residual blocks and computation.

The C4 and tokenizer URLs are pinned to commits. The tokenizer also has a
required SHA256. Preparation streams at most 512 MiB of selected training text
and 1 MiB of monitoring text into a little-endian uint16 token cache. The manifest
records selected document counts, source bytes, token counts, file hashes, and
any final partial document. It does not stage all of C4. Segments of T+1 tokens
provide T next-token targets; a boundary between segments discards one possible
prediction. Data can cycle if a run consumes more than the selected corpus.

## Original three-run execution order and limits

1. Source/configuration and small numerical tests on the server, including
   accumulated versus full-batch updates, native DDP versus manual averaging,
   checkpoint continuation, and BF16/FlashAttention R/D/C paths.
2. `preliminary_r_c4.json`: four full-model DDP updates, at most 300 seconds.
3. Only after R works, `preliminary_d50_c4.json`: 50 local updates and one
   DiLoCo synchronization, at most 900 seconds.
4. Only after D works, `preliminary_c50_c4.json`: 50 local updates and one
   combined synchronization, at most 900 seconds.

Each run has a separate one-session ledger, a 32 GiB process-tree RSS limit,
initial/final monitoring, and a final complete checkpoint. No automatic retry
is allowed by a run ledger. Resource failure or an unavailable host stops the
pilot. The user remains responsible for rental lifecycle and billing.

`R` uses `torch.nn.parallel.DistributedDataParallel`; `no_sync()` encloses the
first 63 microbatch forward/backward passes in the current template (255 in
the recorded runs). The last backward averages the
accumulated full-batch gradient. Clipping and AdamW then occur once. `D50` is
pure DiLoCo in this repository's naming. **O means synchronous overlapping
subnetworks**, not DiLoCo.

`C50` uses fixed block holders `[[0,1],[0],[1]]`. Both workers hold the shared
input/output components and block 0. Worker 0 also holds block 1, and worker 1
holds block 2. Missing blocks are identity paths and have no allocated optimizer
state. Holder means divide by the number of holders; private blocks have no
peer tensor reduction. This combines forward block masking with DiLoCo deltas.
It is the project's hypothesis, not a result established by either paper.

## Commands on the GPU server

Use CUDA 12.8 wheels on RTX 50-series GPUs; the older CUDA 12.6 lock is historical.
The current `requirements.blackwell.lock` includes TensorBoard. For the original
environment use the lock at the preliminary run's frozen revision and the
versions captured with its results. `scripts/preliminary.sh` offers server-only
`setup`, `test`, `prepare`, `r`, `d50`, `o`, and `c50` commands. Its D50 and C50
checks require the preceding original arm to have completed. The independent
SDP check uses `bash osp_gpu/scripts/preliminary.sh o` after data preparation.
The script does not automatically advance to another arm or recreate a failed run.
For a separately scoped fresh comparison, `OSP_RUN_ROOT` can select a new output
root; it defaults to `/workspace/osp-runs`. Preserve already consumed ledgers.

```sh
cd /workspace/diloco_research
# Only create the virtual environment for a fresh setup.
uv venv /workspace/osp-env --python /venv/main/bin/python
uv pip install --python /workspace/osp-env/bin/python -r osp_gpu/requirements.blackwell.lock
source /workspace/osp-env/bin/activate
python -m osp_gpu prepare-data --config osp_gpu/configs/preliminary_r_c4.json
python -m osp_gpu run --config osp_gpu/configs/preliminary_r_c4.json --output /workspace/osp-runs/r
# Inspect completion and correctness before each subsequent arm.
python -m osp_gpu run --config osp_gpu/configs/preliminary_d50_c4.json --output /workspace/osp-runs/d50
python -m osp_gpu run --config osp_gpu/configs/preliminary_c50_c4.json --output /workspace/osp-runs/c50
```

For the subsequent research stages, see [SCALING_PLAN.md](SCALING_PLAN.md).
D/C emit a completed round only after all H local updates; a quiet round log
during that interval is expected. GPU utilization can be checked with `nvidia-smi`.

## Interpretation

These short runs test mechanics and finite losses. They do not train through
warmup, establish comparable quality, or test the central research hypothesis.
R and D/C also stop at different update counts. Report elapsed time, data consumed,
estimated compute, memory, and communication separately. NCCL operand volume
counts submitted tensor bytes across ranks; it is **not measured physical link
traffic**. Initialization/bootstrap and shutdown are outside that counter.
Monitoring uses full-union snapshots and incurs separately measured socket and
host-device traffic. Neither smaller synchronization payloads nor less frequent
synchronization alone establishes total communication savings to equal quality.

References: [DiLoCo, Tables 1 and 5 and §3.1](https://arxiv.org/html/2311.08105v3),
[Chinchilla, §4.1](https://arxiv.org/html/2203.15556v1),
[Subnetwork Data Parallelism, §3.2 block masking](https://arxiv.org/html/2507.09029v5).
