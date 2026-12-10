# Larger-data preparation validation — 2026-12-10

The server test suite passed after adding resumable packed shards, bounded shard
mappings, once-per-launch content verification, optional holdout preparation,
and rejection of planned data reuse. These are data-path and configuration
checks, not new C4 quality results.

On `vastai`, the full suite ran **68 tests in 337.791 seconds: 66 passed and two
four-GPU tests were skipped**. See [tests.txt](tests.txt). It covered interrupted
preparation, altered receipts/files, exact flat/sharded IDs including
SentencePiece EOS, contexts crossing shards, bounded mappings, a supervised
sharded LM fixture, all-family checkpoint continuation, native DDP agreement and
restart, and BF16/FlashAttention R/D/C fixtures.

Afterward, generated JSON formatting was made readable. All four comparison
configuration tests passed again in 0.050 seconds; see
[osp-comparison-tests.log](osp-comparison-tests.log). The training/data code did
not change after the full suite. [validation.json](validation.json) records the
final source hashes, test-source/log hashes, and post-test resource observations.
The final root Python source bytes matched between Mac and server.

All model fixtures ran on the Linux server. The Mac only parsed source syntax
and recorded metadata; no C4 data or model execution occurred there. No
additional C4 research training or full-C4 preparation was launched. No host
memory-limit failures were reported.

The full-data recipe's 1,024 training files and three selected validation files
were checked against the pinned Hugging Face repository metadata. This confirms
names, not full-data storage capacity or preparation performance. The generated
[400-update screening bundle](../../configs/screening_c4/comparison.json) remains
a proposal, pending the next runtime allocation. See [FULL_C4.md](../../FULL_C4.md).

The historical verifier also passed using the preliminary runtime commit
`fb20430ab5b8e04bbd1868f3c33bfd872157f4d6`. It rechecked all six retained checkpoint
file hashes and accounting without constructing a model or loading checkpoint
tensors. See [osp-historical-verification.json](osp-historical-verification.json).
The original numerical records and consumed ledgers are unchanged. Current
runtime source differs from that freeze; preliminary checkpoint continuation
requires its historical revision.

Remaining gates include representative-shard capacity/time measurements,
full-scale startup measurement, a bounded paired comparison, a prospectively
frozen quality target, and a gated once-only final evaluation. These fixtures
do not establish lower communication to equal quality or physical bandwidth
savings.
