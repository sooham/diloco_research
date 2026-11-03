# One authorized retry of C32 seed 5

The user requested restarting the failed run. This directory records one fresh retry of the OS-pressure-censored C32 seed-5 target run, with the same model, seed, data order, schedule, quality target, monitor grid, compute cap and resource guards. The original nine-run study and its incomplete result remain unchanged. See the [proposal](PROPOSAL.md) for the narrowly amended allocation.

The retry and its once-only stopping-checkpoint test are complete. It reached the two-observation target at step 1,888, with exact initial/160/352 model-state and loss reconstruction. The separate recovery-amended three-seed screen passes: median C32/best-D bytes-to-Q ratios are 0.503395 common and 0.525827 with favorable baseline accounting, and both quality safeguards pass. C32 seed 5 is slightly worse than D32 on the holdout but within the frozen tolerance. See [RESULTS.md](RESULTS.md), [analysis.json](analysis.json) and the [independent review](REVIEW.md). Failure-inclusive traffic remains only a lower bound; it cannot establish an exact savings pass.

The external [wrapper](retry.py) uses scoped allocation/report/ledger routing around the unchanged runtime source `8b9614a`. Its SHA and the [analysis source](analysis.py) SHA are separately bound by the new freeze. Exact-source checkpoint validation remains intact. The separate [ledger](ledger.json) permits one LM attempt and two active hours including preparation, review and the selected checkpoint's once-only test. No automatic repeat is allowed.

Use the existing pinned `.venv` and prepared data. The completed execution used the commands below after reviewer approvals. The sole allocation and once-only test are consumed; these commands do not authorize another run or test:

```sh
.venv/bin/python -m unittest discover -s research/phase5_target_retry -p 'test_retry.py' -v
.venv/bin/python research/phase5_target_retry/retry.py freeze
.venv/bin/python research/phase5_target_retry/retry.py run
```

The run performs two normal-pressure checks thirty seconds apart before allocation. It starts from scratch and saves under the unique ignored path `.phase5_target/runs/retry01-lm-targetquality-C32-s5`. The wrapper snapshot is retained alongside the original runtime snapshots. A second resource event stops execution; no applications are closed and no limits are relaxed.

After the parent selects the exact stopping checkpoint:

```sh
.venv/bin/python research/phase5_target_retry/retry.py test
.venv/bin/python research/phase5_target_retry/retry.py analyze
.venv/bin/python research/phase5_target_retry/retry.py close
```

Keep the session open through final review, then close it explicitly. A dead process is reconciled with `retry.py reconcile`; reconciliation charges the full cap when live counters are lost and does not create another slot.

Read-only reproduction of the analysis and retained-evidence checks:

```sh
.venv/bin/python research/phase5_target_retry/retry.py analyze
.venv/bin/python research/phase5_target_retry/evidence.py --local --historical
```

The [evidence index](evidence_index.json) binds the retry source, approved gates, preflight, report and analysis. Local verification checks the exact saved runtime/wrapper, round journal and checkpoint files; historical verification checks the original target, FLOP-matched and initial Phase 5 packages without rewriting them. Mutable ledger and interpretation documents are excluded from the index. No new figures are needed for this one-run amendment; the paired tables in RESULTS retain every seed and both accounting policies.

The amended clean-retry analysis pairs this run with the eight retained successful endpoints, while preserving the original failed attempt. It checks exact initial/160/352-step reconstruction against the original run. Failure-inclusive traffic cannot be known exactly because the original run lost partial counters; recovery sums and ratios using that retained traffic are lower bounds and cannot establish an exact failure-inclusive communication pass. The holdout and seeds are already seen, and this authorized recovery is not retroactive prospective confirmation.
