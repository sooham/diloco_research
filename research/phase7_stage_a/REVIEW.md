# Stage A independent review

**Approved on 2026-11-03.** The parent reviewed the delegated execution and independently verified the downloaded checkpoints locally, without another GPU run.

- `verify_freeze()` passed: the approved source, configuration and environment specification remain unchanged.
- The operational ledger contains only `A-correctness`, one successful session, exit 0, taking 27.9153 seconds within its 600-second cap.
- All 19 ledger-bound artifact SHA-256 hashes match the downloaded files, including the report and CPU/uninterrupted/resumed proof checkpoints.
- Repeating `same_states(cpu-reference, uninterrupted, exact=False)` passed the frozen relative tolerance `1e-4` and absolute tolerance `1e-5`; optimizer step counters are exact.
- Repeating `same_states(uninterrupted, resumed, exact=True)` passed exact tensor equality. These checks cover all four workers' parameters, outer states and native optimizer states.
- Reviewed the preflight, report, scoped memory measurements and documentation. No runtime code, historical evidence, tolerance or attempt limit changed.

The isolated Python 3.12.12 environment with locked Torch 2.9.1+cu126 dependencies was a reviewed adaptation to the rental's existing Ubuntu container. This does not validate the proposed Docker image. The separate cgroup-v1 memory check supplements the frozen preflight's cgroup-v2 check.

This approves the single-GPU correctness gate only. Four-GPU execution and larger-model quality/communication measurements remain pending. The local checkpoints and original ledger must be preserved for subsequent stages; Stage A must not be rerun under a reset ledger. Provider shutdown was not performed.
