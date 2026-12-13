# How to trace and verify osp_gpu

Start with the [experiment rules](README.md#experiment-rules) and the six-step [specification() fixture](tests/test_config.py). Keep the residual model, four workers, manual gradients and socket transport for the first pass. C3 means three local steps per synchronization round. Six steps give you two rounds, so you can check which state survives the first boundary.

## First pass — follow one parameter

Run this from the repository root with PyTorch installed. It resolves metadata without constructing a model or starting workers.

```sh
python3 - <<'PY'
from osp_gpu.tests.test_config import specification
from osp_gpu.run import resolve
for arm in ('R', 'O', 'D3', 'C3', 'A3'):
    spec = specification()
    spec['experiment']['arm'] = arm
    _, plan, _ = resolve(spec)
    print(arm, plan['H'], plan['holders']['blocks.1.fc1.weight'],
          plan['P'], plan['P_i'], plan['socket_training_payload_bytes_per_round'])
PY
```

| Arm | Holders of blocks.1.fc1.weight | Parameters per worker | Planned socket tensor bytes per round | Rounds in six steps |
|---|---|---:|---:|---:|
| R | 0, 1, 2, 3 | 26,210 | 629,040 | 6 |
| O | 0, 3 | 17,698 | 356,656 | 6 |
| D3 | 0, 1, 2, 3 | 26,210 | 629,040 | 2 |
| C3 | 0, 3 | 17,698 | 356,656 | 2 |
| A3 | 0, 3 | 17,698 | 356,656 | 2 |

The union has 26,210 parameters throughout. Compare D3 with C3 to isolate ownership, then O with C3 to see how the update rule and frequency change. Half coverage still gives each worker about 68% of all parameters because some components are shared. The table predicts training tensor payload only. It says nothing about the number of steps to comparable quality.

Read each row below with the question in mind. Follow the named functions first and return to validation branches on the second pass.

| Order | Open in this order | What should you be able to verify? |
|---|---|---|
| 1 | [__main__.main](__main__.py) → [run.resolve](run.py) → [config.experiment and configuration](config.py) | Which inputs become H, coverage, local_updates and outer_momentum? Why does changing six steps to seven invalidate C3? See [test_config](tests/test_config.py). |
| 2 | [models.model_config](models.py) → [ownership.assignment_for, parameter_shapes, manifest](ownership.py) | Draw the six block holder lists. Derive P by counting each named tensor once and P_i by counting only tensors held by worker i. Derive the payload as two FP32 transfers per extra holder per element. |
| 3 | [models.make_model, Model, ResidualBlock, initialize_parameters, parameter_map](models.py) | Trace Model.forward for workers 0 and 1. Which blocks are absent? Why should the same named tensor start identically on 0 and 3 despite different neighbors? Compare [test_models](tests/test_models.py) and the [original fixture](tests/fixtures/original_models.py). |
| 4 | [data.Stream.from_config, batch_for, ids](data.py) → [device.setup and autocast](device.py) | How do step and worker ID choose examples? Distinguish the effective batch from the microbatches used to accumulate one gradient. See [test_data](tests/test_data.py). |
| 5 | [optim.optimizer and schedule](optim.py) → [state.Worker, release, validate, hashes, state_hash](state.py) | Sketch current parameters, reference x, outer momentum b and local AdamW moments separately. Which must agree across holders? Which can differ? Check the LR floor in [test_optim](tests/test_optim.py). |
| 6 | [algorithms.local_steps and synchronize_round](algorithms.py) → [tests.reference.Reference.advance](tests/reference.py) | Locate each optimizer step, clipping operation and average. Compare the two implementations line by line. The reference spells out the recurrence separately but shares helpers including Stream and schedule. |
| 7 | [messages.Endpoint](messages.py) → [transport.Endpoint, SocketTransport.mean and clipping_factor](transport.py) | Trace one tensor out and back. Check how averaged gradients reach parameter.grad and why only the first holder contributes each squared norm. See [test_transport](tests/test_transport.py). |
| 8 | [runtime.ProcessTraining._advance and agree](runtime.py) beside [worker.worker_main](worker.py) | Pair every send with its receiver. Who computes the mean? Who checks hashes? Where can a failed worker prevent evaluation or saving? See [test_runtime](tests/test_runtime.py). |

### Pencil check for step 6

For one scalar held by workers 0 and 3, suppose x = 10, b = 0 and their weights after local AdamW are 8 and 9. The deltas are 2 and 1. Their mean is 1.5, with no division by H. Under default C3, the new momentum is 1.5 and the new weight is 10 − 0.7 × (1.5 + 0.9 × 1.5) = **8.005**. A3 gives **8.5**. Follow Worker.release to see what becomes the next reference. Neither worker replaces its AdamW moments with the other worker’s.

Now read [the equivalence test](tests/test_runtime.py#L28). Predict why full-coverage O matches R and full-coverage C3 matches D3 in this fixture. C1 still takes local AdamW steps before averaging deltas. O averages gradients before clipping and stepping. Setting H to one cannot remove that distinction.

### Round trace for step 8

```text
coordinator       workers
LOCAL          →  local_steps → LOCAL_DONE
REDUCE         →  synchronize_round among holders → PREPARED
agree             compare candidate hashes at coordinator
COMMIT         →  check candidate hashes → INSTALLED
RELEASE        →  Worker.release → RELEASED
```

The coordinator also sends RELEASE to the evaluator. synchronize_round already writes candidate weights. COMMIT checks the candidate. Only RELEASE updates the reference and outer momentum and permits the next round. Check where the coordinator increments step by H and round by one.

## Second pass — verify what a result means

| Order | Read | Verification task |
|---|---|---|
| 9 | [runtime.evaluate](runtime.py) → [evaluation.evaluator_main](evaluation.py) → [data.evaluation_batches](data.py) | Follow a snapshot from holders into one full union model. Identify the split and loss denominator. For language models revisit [TransformerBlock, Model.tie_weights](models.py) and the embedding alias in the manifest. |
| 10 | [runtime.save](runtime.py) → [checkpoint.save_worker, read_record, restore_worker](checkpoint.py) → [utils.provenance, tensor_hash, write](utils.py) | List what must match on resume. Trace optimizer validation and data position. Read the continuation and source-rejection cases in [test_runtime](tests/test_runtime.py). Provenance hashes every top-level Python file in this package. |
| 11 | [runtime.inspect](runtime.py) → [metrics.communication, add_communication, training_flops_per_step, evaluation_flops](metrics.py) → [run.run_child](run.py) | Reconcile planned payload with actual socket frames, including control and snapshots. Find the two consecutive quality observations, prior-session totals, target exposures, estimated compute, time and per-process memory. |
| 12 | [run.launch](run.py) → [guard.locked, reserve, supervise, finish, reconcile](guard.py) → [__main__](__main__.py) | Distinguish clean pause, failure and lost supervisor. Trace the remaining budget and why a stale complete report cannot override supervisor failure. See [test_runner](tests/test_runner.py). |

## Third pass — change one assumption at a time

13. **Real text.** Follow [corpus.dataset_config, prepare, validate_data](corpus.py) and [tokenization](tokenization.py) into [data.Stream](data.py). Then follow [sharded_corpus.prepare_sharded](sharded_corpus.py) → [token_stream.ShardedSegments](token_stream.py) → [data_verification.verify_data and check_verification](data_verification.py). Check whether changing shard boundaries preserves IDs and whether changes after verification are detected. See [test_sharded_data](tests/test_sharded_data.py).
14. **GPU backends.** Revisit [device](device.py), [worker](worker.py), [transport.NCCLTransport and counted_ddp_allreduce](transport.py), then [algorithms](algorithms.py). Locate the last microbatch in DDP and explain why it avoids a second average. Compare [test_pilot](tests/test_pilot.py) and [test_cuda](tests/test_cuda.py). NCCL operand volume is not measured wire traffic.
15. **Study design and evidence.** Read [comparison.specifications and generate](comparison.py) with [test_comparison](tests/test_comparison.py) and [FULL_C4](FULL_C4.md). Check what is held constant across arms. Read [verify_preliminary.verify](scripts/verify_preliminary.py) alongside the [preliminary report](reports/preliminary_c4/README.md). Treat the working tree’s separate [final_evaluation](final_evaluation.py) and [selection tests](tests/test_final_evaluation.py) as a distinct path outside the main CLI. Trace selection before evaluation and the once-only attempt guard.

Finish by asking whether the reports support a comparison of **total communication to comparable full-model quality**. Check evaluation cadence, target, data use, compute, elapsed time, memory and byte definitions before interpreting a ratio. A single successful round establishes none of those outcomes.

For a first executable check, use the [README validation section](README.md#validation). Start with test_static, test_config, test_optim, test_transport and test_runner. Read opt-in model and CUDA tests as specifications until an authorized validation session.
