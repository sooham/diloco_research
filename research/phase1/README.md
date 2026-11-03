# Phase 1: Can we combine OSP with decentralized DiLoCo?

## The idea

We want to combine two ways of reducing communication during training:

- **OSP reduces how much each worker needs to send.** Each worker trains a smaller, overlapping part of the model.
- **DiLoCo reduces how often workers need to send updates.** Workers train locally for several steps before synchronizing.

If the combination works, workers could communicate smaller updates less often, while also using less memory than workers holding full models.

**The main question is: can OSP plus decentralized DiLoCo reach the same model quality with less total communication?**

## What we already know

The supplied OSP paper reports that workers can train overlapping subnetworks and preserve model quality at some tested sizes and overlap settings. Reducing the subnetwork too far can hurt performance. These results use frequent synchronization; they do not establish that the same settings will work with long periods of independent training. See the [paper audit](OSP_EVIDENCE.md).

[DiLoCo](https://arxiv.org/html/2311.08105) shows that full-model replicas can train locally between synchronizations. [OpenDiLoCo](https://arxiv.org/html/2407.07852v1) demonstrates this approach across geographically distributed resources.

The individual results make the combination worth investigating. They do not prove that its benefits will carry over automatically.

## What we need to find out

When two workers train the same block independently, their copies drift apart. OSP normally prevents this by combining their gradients every step. With DiLoCo-style training, we must decide how to combine their updates after several local steps, including how to handle the optimizer's stored state.

We need to answer three practical questions:

1. **How much overlap do workers need?** Enough to preserve training quality, while keeping each worker's model small.
2. **How long can workers train independently?** Longer intervals reduce communication, but may make their models harder to combine.
3. **Do the savings survive a complete training run?** Smaller messages are not enough if reaching the same quality requires many more updates or much more computation.

Decentralized communication also needs to connect the workers that share each component. We can start with coordinated synchronization rounds; decentralization does not require making everything asynchronous immediately.

## What would count as success?

Compare three starting points:

| Method | Model held by each worker | Synchronization |
|---|---|---|
| Standard OSP | An overlapping subnetwork | Every training step |
| Full-model DiLoCo | A full model replica | After several local steps |
| OSP + decentralized DiLoCo | An overlapping subnetwork | After several local steps |

Success means reaching a predefined full-model quality target with less total communication than the relevant baselines, while retaining useful memory savings. We must also report training time, computation and data consumed so that hidden costs do not make the comparison misleading. Count the cost of assembling and evaluating the full model too.

The idea is unsuccessful in a tested setting if quality falls too far, extra training erases the communication savings, or the synchronization machinery erases the memory advantage. Exact targets and fair comparison rules belong in Phase 2.

## Is the combination new?

**We do not know yet whether our eventual method will be a new research contribution.** Closely related ideas already exist:

- [ResIST](https://arxiv.org/html/2107.00961v2) trains smaller, sometimes overlapping networks locally before combining them.
- [DisPFL](https://arxiv.org/html/2206.00187v1) exchanges shared parts of sparse models between peers, primarily to produce personalized models.
- [Partial Parameter Updates](https://arxiv.org/html/2509.22418v1) combines partial updates with infrequent communication, but workers still run the full model in the forward pass.
- [GASLoC](https://arxiv.org/html/2606.11081v1) combines local training with decentralized peer communication.

These are important comparisons. Making OSP work with decentralized DiLoCo would establish feasibility; showing what our method adds beyond existing work is a separate requirement. The [source register](SOURCES.md) records the broader review and incomplete source coverage.

## Where we start

Start with a fixed group of workers and fixed overlapping subnetworks. First define how their updates are combined, then validate the protocol locally and test tiny models. Worker failures, changing membership and elaborate communication schedules can wait until we know whether the basic combination works.

The earlier Phase 1 report proposed a specialized synchronization scheduler. That was too narrow too soon. **Scheduling is a possible later direction, not the project's starting commitment.** The earlier [review](REVIEW.md) remains a record of that assessment; its scheduler-specific targets do not govern this revised direction.

Phase 1's literature review is complete, with documented limitations. The [Phase 2 design](../phase2/README.md) is now complete and reviewed; Phase 3 has not started. No implementation, training experiments or GPU rentals have occurred. The two supplied OSP PDFs remain the authoritative references for this project.
