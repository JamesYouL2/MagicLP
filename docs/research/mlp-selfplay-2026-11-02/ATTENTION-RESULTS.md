# E6: completed imitation training, preliminary gameplay

Snapshot: **2026-11-06 16:01:59 PST / 2026-11-07 00:01:59 UTC**.
All five fresh six-epoch trainings completed. The detached evaluator has
started automatically: **25/88 reports complete**, with a running heartbeat
and empty training/evaluation error logs at capture. The queue continues
independently of this note. This is an interim result, not a final verdict.

Attention improves imitation loss over the same-width plain model in both
seeds, but its comparison with the wide model is mixed. The first completed
gameplay block does not demonstrate a strength gain. Finish the planned
evaluation before choosing the next training comparison.

## Experiment and evidence

[ATTENTION-REVIEW.md](ATTENTION-REVIEW.md) governs the design and correctness
checks. `a1` has one four-head self-attention block at object width 64; `n64`
has the same widths without attention; `w4` has object width 128 without
attention. Other trunk/head widths, training corpus and optimizer schedule
are fixed. Seeds are 24 and 41; w4/24 is the historical E5 r4 checkpoint,
not a sixth fresh training. Every model is evaluated at epoch 6, without
selecting a checkpoint from its loss or gameplay results.

All arms use 599,500 training games and the same 500-game holdout
(53,368 decisions), with Deep18 imitation labels. The first SSH-owned
a1/24 attempt stopped after three epochs. Its artifacts are preserved but
excluded from these comparisons; successful a1/24 uses attempt 002.
The other four fresh runs use attempt 001. An interrupted attempt restarts
from initialization; this is not optimizer-state resume.

[ATTENTION-SNAPSHOT.json](ATTENTION-SNAPSHOT.json) records all six learning
curves, checkpoint/weight/metrics hashes, the 25 completed report hashes,
gameplay statistics and holdout breakdowns. It contains aggregate evidence,
not per-game streams. Training fields with unavailable NaN values are
omitted; retained fields are finite JSON numbers. The live status in that
file is historical as of capture.

Worker artifacts remain under `C:\Users\simwork\work`:

- `attention-e6-v2`: frozen Stage A sources, corpus manifest, successful
  training receipts, attempts, diagnostics and logs.
- `attention-e6-evaluation`: evaluation manifest, frozen policies,
  `models.json`, diagnoses, raw paired reports and hash receipts,
  `summary.json`, `RESULT.md`, heartbeat and logs.
- `attention-e6`: isolated actor on frozen engine
  `b5439949784d6ed3230b08dfe498a5ade3aa1f74`, with the verified attention
  inference overlay. This evaluates Deep18, not latest Deep19.

Pinned manifest SHA-256 values:

| Artifact | SHA-256 |
|---|---|
| Training manifest file | `9e84f4881c419c5dfa53dc7a5fdcb92476699054b73bde5f76fc653775ee0526` |
| Evaluation manifest file | `a4f94d1f417b9870f40bfc361a871c1dd61811957b6c3088611cb20a50aff816` |
| Dataset manifest file bytes | `91d95d65a7a884335613a61c76e54952ebe9daed02ccd6779c3c60fef2b5cba7` |
| Dataset mapping, canonical sorted JSON | `f2caa78788f65def2a63ba5b11d8775d4d553bdd72a57a17abb669a7227c3aeb` |

The last two hashes intentionally use different serializations of the same
mapping; the training manifest pins the canonical mapping hash. The evaluator
verifies successful training receipts before copying policies. A separate
read-only check after capture verified all 27 then-completed raw report
hashes against their receipts, including the 25 in this snapshot.

## Final training results

CE is held-out cross entropy; lower is better. Accuracy is agreement with
the imitation teacher. Training time sums the six `train_s` records, including
shard I/O and epoch-end scoring; it excludes initial loading, separate
diagnostics, checkpoint writes and interrupted attempts. Historical
w4/24 timing comes from its earlier run and is not a contemporaneous cost
control.

| Arm | Seed | Epoch-6 CE | Accuracy | Six epochs, minutes |
|---|---:|---:|---:|---:|
| a1 | 24 | 0.356690 | 89.153% | 114.0 |
| n64 | 24 | 0.364159 | 88.862% | 86.7 |
| w4, historical | 24 | 0.354707 | 89.269% | 148.8 |
| a1 | 41 | 0.355553 | 89.173% | 113.7 |
| n64 | 41 | 0.365671 | 88.922% | 87.6 |
| w4 | 41 | 0.356748 | 89.267% | 99.5 |

Attention reduces CE relative to n64 by 0.007468 / 0.010118
(2.05% / 2.77%) for seeds 24 / 41. Accuracy improves by 0.290 / 0.251
percentage points. Its recorded training time is about 31% / 30% longer.
These sequential runs are measurements on this worker, not an isolated
hardware benchmark or a wall-time-matched learning comparison.

Relative to w4, attention CE is 0.001983 worse at seed 24 and 0.001194
better at seed 41; its accuracy is slightly lower for both seeds.
There is no consistent wide-model imitation advantage.

All six curves still improve from epoch 5 to epoch 6, under the planned
cosine learning-rate schedule. That does not establish an unbounded learning
curve or a higher strength ceiling: it would take a controlled extension to
test a plateau, and lower CE alone did not establish stronger play in E5.

## What attention appears to learn

Separate bounded diagnostics reproduce the overall training-log metrics to
small floating-point differences. Below, CE deltas are a1 minus the
same-seed control; negative is better. These are descriptive chosen-action
buckets, without a causal attribution test.

| Teacher action | Decisions | vs n64, seed 24 | vs n64, seed 41 | vs w4, seed 24 | vs w4, seed 41 |
|---|---:|---:|---:|---:|---:|
| Cast | 10,841 | -0.01726 | -0.01931 | +0.00388 | -0.00263 |
| Activate | 4,585 | -0.00789 | -0.00920 | +0.01023 | +0.01860 |
| AddBlock | 2,249 | -0.01974 | -0.03232 | -0.00568 | -0.01075 |

Blocking loss improves against both controls in both seeds. Cast gains
against n64 do not consistently survive the wide comparison. Activate loss
is worse than wide in both seeds, and Activate accuracy is slightly worse
even than n64. This supports investigating relational blocking capacity;
it does not show that attention has solved targeting or activation choices.
Cast can contain targeting internally, so this breakdown cannot isolate all
target-selection decisions.

## Preliminary gameplay

Each report uses 1,000 mirrored deals / 2,000 games, eight workers, a
1,000-step limit, and half credit for draws/caps. Scores below are attention's
score against its control. Intervals use the mirrored-pair scores, not
independent individual games. These are unadjusted descriptive 95% intervals.

The snapshot contains one complete curated10 block at evaluation seed base
730000000, its two timing controls, and three reports of the next block.
There are no training32 results in this snapshot. The following table shows
all completed primary direct comparisons, without choosing favorable panels.

| Evaluation seed | Training seed | Control | a1 score | Paired 95% CI | One-sided sign p |
|---:|---:|---|---:|---|---:|
| 730000000 | 24 | n64 | 51.175% | 49.606–52.744% | 0.0858 |
| 730000000 | 24 | w4 | 49.975% | 48.533–51.417% | 0.5801 |
| 730000000 | 41 | n64 | 50.200% | 48.741–51.659% | 0.4467 |
| 730000000 | 41 | w4 | 48.750% | 47.225–50.275% | 0.9582 |
| 740000000 | 24 | n64 | 49.625% | 48.207–51.043% | 0.7533 |
| 740000000 | 24 | w4 | 49.100% | 47.603–50.597% | 0.8799 |

Every completed primary interval includes 50%. This is inconclusive,
not evidence of equivalence. Do not pool training seeds or select an arm
from these incomplete historical panels.

For context, the complete first block gives these anchor scores:

| Model | vs Deep18 | vs quick10 |
|---|---:|---:|
| a1/24 | 45.125% | 66.775% |
| n64/24 | 44.600% | 65.175% |
| w4/24 | 46.100% | 64.825% |
| a1/41 | 44.975% | 66.350% |
| n64/41 | 44.900% | 66.575% |
| w4/41 | 45.025% | 67.175% |

Matched-deal attention-minus-control Deep18 gains also have intervals
crossing zero in every available same-seed comparison; see the snapshot.
These imitation policies do not beat Deep18 on this block. These are not
PPO-trained results and cannot predict a future PPO margin against Deep19.

First-block a1/n64 matches run at about 138 games/s, a1/w4 at 105–106,
a1/quick10 at 196–201, and n64/quick10 at 314–321. Mixed-policy games/s
depends on both policies and their trajectories. It is not isolated forward
latency, and repeated r4 timing controls are not extra strength samples.

## Remaining work and decision

Let the existing evaluator finish its 88 reports / 176,000 games. It will
cover both evaluation seeds for curated10 and training32, update aggregate
results after each report, and preserve receipts for resumption. Inspect it
using the [read-only status command](../../../ml/mlp_selfplay/remote/README.md).
The detached process survives an SSH disconnect; it does not automatically
recover from a machine reboot or launch PPO when done.

After completion, review direct comparisons, matched anchor gains, caps and
cost together. If attention remains competitive, a bounded, matched PPO
comparison against plain w4 can test the proposed higher learning ceiling;
use both training seeds, a fixed decision budget and recorded wall time.
Do not discard n64's attribution evidence or claim a PPO gain from these BC
results. Keep the already reserved confirmation panels unused until a
candidate is selected. Additional attention blocks, vocabulary changes and
transfer would each add a new factor and are not justified by this snapshot.

Both current pods are FRA, training32 was seen during training, and the
evaluation seeds are historical exploratory panels. No cross-format,
latest-Deep or production-promotion claim follows from this note.
