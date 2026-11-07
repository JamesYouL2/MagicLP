# E6: attention imitation training and gameplay results

Final: **88/88 reports complete** (176,000 games), the evaluator state
`complete` on 2026-11-06 with empty training/evaluation error logs. The
final aggregate report is [ATTENTION-FINAL-RESULT.md](ATTENTION-FINAL-RESULT.md)
(a copy of the evaluator's `RESULT.md`).
[ATTENTION-SNAPSHOT.json](ATTENTION-SNAPSHOT.json) is the earlier 25-report
capture and keeps its training curves, hashes and holdout breakdowns.

**Verdict: attention does not show a strength gain at the imitation stage.**
Attention improves imitation loss over the same-width plain model in both
seeds, but it does not beat the wide plain model (w4) in play. Across both
pods and both evaluation seeds, all 16 direct a1-vs-control intervals include
50%. Every model loses to Deep18 by a similar margin. PPO continues from w4
(E5 r4, seed 24), and the attention checkpoints are kept.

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
curves, checkpoint/weight/metrics hashes, the 25 report hashes completed at that capture,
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

## Gameplay

Each report uses 1,000 mirrored deals / 2,000 games, eight workers, a
1,000-step limit, and half credit for draws/caps. Intervals use the
mirrored-pair scores, not independent individual games; they are unadjusted
descriptive 95% intervals. The evaluation ran two pods (curated10, and
training32, which was seen in training) at two evaluation seed bases each.
Training seeds are not pooled.

Direct a1 score against its same-seed control, every block:

| Pod | Eval seed | Seed | vs n64 | vs w4 |
|---|---:|---:|---:|---:|
| curated10 | 730000000 | 24 | 51.18% (49.61–52.74) | 49.98% (48.53–51.42) |
| curated10 | 730000000 | 41 | 50.20% (48.74–51.66) | 48.75% (47.23–50.28) |
| curated10 | 740000000 | 24 | 49.63% (48.21–51.04) | 49.10% (47.60–50.60) |
| curated10 | 740000000 | 41 | 50.72% (49.31–52.14) | 49.25% (47.78–50.72) |
| training32 | 750000000 | 24 | 49.60% (48.16–51.04) | 50.42% (48.87–51.98) |
| training32 | 750000000 | 41 | 49.48% (47.98–50.97) | 48.83% (47.34–50.31) |
| training32 | 760000000 | 24 | 50.38% (48.83–51.92) | 50.62% (49.19–52.06) |
| training32 | 760000000 | 41 | 51.20% (49.74–52.66) | 50.02% (48.59–51.46) |
| **mean of four blocks** | | 24 | **50.20%** | **50.03%** |
| | | 41 | **50.40%** | **49.21%** |

The smallest one-sided sign p for a1 is 0.056 (vs n64, seed 41, 760000000).
Against w4, a1 is at or below 50% in five of eight blocks. In seed 41,
a1 is below w4 in three of four blocks and averages 49.2%.

Anchor scores, mean of the four blocks (per block in the final report):

| Model | vs Deep18 | vs quick10 |
|---|---:|---:|
| a1/24 | 46.46% | 69.94% |
| n64/24 | 46.43% | 69.06% |
| w4/24 | 46.92% | 69.61% |
| a1/41 | 46.82% | 70.46% |
| n64/41 | 46.56% | 69.54% |
| w4/41 | 46.95% | 70.82% |

w4 is the best Deep18 anchor score in both seeds, by 0.1–0.5 points.
Matched-deal attention-minus-control gains against Deep18 have intervals
that cross zero in all 16 comparisons. Against w4, the Deep18 gains are
negative in six of eight. The one interval that excludes zero, +1.95 points
vs w4 on quick10 (seed 24, 730000000), is one of 32 comparisons and does not
replicate. These imitation policies do not beat Deep18. They are not
PPO-trained results and do not predict a PPO margin against Deep19.

Cost: on curated10, a1/w4 matches ran at 105–110 games/s and n64/w4 at
131–134. Mixed-policy speed depends on both policies, so this is not an
isolated forward latency. a1 also trained about 30% longer than n64. Caps total 110 over curated10's 40 strength reports and 420 over
training32's 40, at most 21 in one 2,000-game report. Timing controls
replay the same deals and are not strength samples.

## Decision

Attention's lower imitation loss does not turn into stronger play against
any control or anchor. That rules out the planned matched PPO comparison
of attention against w4. A PPO gain from attention is still possible, but
nothing measured here predicts one, and the comparison would double the
PPO budget. PPO continues from w4 (E5 r4, seed 24). The a1 and n64
checkpoints, receipts and reports stay on the worker under
`C:\Users\simwork\work` for later reuse. The blocking-loss gains above are
the one descriptive lead for attention. Re-test it only on a PPO-trained base,
not as another imitation comparison.

The confirmation panels were never used. Both pods are FRA, training32 was
seen in training, and the evaluation seeds are historical exploratory
panels. No cross-format, latest-Deep or production-promotion claim follows
from this note.
