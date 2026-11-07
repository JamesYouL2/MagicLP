# E6 attention plan review and executable revision

2026-11-05. Owner requested critique, implementation and experiment launch.
This revision governs the run; [ATTENTION-PLAN.md](ATTENTION-PLAN.md) retains
the original proposal. Research only: no seated policy or engine change.

**Latest evidence:** [ATTENTION-RESULTS.md](ATTENTION-RESULTS.md) records all
five completed fresh trainings, the final 88-report gameplay result and the
decision (no matched attention PPO comparison; PPO continues from w4).
The launch and handoff observations below retain their original timestamps.

## Findings

1. **The main arm changes two factors.** Narrowing the object encoder from
   128 to 64 and adding attention cannot isolate attention's effect. Add
   `n64`, identical to `a1` except for zero attention blocks. Retain w4 as
   the practical strength/throughput control. A smaller parameter count does
   not by itself attribute an improvement to attention.
2. **The action-kind argument is a hypothesis.** Cast/Activate/AddBlock
   mistakes can reflect teacher ambiguity, missing state or optimization,
   not just relational capacity. Their loss shares do not establish the
   cause. Report their per-decision loss and accuracy without making the
   proposed 50%-of-gain attribution a gate.
3. **Offline loss is not playing strength.** The earlier epoch ablation
   improved loss without improving play. Do not select architecture winners
   or discard playable arms solely from a holdout-loss threshold estimated
   from only two training seeds. Evaluate both narrow arms in paired play;
   use measured cost and correctness to bound subsequent work.
4. **Eight significant Deep blocks versus six is not a paired comparison.**
   For a superiority claim, require direct attention-PPO versus plain-PPO
   on matched deals, with both evaluation seeds per pod, paired intervals
   and sign tests. A difference in significance is not significance of a
   difference. Keep descriptive Deep panels beside that comparison.
5. **Historical panels are exploratory.** Reuse them to connect to E5, but
   use new, disjoint seed bases for confirmation after architecture selection.
   Do not pool correlated checkpoints as independent observations. Specify
   which snapshot pairs play each other before a future PPO comparison.
6. **Control compute by measurement.** MAC estimates omit allocation,
   normalization, softmax, attention's quadratic token cost and GPU padding.
   Measure forward time and games/s beside a repeated plain control on the
   same worker. Report both decision-matched and wall-time-matched progress;
   do not infer a fixed wall-time ratio from games/s alone.
7. **Keep the first test bounded.** Defer `a2`, `x1`, auxiliary heads and
   history. They test distinct hypotheses and multiply training cost. The
   reference-system claims in the draft are context, not independent evidence
   for this engine. The precise cause of the earlier host allocation failure
   remains unproven; check resources rather than assuming it.

## Implemented block

After `obj2`, before sum/max pooling and source/target action readout:

```
x = x + MultiHeadSelfAttention(LayerNorm(x))
x = x + Linear(2d -> d)(ReLU(Linear(d -> 2d)(LayerNorm(x))))
```

One block, four heads, object width d=64; feed-forward width 128. Attention
reads only the decision's encoded visible objects. No positional embeddings,
history, action tokens or hidden-zone inputs. Sum/max pooling and the existing
factorized action head remain. The Rust implementation also supports the
prototype's stacked-block exports so the file format need not change again.

Plain nets retain `MLPW1`. Attention uses `MLPW2`: magic, block count u32,
head count u32, tensor count u32, then the existing named tensor records.
All integers/data are little endian. Head count is explicit because tensor
shapes alone do not encode it. Old actors reject the new magic; new actors
load both formats and reject invalid counts, shapes, extra/duplicate tensors
and trailing bytes. LayerNorm uses epsilon 1e-5 and biased variance, matching
the Python block. Rust has no padding inside a single decision.

## Stage A launch contract

| Arm | Embedding | Object width | Trunk | Action head | Attention |
|---|---:|---:|---:|---:|---|
| w4 | 64 | 128 | 512 | 256 | none |
| n64 | 64 | 64 | 512 | 256 | none |
| a1 | 64 | 64 | 512 | 256 | one block, four heads |

Use seeds **24 and 41**. Original E5 r4 is w4/24; preserve and reuse that
checkpoint as the historical control. Five fresh trainings run sequentially:
a1/24, n64/24, a1/41, n64/41, w4/41. Record the historical control separately
from fresh runs; do not imply it was retrained with the updated exporter.

All fresh arms use r4's exact fixed corpus: e5/r4 shards 000–198 for training,
e5/r4 shard 199 held out, plus all e1 and e4/r1–r3 shards. This is 1,199
training shards / **599,500 training games**, with 500 held-out games.
Hash every shard's JSON and binary plus features, source and original weights.
No new games are collected. Six epochs, minibatch 2,048, cosine LR starting
at .001, static card features, delta decay 1.0, CUDA and three learner threads.
Diagnostic batches are bounded separately to avoid large attention padding;
diagnoses calculate per-decision metrics on the same holdout and fixed sample
from the full training corpus. They do not change optimizer updates.

`remote/attention.py` pins inputs in `manifest.json` and `dataset.json`, holds
an OS lock, preserves failed attempts, and restarts interrupted training in a
new attempt (bc.py has no optimizer resume). Successful runs require six epoch
records and matching checkpoint/weight/metric hashes. It emits 15-second
training heartbeats with interval CPU and GPU usage at BelowNormal priority.
No automatic PPO launch or architecture adoption is implemented in this stage.

Stage B ports/verifies the actor before using trained attention weights in
games. Check Python/Rust values/logits within 1e-5, legal stored choices and
log-probabilities, and byte-identical game blocks with one/three workers on
FRA and HOB. HOB uses a freshly initialized HOB-compatible parity model;
it does not establish transfer of trained FRA weights. Synthetic cases cover
zero, one, seven and 97 objects and two blocks. Check plain models too.

Then measure each trained arm against the frozen worker actor's Deep v18,
quick v10 and r4 on the existing two FRA pods. Reproduce prior panels first;
reserve seed bases 810000000/820000000 (curated10) and 830000000/840000000
(training32) for confirmation. Both pods remain FRA, and training32 was seen
in training. No production or cross-format promotion claim follows.

## Verification and worker provenance

Local `sim-dev` actor tests pass for the Torch golden fixture and malformed
attention metadata. Three Torch tests cover padding/empty decisions,
permutation with remapped references and both weight headers. The remote
driver suite passes all 13 tests, including its existing PPO checks. The three
sim authoring files pass (1,080 tests, two skipped). Scoped actor Clippy and
sim formatting pass. The release sim closure and full workspace gate were
not run locally, per this machine's resource restrictions.

Eight-game gameplay parity panels pass with deterministic one/three-worker
game blocks. Maximum absolute logit errors: FRA attention **3.87e-7**,
HOB attention **3.58e-7**, FRA plain w4 **2.38e-7**, against tolerance 1e-5.
Values and stored log-probabilities also pass their checks. These establish
inference correctness, not playing strength.

Windows verification on the frozen engine also passed both Rust tests and
all three eight-game panels: FRA attention logit error 4.02e-7, HOB attention
3.28e-7, FRA plain 2.98e-7. All game blocks were byte-identical across worker
counts; values and stored log-probabilities passed too.

The Windows actor is built in an isolated checkout of frozen engine commit
`b5439949784d6ed3230b08dfe498a5ade3aa1f74`, with only `net.rs`, its test module
and the golden fixture overlaid. The existing release actor and previous
PPO evidence remain unchanged. Build outputs and logs are under
`C:\Users\simwork\work\attention-e6`; training uses frozen sources under
`C:\Users\simwork\work\attention-e6-v2`. The initial directory's training
attempt was stopped to fix monitoring of Windows venv redirector children;
all initial artifacts are preserved. Windows denied `taskkill /T`; targeted
`Stop-Process` calls subsequently stopped the verified old driver/learner tree.
CPU heartbeats now
sample the live learner process tree through Toolhelp without admin/WMI.
Very short-lived child processes that exit between samples are a lower-bound
limitation; the learner process persists throughout each arm.

**Launch observed, 2026-11-05:** active driver PID 30716, `a1` seed 24,
attempt 001. Source/corpus verification completed before launching the learner.
Early heartbeats measured 0.93–0.94 CPU cores while loading data. Their device
GPU readings included the old attempt, so they do not establish GPU use by
the revised learner. The learner log is `a1-seed-24/attempt-001/train.log` beneath the
active study; driver logs are `experiment.log` and `experiment.err`.
This is launch/health evidence, with no completed epoch or strength result
claimed. The remaining four fresh trainings are queued sequentially.

Frozen dataset SHA-256:
`f2caa78788f65def2a63ba5b11d8775d4d553bdd72a57a17abb669a7227c3aeb`.
Worker `manifest.json` SHA-256:
`9e84f4881c419c5dfa53dc7a5fdcb92476699054b73bde5f76fc653775ee0526`.
The manifest records each frozen source/input hash; `dataset.json` records
all 2,400 corpus JSON/binary hashes.

## Evaluation handoff (2026-11-06)

The original SSH-owned driver stopped after three epochs of a1/24. Attempt
001 reached holdout CE 0.384079 (wide r4 at epoch 3: 0.381073); these are
partial learning curves, not a finished architecture verdict. A detached
restart preserves attempt 001 and retrains from initialization in attempt
002. Windows reported the new launcher outside the SSH job; the restart
receipt is in `attention-e6-v2/restart-detached.json`.

The separate `remote/attention_eval.py` handoff waits for all five successful
trainings and diagnoses before launching any games. Its bounded plan is 88
reports / 176,000 games: direct a1/n64 and a1/w4 matches for both training
seeds, each arm against Deep18/quick10/r4, plus repeated r4 self-controls for
timing. It uses the existing two FRA pods and historical seed panels above,
preserving confirmation seeds. Final epoch 6 is used for every model;
checkpoint choice does not depend on CE or observed strength.

The queue pins all inputs, validates completion and correctness, hashes
report receipts, and preserves interrupted attempts. It produces individual
paired half-draw-score intervals and sign tests, matched-deal anchor-score
differences, caps, games/s, and per-kind/per-action-count holdout CE/accuracy
changes. It does not pool training seeds or timing repeats into independent
strength evidence. These are research measurements, not the bot22 production
seating gate. Read-only status inspection detects stale heartbeats and saved
failures without changing training. Operational commands and recovery limits
are in `ml/mlp_selfplay/remote/README.md`.

**Deployment verified:** local remote-driver suite: 21 tests passed. The
deployed Windows subset (evaluation, training receipts and paired statistics)
passed all 16 tests. A four-game, one-worker smoke match loaded the trained
a1/24 epoch-1 attention weights and historical r4 in the new actor. Both
mirrored deals completed with zero invalid/internal/error counters and a
matching holdout encoder. Its two-pair score is plumbing evidence only.

The detached evaluator is installed at
`C:\Users\simwork\work\attention-e6-evaluation`. Launcher PID **35556** was
verified outside the SSH job. `status.json` reports `waiting-for-training`;
the training heartbeat is active with two completed epochs in a1/24 attempt
002. No full evaluation panel has run yet. The deployed manifest SHA-256 is
`a4f94d1f417b9870f40bfc361a871c1dd61811957b6c3088611cb20a50aff816`.
`manifest.json` pins the 88-report plan, actor/input hashes and these sources:

- `attention_eval.py`: `13458c3af69028499d8d1893c9fbf10a6ef920258190a9dca2a8d881c3095be0`
- `attention_results.py`: `ce3f22d0b59aae02726dd131d9138225b41fd6f7257451d024b12cbdd7ae80ba`
- `attention_status.py`: `fb1111fbb87302d0b3186719fe08b74e5a15336ab9d230ba92b4022c8e9378bd`

The local governance gate passed crate stamps and backlog validation, but
`test:scripts` had one environment failure (567 passed): Windows PowerShell
refused the existing `bot83-disagreement-slices.ps1` test under its execution
policy. A scoped environment-only retry reproduced the same refusal. No
machine policy was changed. The research size gate passed separately; CI
must verify the broader script suite. No Rust sources changed in this handoff.
