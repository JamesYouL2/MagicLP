# Running mlp_selfplay on a remote Windows GPU box

The drivers here ran experiments E1, E4, E5 and the architecture sweep from
`../../../docs/research/mlp-selfplay-2026-11-02/DESIGN.md` on a shared Windows
workstation: 16 cores, an RTX 5090 and a non-admin account reached over ssh
(PowerShell 5.1). They are recorded as they ran, with that account's paths
(`C:\Users\simwork\work`). Change `$Runs` and the venv path before reusing them.

For a new deployment from the current encoder-v2 source, include
`compatibility.py`, `health.py` and `aux_heads.py` alongside train/net/learn/shard,
and include `average.py` for the arms driver. Historical commands and completed
results below retain their original meanings: their old checkpoints are not
automatically qualified for this encoder. Current initialization, resume and
remote final export require matching full checkpoint encoder metadata; an old
or unbound E5 checkpoint is refused, not relabeled. Current SWA/soup preserves
MLPW3's explicit encoder version 2 and cannot mix it with legacy MLPW1/2 weights.
Compatible legacy averaging remains available offline. Use a separate run root
and a compatible current checkpoint for new work; do not mutate ongoing runs.

| File | What |
|---|---|
| `e1.ps1` | E1: plain Deep clones on 40k / 100k / 200k games, then their verdicts. |
| `e4.ps1` | E4: DAgger rounds of 100k games from E1's 200k clone at the default size (capped at round 3). |
| `e5.ps1` | E5: E4 at 2x width for round 3 (retrained on E4 round 3's data), then its own DAgger rounds at 4x width. |
| `sweep.ps1` | One-change architecture sweep (width, depth, attention, epochs, a second training seed) on E1's 200k corpus. |
| `plain.py` | Plain Deep control: 400k games, w4, two training seeds on one fixed corpus; separate collection, training and verdict resumption. |
| `ppo.py` | Bounded E5 r4 PPO pilot: 20 × 100 games, CUDA, seed 31, fixed imitation KL anchor; resumes training and final comparisons. |
| `ppo_compare.py` | Two sequential fresh r4 PPO runs, seeds 31/47, 5M recorded decisions each; compare the final four snapshots. |
| `ppo_arms.py` | E7: matched r4 PPO arms at seeds 31/47 (control, reference refresh every 25 updates, refresh plus KL to uniform, opponent aux heads), SWA of each run's last four snapshots, then a detached, resumable 4-block evaluation queue. |
| `ppo_refresh.py` | E8: reference-refresh interval sweep (every 5, 10, 50, 100 updates) at seeds 31/47, reusing E7's frozen code, binary and `control`/`refresh25` nets; each new final against Deep v18, quick v10 and both E7 references. |
| `trophy_pools.py`, `e9_mine.ps1` | E9 decks: mine every seatable FRA trophy deck against E7's frozen pack, then select `pool-1000`, `pool-all` and the held-out `heldout-64` pod while keeping BOT-94's reserved half clean. |
| `ppo_decks.py` | E9: E7's refresh25 configuration on the wider trophy pools, against E7 refresh25 (pod-96 only), Deep v18 and quick v10 on heldout-64 plus E7's blocks. |
| `ppo_followup.py` | E10: after E8/E9, picks the winning interval and pool by a preregistered rule, then a seed soup, a 15M pilot, three faster-update variants and a 0.5 Deep gauntlet share. |
| `ppo_long.py` | E11: a Deep v20 clone with DAgger on the encoder-v2 engine, then PPO read through rolling seed soups until the soup's score against Deep plateaus (the remix arm is off). |
| `magiclp_checks.py` | E12: MagicLP (E11's best soup) against opponents it never trained with, an exploiter trained only against a frozen MagicLP, then PPO with MagicLP as the frozen KL teacher until a preregistered plateau. |
| `attention.py` | E6: six-epoch attention, same-width MLP and wide MLP controls on the frozen r4 corpus, seeds 24/41. |
| `attention_eval.py` | E6: detached, resumable gameplay queue; waits for Stage A, then compares every arm. |
| `attention_results.py` / `attention_status.py` | Paired reports/error differences and a read-only training/evaluation health snapshot. |
| `upload.sh` | Copies a local file into the box over a tmux-driven ssh session in small chunks (see below). |
| `engine_cycle.py` | Engine cycle, run locally: bump DeckLogic and port the actor, write a plan, ship it to the Linux box, launch, stop, status, fetch, promote (see below). |
| `retrain.py` | Engine cycle, on the box: from `plans/eNN.json`, baseline the incumbent on the new engine, fine-tune it mark by mark against the seated Deep, then a verdict on fresh seeds. |
| `train_arms.py` | On the box: from a `"driver": "train_arms"` plan, several training arms from the incumbent, each with its own sizes and fixed opponents (Deep, the frozen incumbent, other frozen nets); compares and descriptions mark by mark, a verdict on fresh seeds at the last mark. Exploiters, size tests, and later an opponent league. |
| `confirm.py` | On the box: from a `"driver": "confirm"` plan, replays a verdict on fresh seeds with no training: the candidate against the incumbent under the fixed rule, plus describe pairs. E28 confirmed E27's control arm this way. |
| `seeds.py` | The seed ledger: every evaluation seed used so far, and the next unused verdict seeds. |
| `mss_proxy.py` | ssh `ProxyCommand` that clamps the TCP segment size; without it, uploads to the Linux box stall. |

## Setup (no admin, no WSL)

- **Rust:** `rustup-init -y --no-modify-path --profile minimal`. **uv:** the official installer. Prepend
  `%USERPROFILE%\.cargo\bin` and `%USERPROFILE%\.local\bin` to `Path` in each session.
- **Python:** `uv venv` fails with os error 448 ("untrusted mount point", from the junction uv makes
  for the minor version), so build the venv with stdlib `python -m venv` from uv's real interpreter
  directory (`%APPDATA%\uv\python\cpython-3.12.*\python.exe`). Install with
  `uv pip install --python venv\Scripts\python.exe numpy` and
  `torch --index-url https://download.pytorch.org/whl/cu130`.
- **Repo:** a blobless clone (`git clone --filter=blob:none --branch research/mlp-selfplay`). Over
  ssh, `gh auth login` needs `GH_BROWSER="cmd /c rem"`, and Windows credential storage fails, so the
  token is stored in plaintext. Set `core.pager cat`.
- **Actor:** with `RUSTFLAGS=-C target-cpu=native`, run
  `cargo build --release -p decklogic-sim --example mlp_actor`. Its imitate shards matched the Linux
  build byte for byte. Build the card-feature table on the box with
  `card_features.py --pack etl/sim/sim_FRA.json.gz --out ...\cardfeat\fra.npz` and compare its
  arrays' hashes with the local table.

## Running

The E6 attention comparison is the current authorized experiment (2026-11-05).
Its execution contract is
[ATTENTION-REVIEW.md](../../../docs/research/mlp-selfplay-2026-11-02/ATTENTION-REVIEW.md).
Deploy `attention.py` beside frozen `source/{bc,net,learn,shard,diagnose}.py`
in a new work directory, then run it with the existing venv. The active study
is `C:\Users\simwork\work\attention-e6-v2`; the initial `attention-e6` attempt
was stopped to correct CPU monitoring of Windows venv redirector children.
Windows denied `taskkill /T`; targeted `Stop-Process` calls stopped the old
driver and learner after verifying their process tree. Its artifacts remain
preserved. The actor build remains
under `attention-e6/actor-repo` with a separate target directory.
`experiment.log` contains corpus-hash progress and 15-second training resource
heartbeats; `a1-seed-24/attempt-001/train.log` is the first learner log.
Restart with the same inputs to reuse verified completed arms. An interrupted
arm starts a new attempt from initialization; it does not resume its optimizer.
The original SSH-owned process stopped on 2026-11-05 with only three epochs
completed. On 2026-11-06 a detached driver restarted a1/24 in
attempt 002. Windows `IsProcessInJob` reported false for launcher PID 44440;
`restart-detached.json` records the launch under the study root. This launch
escapes SSH's job, so an SSH disconnect should no longer terminate it.
It does not survive a reboot or restart itself after a failure.

### Attention gameplay handoff

Deploy `attention_eval.py`, `attention_results.py`, `attention_status.py`,
`ppo_stats.py` and an unchanged copy of `attention.py` into a **separate**
directory, `C:\Users\simwork\work\attention-e6-evaluation`. Leave the study's
frozen sources alone. Run with the existing venv:

```powershell
& C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/attention-e6-evaluation/attention_eval.py --wait --detach
```

The Windows launcher requests `BREAKAWAY_FROM_JOB | DETACHED_PROCESS |
CREATE_NEW_PROCESS_GROUP`, verifies `IsProcessInJob == false`, appends logs,
and writes `launch.json`. An OS lock allows one evaluator. The evaluator
pins the actor, pack, pods, study manifest, frozen Python sources and its own
code before waiting. It starts games only after all five training receipts,
all five diagnoses, and `ATTENTION STAGE A DONE` exist. It then rechecks
inputs, verifies completed checkpoint/weight/metric hashes, and copies the
six final policies into its own directory. It does not select by CE.

The bounded queue has **88 reports / 176,000 games**, sequential at eight
actor workers and BelowNormal priority. Each report uses `--pairs 1000
--limit 1000`: 1,000 mirrored deals strided over the pod, not 1,000 deals for
every deck pair. Both training seeds get direct a1-versus-n64 and
a1-versus-w4 comparisons, plus Deep18, quick10 and historical r4 anchors
for every arm. The same r4 self-control brackets each pod/evaluation block
for timing; those repeats are not independent strength evidence. Existing
730/740M curated10 and 750/760M training32 panels are exploratory; reserved
810–840M confirmation seeds remain unused. The engine stays frozen at
`b5439949784d6ed3230b08dfe498a5ade3aa1f74`, with the verified attention actor
at `attention-e6/target/sim-dev/examples/mlp_actor.exe`. Latest Deep19 is a
separate engine comparison.

Successful reports require exactly 2,000 games, valid pair scores, matching
policy identities/encoding/pack, zero correctness counters, and recomputed
means/paired standard errors. Hash receipts allow resume. Interrupted report
attempts are preserved and rerun; changed completed reports fail closed.
`summary.json` and `RESULT.md` update after every report, keeping training
seeds separate, paired intervals/sign tests, caps and games/s. Matched-deal
anchor gains compare attention-minus-control scores against the same anchor.
`diagnoses.json` preserves the six diagnoses; the report compares CE and
accuracy by exact chosen-action kind and number of legal actions. Cast can
include targeting, so the kinds do not establish a distinct targeting effect.

Inspect health without loading Torch or starting work:

```powershell
& C:/Users/simwork/work/venv/Scripts/python.exe C:/Users/simwork/work/attention-e6-evaluation/attention_status.py --study C:/Users/simwork/work/attention-e6-v2 --evaluation C:/Users/simwork/work/attention-e6-evaluation
```

`status.json` updates every minute while waiting and every 15 seconds during
work. The status command reports failed work, stale heartbeats (over three
minutes), latest completed epochs and error tails; freshness alone is not a
process-liveness guarantee. A failure stops the queue and records its traceback.
Rerun the same command after inspection to resume verified reports. There is
no automatic failure restart, external notification, PPO launch or promotion.

The earlier PPO pilot and longer comparison are documented below.
The pilot lives at `C:\Users\simwork\work\ppo-e5r4-pilot`, with `ppo.py`
beside frozen `source/{train,net,learn,shard,health}.py`. The run copies E5 r4 into
`control/`, checks its hashes on resume, and records source hashes and arguments
in `manifest.json`. Start/resume with the worker venv's Python and this script;
do not update the frozen sources in place. Only one instance can hold its lock.
`pilot.log` captures stdout/stderr; `train/metrics.jsonl` and `train/state.json`
carry training progress. Actor phases emit CPU utilization every 15 seconds to
`progress.jsonl`; in-flight game counts/rates are unavailable and marked as such.

This is a health pilot, using 8 actor workers and 3 Torch threads at below-normal
priority, eta 0.1, KL target 0.01, and a 30% initial Deep partner mixture.
Games are the pilot limit; actual decision counts must be reported separately.
After training, 500-pair reports on each of two evaluation seeds compare the
final snapshot and unchanged control against Deep/quick, plus PPO against the
control. One training seed and one FRA pod cannot establish the stage-3 gate.
Resume is from the last completed learner checkpoint; interruption during a
checkpoint write requires inspecting `ckpt.pt`/`state.json` before restarting.

### Longer PPO comparison (2026-11-05)

Deploy `ppo_compare.py`, the current `ppo.py`, `test_ppo.py`, and frozen
`source/{train,net,learn,shard,health}.py` to
`C:\Users\simwork\work\ppo-e5r4-5m`. The earlier pilot directory remains intact.
Run/resume from this new directory using the existing venv:

```powershell
& C:\Users\simwork\work\venv\Scripts\python.exe -u C:\Users\simwork\work\ppo-e5r4-5m\ppo_compare.py
```

The launch uses separate `comparison.log` / `comparison.err` redirects and
records its PID in `comparison.pid`. `seed-31` runs first, then `seed-47`, each
starting afresh from unchanged E5 r4, with the pilot's PPO settings and resource
limits. Target **5,000,000 recorded decisions per seed**, stopping after the first
fully saved 100-game update crossing the target. Report actual decisions and
overshoot; this is matched to batch granularity, not exactly equal counts. A
2,000-update safety limit fails rather than evaluating an under-budget model.

Snapshots/tracking evaluations occur every 25 updates. The comparison uses the
last three earlier snapshots plus final checkpoint weights, without selecting
by score; `final.bin` is exported from `ckpt.pt`, never the lagging `latest.bin`.
Each snapshot plays r4, Deep, and quick on 1,000 paired deals on each of seeds
730000000/740000000. The unchanged control is also evaluated against Deep/quick
on those deals. Evaluation is FRA curated10 only; a promotion claim still needs
the second pod. Four snapshots reuse deals and **are not four independent
evaluation repeats**. `comparison.json` reports per-training-seed snapshot-block
means, while the per-run `summary.json` retains every snapshot's score/paired SE.

Source and input hashes are pinned. An inconsistent metrics/state save stops
resumption for inspection. A health stop also leaves its evidence in place;
rerunning does not clear it. `seed-*/train/metrics.jsonl` carries per-update
health and actual decision counts; `seed-*/progress.jsonl` carries heartbeats
for actor phases lasting over 15 seconds. Keep the originating SSH session open.

Targeted resumption/selection checks:

```bash
python -m unittest discover -s ml/mlp_selfplay/remote -p 'test_ppo.py' -v
```

### E7: PPO arms

`ppo_arms.py` runs in `C:\Users\simwork\work\ppo-arms` beside `ppo.py` and
frozen `source/{train,net,learn,shard,health,aux_heads,average}.py`. Each of
eight runs (four arms × seeds 31/47) is `ppo.py`'s validated configuration to
5M recorded decisions, in its own child process, with only the arm's flags
added. After each run, `swa.bin` averages its last four snapshots. The queue
then plays 120 reports of 1,000 mirrored deals on the pinned E6 pods and the
four E6 evaluation seed bases (curated10 at 730M/740M, training32 at 750M/760M):
each final against Deep v18 and quick v10, each SWA against its final, and each
treatment against the same-seed control final. That direct comparison is the
primary result. `status.json`, `summary.json` and `arms.log` report progress.
A self-play shard in which the engine rejected a game is kept as
`shard-N-rejected-K.*`, logged in the run's `rejected.jsonl`, and the update is
replayed at game ids offset by 10^9 (at most three attempts). This was added on
2026-11-06 after `aux` seed 31 hit one rejected learner-vs-learner game
(game 30331) at update 303; the three seed-31 runs finished before then had
no rejected games. The cause was a sim bug: damage drove a planeswalker that
Sanctum Lurker kept alive below zero loyalty, and the engine offered a `[-X]`
at X = 0 that the cost payment refused (fixed in PR #382).
`manifest.json` freezes the configuration and source hashes. Rerun the same
command to resume; `--detach` escapes the SSH job.

Result (2026-11-06, 120 reports): the reference refresh wins. Across both seeds
and all four blocks, each arm's final net against the same-seed control final
scored refresh25 0.585, refresh25-uniform 0.563 and aux 0.496. Against Deep v18
the scores were control .522, refresh25 .598, refresh25-uniform .573 and aux .514.
SWA scored .505-.511 against its own final net in every arm. The gain on the
held-out curated10 pod is smaller than on training32 (about .57 vs .60 against
the control).

### E8: reference-refresh interval

`ppo_refresh.py` runs alone in `C:\Users\simwork\work\ppo-refresh`. It imports
`ppo.py` and `source/` from `../ppo-arms`, and refuses to start unless that code,
the actor binary, the pack and both pods hash as E7's manifest records them.
It trains refresh every 5, 10, 50 and 100 updates at seeds 31/47 (5M decisions
each). E7's `control` (no refresh) and `refresh25` are reused read-only, and
their hashes are frozen in E8's manifest, so the six intervals read as one
curve. It runs 128 reports of 1,000 mirrored deals on E7's pods and seed
blocks: each new final against Deep v18, quick v10, the same-seed E7 control
and the same-seed E7 refresh25. The comparison with refresh25 is the primary
one. SWA is skipped. Progress is in `status.json`, `summary.json` and
`refresh.log`. Rerun the same `--detach` command to resume.

On 2026-11-07, refresh100 seed 31 stopped at update 363 (about 2.9M
decisions). Two minibatch steps were non-finite. learn.py skipped them, so
they were never applied, but ppo.py's health rule halts on any skipped step.
The likely cause is the KL-to-reference term. With a reference 100 updates
old, an action probability can underflow to zero, and `exp(logp)·(logp −
ref_logp)` then turns into 0·∞. E8, E9 and E10 now record a run stopped by a
health rule in its `failed.json` and skip the reports that need its net.
`status.json` lists those runs when the queue completes. A crash with any
other cause still stops the queue. E8 resumed the saved manifest because the
earlier driver hash is listed in `PRIOR_DRIVERS`; that driver change touched
failure handling only.

### E9: wider trophy deck pool

Every MLP run before E9 (E5's imitation data, E7, E8) trained on the 96 decks
in `fra-pod-96.json`. `e9_mine.ps1` mines every FRA PremierDraft trophy deck
whose cards E7's frozen pack models (`decklogic-etl sim-trophy`). It builds
the tool in a separate worktree, so E7's actor binary is never rebuilt. Then
`trophy_pools.py` writes the pools into `ppo-decks/decks/`. BOT-94 reserves
decks whose `sha256(draft_id)` starts below 128 for benchmark pods, and pod-96
is the first 96 of those in row order. `heldout-64` is the next 64 reserved
decks. The training pools are pod-96 plus unreserved decks only (`pool-1000`:
904 more, by hash; `pool-all`: every one). Later BOT-94 pods therefore stay
clean. `selection.json` records counts, hashes, and how many held-out cards
pod-96 never contains.

`ppo_decks.py` trains E7's refresh25 configuration with only `--decks`
changed, at seeds 31/47 and 5M decisions, under the same E7 hash guard as E8.
It reuses E7 refresh25 as the pod-96 baseline. It runs 80 reports of 1,000
mirrored deals. On each of six blocks (heldout-64 at evaluation seeds
770M/780M, plus E7's curated10 and training32 blocks), each new final plays
Deep v18, quick v10 and the same-seed E7 refresh25. On the two heldout-64
blocks, E7 refresh25 also plays Deep v18 and quick v10. heldout-64 is the
comparison that matters, since training32 is a subset of pod-96. `--wait-for`
holds the queue until E8's `status.json` reads complete. Note that Deep's
`format-pool-v1` knowledge is built from the decks being played, so the
gauntlet opponent also sees the wider pool during training.

On 2026-11-07, pool1000 seed 31 stopped at update 619. One self-play game in
that shard ended on an engine internal error (`internal` 1, `invalid` 0).
The replay covered only rejected games, and no health rule matched, so the
queue stopped. `ppo.py` now replays an update whose shard has either fault
and keeps the faulted shard as `shard-N-rejected-K`. The three hash guards
accept the new file explicitly. `ppo.py` resumes a run frozen under a revision
in `PRIOR_REVISIONS`. `ppo_decks.py` maps it to E7's hash through
`PPO_REVISIONS` and resumes its manifest through `PRIOR_DRIVERS`. Each guard
appends the hashes it replaced to the manifest's `revision_history`.
`ppo_refresh.py` (E8, complete) has no such mapping and would refuse to
resume.

### E10: cheap checks before a long run

`ppo_followup.py` waits for E9's `status.json`. It then chooses the
combination by a rule fixed before E8 or E9 reported. For each E8 interval
(all eight blocks) and each E9 pool (the four heldout-64 blocks only), it
pools the reports against the same-seed E7 refresh25. The best candidate wins
only if its pooled score minus 2 SE is above 0.5 and both training seeds'
means are above 0.5. Otherwise E7's choice stays: refresh every 25 updates,
pod-96. If the combination is an arm that already exists, those runs are the
5M control. Otherwise a `combo` control is trained at seeds 31/47.

On that combination it runs, in order:

1. A seed soup: the mean of the two control finals.
2. A 15M-decision pilot at seed 31. Its snapshots nearest 5M and 10M play
   Deep v18, and the final plays the 5M snapshot and the seed-31 control.
3. Faster updates at seeds 31/47 and 5M decisions: `--lr-max 6e-4`;
   `--lr-max 1e-3 --kl-target 0.02`; `--games 200`. The adaptive learning rate
   sat at its 3e-4 cap throughout E7, with KL ~0.004 against a 0.01 target.
4. `--gauntlet-frac 0.5` (0.3 before), seeds 31/47.

That is 104 reports of 1,000 mirrored deals on heldout-64 (770M/780M) and
curated10 (730M/740M). Each variant plays its same-seed control and Deep v18.
The selection, with every pooled number, is frozen in `manifest.json`.

Three of E10's runs and its 15M pilot, plus E8 refresh100 at seed 31, stopped
on `skipped` updates that were not unhealthy: `learn.update` split a batch of
one more than a multiple of 2048 decisions into a one-decision tail minibatch,
whose advantage standard deviation is NaN. The tail is now dropped.

### E11: Deep v20 clone, long PPO, rolling soup vs remix (2026-11-08)

Deep v20 runs only on main's engine (sim-engine-v211) and `mlp-enc-v2`
actor, which refuse every earlier PPO net, so `ppo_long.py` starts again from
imitation in its own root, `C:\Users\simwork\work\e11`. The actor is built
from a detached main worktree at `e11\repo` (b3f5f72b2, its own `target/`),
with the card table regenerated from that pack. FRA's card set is unchanged
there, so E9's `pool-all` and `heldout-64` decks are copied in as they were.

1. A 100k-game Deep v20 clone at w4 on `pool-all`, then DAgger rounds of 100k
   games while each round beats the best by 0.01 vs Deep (heldout-64, seeds
   9001/9002). At most two rounds (the clone and one DAgger round), and only
   while C: keeps 30 GB free (about 27 GB of shards per round). Deep v20
   imitates at about 12 games/s, about 4.7x slower per game than v18, so a
   round takes about 3 h. On 2026-11-08 the cap was cut from three, during
   round 0, because E4's DAgger rounds gained only about 0.01 each.
2. `long`: the refresh25 recipe on `pool-all` against a deep-format-v20
   gauntlet, seeds 31/47, one run per seed grown by 2.5M decisions per mark
   (`ppo.main(budget_may_grow=True)`). Each mark's soup L_k is the mean of the
   two seeds' SWAs, each SWA being the last four snapshots at or before the
   mark. Training stops at a plateau rather than a fixed mark (changed
   2026-11-08, before PPO began). From mark 6 on, it stops once four marks in
   a row (10M decisions per seed) fail to beat the best earlier L_k by 0.01
   against Deep. The score is pooled over both heldout seeds, the clone counts
   as mark 0, and 0.01 is about 1.4 pooled standard errors. Mark 40 (100M per
   seed) is the ceiling. The best mark's soup is copied to `nets/best.bin` and
   also played against Deep on curated10 and against quick-blind-v10.
3. `remix` (off since 2026-11-08, `REMIX = False`; it doubled the PPO time
   and DeepStruggle gave no reason to expect a gain): R_1 = L_1. For each later mark, both seeds train 2.5M decisions
   from R_{k-1} with a fresh optimizer, and R_k is the soup of those
   segments' SWAs. DeepStruggle never trained from a soup's weights; its R44
   tried continuing RL from one and gained nothing.

Each mark plays L_k (and R_k while remix is on) against Deep v20 on heldout-64 (770M/780M). It
also plays each seed's SWA alone, the clone, R_k against L_k, curated10
every fourth mark. `RESULT.md` and
`summary.json` update after every mark, and `status.json` after every step.

**Result (complete 2026-11-08 21:11 remote time, plateau stop after mark 9).**
The clone scored 0.467 vs Deep v20 and the one DAgger round 0.483 (picked).
L_k vs Deep v20, heldout-64, 1,000 mirrored deals per seed pooled over
770M/780M (± is about 0.006 throughout):

| mark | decisions/seed | L_k vs Deep | L_k vs clone | seed 31 / 47 SWA vs Deep |
|---|---|---|---|---|
| 0 | 0 | 0.474 | | |
| 1 | 2.5M | 0.639 | 0.662 | 0.628 / 0.622 |
| 2 | 5M | 0.659 | 0.678 | 0.654 / 0.641 |
| 3 | 7.5M | 0.679 | 0.709 | 0.653 / 0.654 |
| 4 | 10M | 0.686 | 0.707 | 0.659 / 0.663 |
| 5 | 12.5M | 0.691 | 0.708 | 0.664 / 0.679 |
| 6 | 15M | **0.701** | 0.732 | 0.644 / 0.671 |
| 7 | 17.5M | 0.696 | 0.717 | 0.671 / 0.666 |
| 8 | 20M | 0.689 | 0.721 | 0.668 / 0.652 |
| 9 | 22.5M | 0.689 | 0.726 | 0.667 / 0.663 |

Mark 6's soup is `e11\nets\best.bin`: 0.701 vs Deep v20 on heldout-64,
0.665 on curated10, 0.827 vs quick-blind-v10. No mark from 6 to 9 beat the
best earlier soup by 0.01 (mark 6 cleared mark 5 by 0.0095), so the rule
stopped after mark 9. The soup of the two seeds sits 0.02-0.05 above either
seed alone at every mark, and the single seeds level off near 0.66-0.68 from
mark 5. Long training plus a soup therefore gains about 0.06 over 5M
decisions (mark 2), then flattens by 15M per seed.

### E12: MagicLP robustness, exploiter and frozen teacher (2026-11-09)

`magiclp_checks.py` reuses E11's engine worktree, decks and card table and
runs three resumable phases in a new root (`C:\Users\simwork\work\e12`):

1. **Robustness.** MagicLP against Deep v18, Deep v10, `deep-blind-v2`,
   `racing-exploiter-v1` and `beginner-blind-v3`, none of which it trained
   with; against Deep v20 on fresh seeds 790M/800M (the 0.701 was picked as a
   maximum over marks, so it is biased upward); and against its own past
   (the clone, the mark 1 and 3 soups, each seed's mark 9 SWA).
2. **Exploiter.** Seeds 31/47 start from MagicLP and play only a frozen
   MagicLP (`train.py --opponents best.bin --pool-frac 1`, refresh25, no
   gauntlet) for four marks of 2.5M decisions. Read fixed before launch:
   the exploiter soup at or below 0.55 against MagicLP at every mark means no
   cheap exploit, 0.60 or more at any mark means exploitable. Its score
   against Deep tells a targeted exploit from a generally stronger policy.
   The frozen seat plays sampled (the actor's pool seat); reports play greedy.
3. **Frozen teacher.** Seeds 31/47 start from MagicLP with eta 0.1 toward a
   frozen MagicLP (no reference refresh) and Deep v20 as gauntlet, marks of
   2.5M. From mark 4, stop once four marks fail to beat the best earlier soup
   (MagicLP's 0.701 included) by 0.01; ceiling mark 16. The best soup then
   plays Deep v20 on the fresh seeds and beats MagicLP only if it clears
   MagicLP's fresh-seed score by two combined standard errors.

Deploy `magiclp_checks.py`, `ppo_long.py` and `ppo.py` to `e12\`, and the
source modules (this branch's `train.py` adds `--opponents`) to
`e12\source\`.

Interim read at 2026-11-09 20:54 remote, with the run still going (phase 2
at mark 4 of 4, phase 3 not started):

- Fresh seeds against Deep v20: 0.685 and 0.684, pooled 0.685 ± 0.006. The
  picked 0.701 overstated MagicLP by about 0.016.
- Unseen opponents: 0.698 vs Deep v18, 0.720 vs Deep v10, 0.810 vs
  `racing-exploiter-v1`. `deep-blind-v2` and `beginner-blind-v3` were not
  run: they need `blind-public-v1` knowledge, the eval passes one
  `--knowledge format-pool-v1` for both seats, and the actor returns a
  zero-game report. The driver now records that as the label's failure
  instead of stopping (the first launch died on it two minutes in).
- Its own past: 0.732 vs the clone, 0.566 vs the mark 1 soup, 0.515 vs the
  mark 3 soup, 0.519 and 0.538 vs the seed 31 and 47 mark 9 SWAs.
- Exploiter soup against MagicLP at marks 1-3: 0.505, 0.500, 0.503 (single
  seeds 0.46-0.49). No exploit so far; mark 4 decides the preregistered read.

### Validation of saved policies

`ppo_validate.py` runs in `C:\Users\simwork\work\ppo-e5r4-validation` and
reads the completed `ppo-e5r4-5m` comparison. It never retrains or modifies
the saved policies. It evaluates all four late snapshots and the r4 control
on 1,000 paired deals at seeds 750000000/760000000, against frozen Deep v18,
quick v10 and (for PPO) r4. The second FRA pod selects 32 training96 decks by
a deterministic deck-content hash, excluding curated10 deck identities.
It is a separate evaluation pod, **not held-out training data**. `validation.log`
reports progress and interval CPU utilization; `evidence.json.gz` contains the
original curated10 reports, new reports, manifests and policy hashes.

Analyze the archived evidence locally, without Torch:

```bash
python ml/mlp_selfplay/remote/ppo_stats.py evidence.json.gz --out statistics.json
```

This checks per-deal means, counts, correctness counters, actor hashes, complete
snapshot blocks and non-overlapping evaluation schedules. Snapshot blocks are
averaged within each deal before calculating paired SE/95% intervals, z-scores
and one-sided exact sign tests. Panel gain versus r4 also uses matched-deal
differences. Scores count draws as half, as `mlp_actor` does; these reports are
**not** the decided-share `bot22-h2h` promotion gate. Read both training seeds,
both evaluation seeds, individual snapshots and caps, not only pooled means.

The saved FRA models cannot run unchanged on HOB: the actor indexes card
identities by sorted pack IDs, and the HOB load rejects their 307-row embedding
table where it expects 253 rows. Equal-size packs with different identity maps
would also require an explicit vocabulary check. Cross-set work should first
use a versioned shared vocabulary of canonical card identities (Oracle IDs
where available), persist its hash in the policy, and define unseen-card
handling through static features. HOB is a useful second format; no result
here establishes a best training set. Leave these saved FRA checkpoints intact
and treat multi-set training as a separate experiment. The worker's frozen
Deep v18 comparisons do not measure main's newer Deep v19.

- Start each driver detached at below-normal priority. The scripts set it themselves, and child
  processes inherit it:

  ```powershell
  Start-Process cmd -WindowStyle Hidden -ArgumentList '/c', `
    'powershell -NoProfile -ExecutionPolicy Bypass -File C:\...\runs\e5.ps1 >> C:\...\runs\e5\e5.log 2>&1'
  ```

- **The jobs die with the ssh session that started them.** E4 and the sweep stopped together
  without an error on 2026-11-03, with no reboot. Keep that session open. Every driver resumes: rerun
  the same command. `bc.py` keeps shards whose `.json` exists, and the drivers skip finished nets and
  verdicts. A scheduled task would outlive the session, but it needs the machine owner's approval.
- Budget: 12 threads, agreed with the owner. E4/E5 use 8 actor workers and 3 learner threads, and
  the sweep uses 3 and 2.
- PowerShell 5.1 gotchas:
  - Variable names ignore case, so `$r` overwrote `$R` and killed E1. Give every variable a
    distinct name regardless of case.
  - `[Environment]::TickCount64` does not exist; use `[uint32][Environment]::TickCount` for uptime.
  - `Get-PSDrive` reports 0 free to a non-admin, so use `[IO.DriveInfo]`.
  - The System event log and `Get-Process -IncludeUserName` are denied.

## Engine cycle (Linux box, 2026-11-24)

When DeckLogic moves, MagicLP follows in three steps: pin the new engine, measure the incumbent on it
against the newly seated Deep, then retrain it there. `engine_cycle.py` does each step and is run
locally with the project venv. Its commits get the `--trailer` lines you pass.

```
python engine_cycle.py bump --build box     # pin DeckLogic main (or --rev X), port the actor, commit, kit, parity
python engine_cycle.py plan --kit kits/<kit> # writes and commits plans/eNN.json (--dry-run to preview)
python engine_cycle.py ship plans/eNN.json   # kit and committed ml/ to the box, tests there, run script
python engine_cycle.py launch plans/eNN.json # starts once no other driver or game batch is running
python engine_cycle.py status plans/eNN.json # also: stop (launch resumes), fetch, promote
python engine_cycle.py cycle --build box [--launch]   # bump, plan, ship (and launch)
python engine_cycle.py kit --build box      # HEAD's kit on the current pin, after an actor change
python engine_cycle.py plan --kit kits/<kit> --kind exploit   # or grow, league: a train_arms.py plan
```

- **bump.** DeckLogic keeps its own copy of the actor and updates it when the engine's questions and
  actions change. bump merges each file three ways: DeckLogic's copy at the old pin is the base,
  DeckLogic's at the new pin is theirs, and MagicLP's is ours. New DeckLogic files are added. Files
  MagicLP dropped (`encode_json.rs`) or added (`noise.rs`) are left alone. bump stops before
  committing on any of:
  - a merge conflict;
  - a changed card list;
  - with `--build local`, a failed build or a changed encoding.

  With `--build box`, the box builds the kit: DeckLogic's lib needs over 3 GB to compile. bump pushes
  the pinned DeckLogic commit and MagicLP's HEAD to the box's bare repos in `/home/james/git`, which
  the box's git and cargo fetch from. There it compares the encoding and runs `check_actor.py`, then
  copies the kit to `kits/`. A changed encoding at that point means `git reset --hard HEAD~1`, because
  old nets would need `widen.py` or retraining.
- **plan.** Reads from the kit's actor (`mlp_actor encoder` now reports both):
  - `engine`: the engine stamp;
  - `deep`: the player DeckLogic seats as Deep.

  It also takes:
  - the incumbent: the highest `magiclp/magiclp-N.bin` on the box, with its sha256;
  - `old_deep`: the previous plan's Deep, else deep-format-v21;
  - the next E number;
  - two verdict seeds from `seeds.py`, above every seed used before.

  The defaults are E21's budget: marks of 250 updates, soups of the last four 25-update snapshots,
  4,000 deals per seed against the incumbent, and 16 marks.
- **retrain.py.** Builds the card-feature table from the new pack and the init checkpoint from the
  incumbent. It then:
  1. Baseline: the incumbent against the new and the old Deep, and the new Deep against the old.
  2. Training: each mark trains seeds 31 and 47 on E21's recipe, from the incumbent with a fresh
     optimizer, with the new Deep in the gauntlet. L_k is tracked against the incumbent on both
     tracking seeds.
  3. Verdict: the best mark against the incumbent, by E13's rule.

  It freezes the plan, the kit, its inputs and its source in `manifest.json`, so rerunning resumes and
  a changed input refuses. It writes `RESULT.md` and `summary.json` (`best_net` among them).
- **promote** copies the best soup to the next `magiclp-N.bin`, with a receipt, and only after a
  verdict win. Updating the README's Results table and writing the research note stay manual.
- **kit** rebuilds HEAD's kit on the current pin, for an actor change between bumps. It compares the
  encoding with the newest kit already built for that pin and runs `check_actor.py`.
- **Arms plans** (`plan --kind exploit|grow|league`) run `train_arms.py` on the same kit and incumbent; ship,
  launch, status, stop and fetch follow the plan's `driver`, and promote refuses them. Each arm trains
  seeds 31 and 47 on E21's recipe, its gauntlet built from `partners`: `deep`, `incumbent`, or a frozen
  net `{name, path, sha256}` under the runs folder, seated through `mlp:` and playing its top move.
  `sizes` grows the incumbent first (`grow.py`), and that start is checked against the incumbent (it
  should score 0.500).
  - **exploit**: one arm whose every training game is against the frozen incumbent. Read by E12's bars:
    above 0.55 is a large hole, above 0.60 an exploitable one.
  - **grow**: `control` (the incumbent's sizes), `depth3` and `wide` (obj 256, trunk 1024, head 512),
    all against Deep; depth3 and wide are each compared with control.
  - **league**: a `league` arm whose partners are Deep, the frozen incumbent, every other
    `magiclp-N.bin` on the box and the nets of every finished exploit plan (half the games while all
    are hard, PFSP-weighted, beaten ones at the floor 0.2), beside a `control` arm on the plain recipe.
    It is compared with the incumbent and with control, and described against each exploiter.

A verdict won by a narrow margin can be replayed with `confirm.py` before any promotion. It
checks the nets' sha256s, plays the plan's `verdict` pairs and `describe` pairs on its `fresh` seeds
(`pairs` deals each), and writes `summary.json` and `RESULT.md` under `runs/eNN`. E28 replayed E27's
control arm against magiclp5 at 4,000 deals per seed, which made it MagicLP-6 (promoted by hand).

Every ssh and scp goes through `mss_proxy.py`. Plain uploads to the box stall after the first window,
but with the segment size clamped to 1,000 bytes a 13 MB copy takes about 5 s.

## Driving it from tmux

The session was driven with `tmux send-keys` / `capture-pane -S -80 -J`. The tailnet path once
dropped every packet over about 1,208 bytes, while the interface MTU was 1,280. Small commands
went through, but a 5 KB paste stalled the connection for good (`ss -tni` showed retransmit backoff
and unacked bytes). `upload.sh` avoids this by sending gzip+base64 in 400-character `Add-Content`
chunks, decoding on the box and printing both MD5s. Setting `net.ipv4.tcp_mtu_probing=1` on the
local side should also stop it.

## Plain Deep control (prepared 2026-11-05)

From the repository on the Windows worker, run with the existing training venv:

```powershell
& C:\Users\simwork\work\venv\Scripts\python.exe -u ml\mlp_selfplay\remote\plain.py
```

The driver prints its commands and stage changes. Detailed output is under
`C:\Users\simwork\work\runs\plain-w4-400k`: `collect.log`, then
`seed-1\attempt-001\train.log` / `eval.log`, followed by seed 2, and
`summary.json`. Keep the SSH session open as described above. This command
starts a substantial GPU/CPU run; creating the driver does not start it.

- One fixed corpus: 800 shards of 500 teacher games with collection seed 1;
  shard 799 is held out, so **399,500 games train the net**. Two nets use
  training seeds 1 and 2, six epochs, w4, the existing card features and
  delta decay 1.0. Both are scored against Deep and quick, 1,000 pairs on
  each of seeds 9001/9002. This remains FRA-only research.
- The new corpus is separate from E1, leaving old holdouts and artifacts
  intact. It regenerates E1's seed-1 prefix rather than modifying or assuming
  provenance for its old shards. This costs extra collection time and disk.
- Rerun exactly the same command to resume. Completed collection shards,
  successful training and completed verdicts are skipped. A failed training
  attempt is preserved and that seed starts its six epochs afresh in
  `attempt-002`, etc.; **there is no mid-epoch/optimizer resume in bc.py**.
  A training success receipt requires exit code zero, six epoch records and
  both final weights/checkpoint. Their hashes are verified on resume.
- `manifest.json` pins parameters, Python, the actor, learner sources and
  input files. Changed inputs require a new `--work` directory. An OS file
  lock prevents two copies of this driver using the same run directory;
  it does not detect unrelated training jobs. Run one learner at a time.
- Below-normal priority on Windows, 8 actor workers and 3 learner threads;
  stops collection below 80 GiB free. These do not fix E5's earlier NumPy
  allocation failure: host memory/commit availability still needs checking.
- `--repo` and `--runs` allow other installations; `--games 600000 --work
  C:\...\plain-w4-600k` prepares a distinct larger control. Do not silently
  change the game count inside an existing run.

Standard-library resumption checks (no torch or GPU needed):

```bash
python -m unittest discover -s ml/mlp_selfplay/remote -p 'test_plain.py' -v
```
