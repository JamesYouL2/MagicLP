# RSCH-50: MagicLP on TRK, first trials (2026-11-09)

Question (owner, 2026-11-09): after PR 384 (MagicLP beats Deep v20 at 0.701 on
FRA), how good is it on TRK, and is it the direction for card grades?

Everything ran on this machine (RTX 5090 for learning, 28 CPU workers for
games). Engine `sim-engine-v213` / ABI 212, pack `trk-v50`. Scripts beside this
file. Raw runs are in gitignored `.scratch/mlp-trk/`.

## What had to happen first

- **An FRA net cannot play TRK.** The network has one embedding row per card of
  its pack (`Vocab::of`). E11's `best.bin` is also encoder v2, and main is now v3.
  So TRK trains from scratch.
- **Decks.** The 20 decks of `TRK-CANDIDATE-POPULATION.json` are bound by name
  to current ids (`trk-pop20`). The BOT-175 pod files they came from hold grp
  ids that now point at the wrong card in 460 of 800 slots (roster
  renumbering). Nothing live reads those files.
- **A tier-slate seat.** `mlp-v3@<weights>@<pack>` (greedy) and `mlp-v3s@...`
  (sampled, splitmix64 seeded by the game seed, so a game stays a pure function
  of its seed) as a `PlayerSpec`. The patch is `mlp-seat.patch`, uncommitted
  in `../DeckLogic-mlpseat`. Committing it changes the TRK admission tuple's
  `policy_sources_sha256` (`admission_tuple.py:175` hashes `src/policy/*.rs`) and
  stales 13 admitted rows, so it waits until after release and a re-freeze. The
  patch also has a research-only `DECKLOGIC_EXPORT_ARM_DECKS` switch in
  `rsch17-evaluate` that writes the slate's 1,954 arm decks.

## Training trials

| Stage | Data | vs Deep v20 (1,000 mirrored games) |
|---|---|---|
| clone (t1) | 20k Deep self-play games on trk-pop20; 87.4% move agreement (uniform 32%) | 0.404 ± 0.011 |
| PPO stage 1 (t2) | 120 iters x 200 games on trk-pop20, 24 min | **0.514 ± 0.012** on trk-pop20 |
| PPO stage 2 (t3) | + 16 funnel decks | 0.535 on trk-pop20, **0.348** on the funnel decks |
| PPO stage 3 (t4) | + the slate's 1,954 arm decks, 240 iters, 26 min | ~0.35 vs Deep in training games on arm decks (from 0.24) |

It matches Deep on decks it practised, and does not yet generalise to unfamiliar
TRK decks. FRA's E11 generalised to held-out human trophy decks after training
on about ten times more decks and practice. TRK has no human decks yet.

## Speed

- A raw forward pass with the sim is about 0.15 ms per decision, about 28x
  Deep v20 per decision. Self-play mirror: 1,000 games in 5.4 s on 28 workers.
- In `rsch17-evaluate`, greedy MagicLP mirrors stall to the turn cap in about 3%
  of games, against Deep's 0.05%. Sampled play fixes it (0.05%, the same arm
  decks, 2,000 games each way).
- A sampled MagicLP slate (977 arms, 2,063,424 games) took **75 min** on 28
  workers. A Deep family takes about 4 h. The slate's own per-game overhead
  keeps the gain to about 3x.

## Grades: reliability up, agreement with people not

One MagicLP family (`magiclp-tiers.json.gz`, graded by stage 3's iteration 240):

| | MagicLP, 1 family | Deep, 1 family | Deep, 4 families | prior |
|---|---|---|---|---|
| population reliability (grading bot / pooled) | 0.556 / 0.702 | 0.449 / 0.611 | 0.693 / 0.826 | n/a |
| vs Draftsim reviewer (270 cards) | 0.132 | 0.206 | 0.213 | **0.400** |
| vs MTG Arena Zone reviewer (239) | 0.255 | 0.290 | 0.351 | **0.466** |
| vs Deep 4 families | 0.555 | 0.464 | n/a | 0.098 |
| vs prior | 0.006 | n/a | 0.098 | n/a |

Paired bootstrap: MagicLP minus Deep-4 against the reviewers is -0.19 to 0.03
and -0.21 to 0.03 (no difference shown). Prior minus MagicLP is 0.09 to 0.44 and
0.02 to 0.38 (the prior is better).

MagicLP reproduces Deep's card values (0.555) and is more repeatable per hour.
It is no closer to people. A network cloned from Deep and trained to beat it
inherits Deep's sense of a good card.

## What this means

- **Not for TRK launch grades.** The four-family Deep table stays as staged, and
  the prior remains the stronger face.
- **The decisive test is FRA**, where MagicLP is properly trained and 17Lands has
  matured:
  1. retrain an FRA net on encoder v3;
  2. run an FRA tier slate with it;
  3. score it against 17Lands as RSCH-48 did.
  If it beats Deep's 0.25-0.35 and approaches the prior's 0.55, set-specific
  models become the grading engine. About the same as Deep means speed only.
  Worse means stop.
- If it passes, then: commit the seat after release (re-freeze the admission
  tuple), key the vocabulary by Oracle ID so a set survives its re-key and new
  sets can share card features, and build one command per set (clone, PPO on
  thousands of generated decks, grade).
