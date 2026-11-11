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
  of its seed) as a `PlayerSpec`. The patch is uncommitted in
  `../DeckLogic-mlpseat`; it is a diff against DeckLogic's simulator source, so
  it is kept with DeckLogic and not in this repository. Committing it changes the TRK admission tuple's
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

## The decisive test: FRA against 17Lands (run the same evening)

FRA has a strong MagicLP recipe (E11) and a human answer key. Same pipeline as
TRK, on this machine (scripts in `fra/`):

1. The FRA slate's inputs were regenerated on the current pack (the old pools
   were validated against an older pack): 400 pools, 2 holdout pools, two
   funnels with RSCH-40's recipe. 860 arms after the same two unshellable
   cards are dropped.
2. Clone of Deep v20, 40,000 games on the 96 human trophy decks + the slate's
   1,720 arm decks + 16 funnel opponents: 89.4% move agreement, **0.412 vs Deep
   on curated10** (unseen human decks).
3. PPO, 360 iterations (about 5.8M decisions, one seed): **0.460 vs Deep on
   curated10, 0.528 ± 0.012 on the arm decks it grades.** E11 reached 0.665 on
   curated10 with about 2.5x the clone games and two 15M-decision seeds
   averaged.
4. Sampled MagicLP slate: 935,680 games in about 32 min, 0.4% caps.
   Population reliability is 0.359 (grading net) / 0.483 pooled.

Against 17Lands FRA PremierDraft IWD (RSCH-48's set, 247 cards, `fra/score.json`):

| Source | rho vs people | MagicLP minus it, 95% |
|---|---|---|
| day-0 prior | **0.549** | -0.60 to -0.29 |
| Deep table e149-c1 | 0.288 | -0.32 to -0.04 |
| Deep table e149 | 0.354 | -0.36 to -0.14 |
| Deep table e176 | 0.248 | -0.26 to -0.03 |
| Deep table e184 | 0.252 | -0.27 to -0.03 |
| **MagicLP (this run)** | **0.101** | |

MagicLP agrees with the Deep tables at 0.38-0.57 and with the prior at 0.06.

**Verdict at this scale: worse than Deep against people, every interval
excluding zero, and far below the prior.** Its low reliability (0.36) bounds how
well it could agree with anything, so part of the gap is noise. Nothing here
suggests its card values sit closer to people's than Deep's: it is a noisier
copy of them, on TRK and on FRA alike.

**What this means for the roadmap.** Set-specific MagicLP models are not a route
to more trustworthy grades on their own. They are a fast, strong player. Their
value is practice opponents (no GPU, about 0.15 ms per move) and cheap
simulation. Grades should keep leaning on the prior, with a minority simulator
weight (DRAFT-94), and be scored against 17Lands when it matures (RSCH-45). A
full E11-scale FRA run (about 12 h) would settle whether the shortfall is only
scale. It is worth running only if a fast grader is wanted for reasons other
than agreement with people.
