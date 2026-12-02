# Has PPO worn out MagicLP's ability to learn? (2026-12-02)

E22–E31 found that more PPO no longer moves MagicLP. Neither a new simulator, a league, a bigger net nor
MagicLP-6's own search as a partner (E31) changed that. One explanation is plasticity loss: a net trained
for a long time on a shifting target loses units and feature rank and stops learning from any signal. If
that were the cause, a fresh start would pay. This check measures it on the nets we have.

## Method

`ml/mlp_selfplay/plasticity.py`, on 20,000 decisions sampled from 200 MagicLP-6 self-play games (pool-all
decks, sim-engine-v277, seed 2).

- **Nets.**
  - a freshly initialized net of the same sizes;
  - E11's Deep v20 clone after one DAgger round (`clone/r1`, where PPO started);
  - E11's first PPO mark (`L-k01`);
  - MagicLP-1 to MagicLP-6.

  The clone and `L-k01` were trained on `mlp-enc-v2` and were carried to v3 with `widen.py`, as
  MagicLP-1 was.
- **Dead / dormant units.** A unit is dead if it is zero on every decision (object rows for `obj2`).
  It is dormant if its mean |activation| is at most 2.5% of its layer's mean (Sokar et al. 2023).
- **srank.** The effective rank of a layer's features over 4,000 rows: the fewest singular values that
  hold 99% of their sum (Kumar et al. 2021).
- **Fit.** A copy of each net learns fixed random targets with Adam for 300 minibatches of 512
  decisions: a random policy over each decision's offered actions and a random win label. The output
  layers are reset first, so every net starts from the same uniform policy and even value, and only its
  features differ. The loss starts at 2.089 for every net.

## Results

Each layer cell is dead / dormant / srank.

| net | obj2 (128) | tr1 (512) | tr2 (512) | v1 (256) | fit, lr 1e-4 | fit, lr 1e-3 | ‖tr1‖ |
|---|---|---|---|---|---|---|---|
| fresh | 0.00 / 0.01 / 120 | 0.01 / 0.18 / 430 | 0.04 / 0.23 / 401 | 0.10 / 0.25 / 196 | 2.076 | 2.046 | 13 |
| clone r1 | 0.06 / 0.07 / 116 | 0.49 / 0.52 / 235 | 0.32 / 0.33 / 325 | 0.10 / 0.17 / 207 | 2.071 | 1.794 | 117 |
| L-k01 | 0.06 / 0.07 / 114 | 0.49 / 0.53 / 234 | 0.32 / 0.34 / 322 | 0.09 / 0.20 / 202 | 2.072 | 1.823 | 118 |
| MagicLP-1 | 0.06 / 0.07 / 113 | 0.49 / 0.53 / 229 | 0.32 / 0.36 / 309 | 0.08 / 0.21 / 199 | 2.074 | 1.809 | 119 |
| MagicLP-2 | 0.06 / 0.07 / 113 | 0.48 / 0.53 / 231 | 0.32 / 0.36 / 312 | 0.06 / 0.19 / 203 | 2.075 | 1.830 | 120 |
| MagicLP-3 | 0.05 / 0.07 / 114 | 0.48 / 0.51 / 237 | 0.32 / 0.35 / 316 | 0.07 / 0.14 / 212 | 2.075 | 1.806 | 120 |
| MagicLP-4 | 0.05 / 0.06 / 114 | 0.47 / 0.50 / 242 | 0.32 / 0.34 / 318 | 0.07 / 0.11 / 217 | 2.071 | 1.822 | 120 |
| MagicLP-5 | 0.05 / 0.06 / 115 | 0.46 / 0.49 / 246 | 0.32 / 0.34 / 318 | 0.05 / 0.11 / 218 | 2.073 | 1.806 | 121 |
| MagicLP-6 | 0.05 / 0.06 / 114 | 0.46 / 0.49 / 246 | 0.32 / 0.34 / 322 | 0.04 / 0.09 / 219 | 2.072 | 1.804 | 121 |

The action layer's input (`a_out`) had no dead or dormant units in any net (srank 241–246).

## Reading

- **PPO hasn't worn the net out.** From the clone to MagicLP-6 (well over 100M PPO decisions), every
  measure is flat or slightly better.
  - Dead units in `tr1` went from 49% to 46%, and in `v1` from 10% to 4%.
  - `tr1`'s rank rose from 235 to 246.
  - The fit speed doesn't change, at 1.79–1.83 at lr 1e-3.
- **Half the trunk died during cloning.** 49% of `tr1`'s units and 32% of `tr2`'s were already dead in
  the clone, against 1% and 4% in a fresh net. The trunk weights also grew about 9× in norm during
  cloning. In effect MagicLP runs on about 275 of `tr1`'s 512 units.
  - That is unused capacity rather than lost plasticity. E27's wider arm and E17 found that more width
    doesn't pay, so the missing half is probably not the limit either.
- **Trained nets fit new targets faster than a fresh one.** At lr 1e-3 they reach 1.80 against 2.05 for
  the fresh net. Their features are useful for learning, not worn out.

## Decision

The plasticity case for a from-scratch trial fails. The other part of the proposal was a larger
learning-rate cap and bigger batches. E10 tried those, and E13/E14 found that smaller steps won (which
is how the cap came to be 1e-4). So E32 as proposed is not worth the box time.

The plateau is more likely a limit of what the net can represent or of the training signal. E29's
students copied only 11–16% of the search's held-out corrections, and E31's search partner didn't move
the learner either. The net doesn't absorb what search finds, even though the search's corrections
reproduce and win. Search at play time, which adds +0.06 to +0.08 in DeckLogic and Forge, remains the
way to more strength.

## Reproduce

```
A=target/release/mlp_actor; K=kits/f1a18443d-10e4a94b0/etl/sim/sim_FRA.json.gz
$A selfplay --pack $K --decks runs/e11/decks/pool-all.json --workers 6 --net runs/magiclp/magiclp-6.bin \
  --games 200 --seed 2 --first-id 0 --out runs/plasticity/pool6
$A encoder --pack $K --decks runs/e11/decks/heldout-64.json --workers 1 --out runs/plasticity/encoder
# clone r1 (box: ~/work/runs/e11/clone/r1/bc.pt) saved with net.save_weights, then widen.py; L-k01 widened likewise
.venv/bin/python ml/mlp_selfplay/plasticity.py --data runs/plasticity/pool6.bin \
  --encoder runs/plasticity/encoder.json --nets fresh runs/plasticity/clone-r1.bin \
  runs/plasticity/L-k01-v3.bin runs/magiclp/magiclp-{1,2,3,4,5,6}.bin --out runs/plasticity/report.json
```
