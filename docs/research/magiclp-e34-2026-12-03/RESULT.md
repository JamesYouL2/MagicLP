# E34: msearch's honest worlds drawn through a learned belief over the opponent's hand

Simulator f1a18443d (sim-engine-v277), kit `f1a18443d-d7e732070`; seated Deep deep-format-v26. Net MagicLP-6 (`magiclp/magiclp-6.bin`, sha256 2f12027ae784…) throughout. Belief `belief.bin` (sha256 188c7168044a…, on the box at `~/work/runs/e34/`). Fresh seeds 1,241,000,000 (belief training data), 1,251,000,000 (transfer data) and 1,261,000,000 (the matches).

## Verdict

**No win.** msearch-belief R=4 against raw MagicLP-6 scores 0.667 ± 0.006, against honest msearch's 0.669 ± 0.006 on the same deals. That is **−0.002 ± 0.007** paired. The rule fixed before the matches needed +2 paired standard errors, so the belief is not adopted.

| arm (6:8:16:1:0.99) | vs raw MagicLP-6 (2,000 pairs) | vs Deep v26 (1,000 pairs) |
|---|---|---|
| honest worlds | 0.669 ± 0.006 | 0.822 ± 0.008 |
| belief, R=4 | 0.667 ± 0.006 (−0.002 ± 0.007) | 0.817 ± 0.008 (−0.005 ± 0.008) |
| belief, R=8 | 0.673 ± 0.006 (+0.004 ± 0.007) | not run |
| oracle hand (ceiling) | 0.717 ± 0.006 (+0.048 ± 0.007) | 0.834 ± 0.008 (+0.012 ± 0.009) |

Differences are paired against honest worlds on the same deals. Heldout-64, mirrored deals, format-pool-v1 knowledge, no errors. The full output and search totals are in [matches.txt](matches.txt).

The rule, fixed before the matches: adopt the belief if msearch-belief R=4 scores above honest msearch against raw MagicLP-6 by at least 2 paired standard errors. R=8, Deep v26 and the oracle-hand ceiling are description only.

## The question

msearch samples W worlds per decision. In an honest world, the opponent's unseen cards are drawn from the whole format pool (`format-pool-v1`), with no regard to what the opponent has shown. E30 found that seeing the opponent's true hand is worth about +0.05 against raw MagicLP-6. Can a belief learned from the seat's own observation recover some of that?

The belief is a small head on MagicLP-6's frozen trunk ([belief.rs](../../../src-tauri/sim/examples/mlp_actor/belief.rs), [belief.py](../../../ml/mlp_selfplay/belief.py)):
- it computes a query from the trunk, `q = L2·relu(L1·trunk + b1) + b2` (hidden 256, width 64);
- a hand's score is `Σ_c (C[c]·q + bias[c])` over the hand's cards; the 307 net ids are joined by 5 ids for basic lands, which the net's vocabulary doesn't name;
- it is trained with InfoNCE to pick the true hand out of 15 hands the same sampler drew at the same decision, so the score estimates log p(hand | observation) − log q(hand).

In search (`msearch-belief:R:K:W:H:Z:G:<belief>:<net>`), each decision draws R·W honest proposals and keeps W of them by Gumbel top-k on the score. That samples W worlds without replacement, in proportion to the belief's weight. Everything else is msearch 6:8:16:1:0.99.

## The belief

It was trained on 185,038 decisions from 3,000 MagicLP-6 self-play games on pool-all (seed 1,241,000,000; `selfplay --hands 15 --hands-frac 0.5`), split 80/10/10 by game. Validation was best at epoch 1 and training stopped at epoch 4. It was then scored on 35,677 decisions from 600 games on heldout-64 (seed 1,251,000,000), whose decks are disjoint from pool-all. Data: [belief.bin.json](belief.bin.json), [belief.log](belief.log).

| | test (pool-all) | transfer (heldout-64) |
|---|---|---|
| picks the true hand of 16 (chance 0.0625) | 0.335 | 0.331 |
| InfoNCE loss (chance 2.773) | 2.100 | 2.142 |
| basics-in-hand error, one draw → belief's pick | 1.02 → 0.66 | 1.00 → 0.65 |
| share of true hand's cards held, one draw → belief's pick | 0.068 → 0.063 | 0.078 → 0.073 |

It generalises to unseen decks, but what it learned is the **shape** of the hand: how many lands the opponent is holding. It does not pick hands that hold more of the opponent's actual cards.

## Reading

**Picking among format-pool proposals cannot recover the opponent's cards.** On the transfer data ([scripts/proposals.py](scripts/proposals.py)):
- one proposal holds 3.3% of the true hand's nonbasic cards;
- the best of all 15, picked by an oracle, holds only 16.3%;
- in 51% of decisions, no proposal holds any of the opponent's nonbasic cards at all.

The pool-all data gives the same numbers (2.9%, 15.5%, 53%). Reweighting the proposals can at most choose among hands that are nearly all wrong. What the belief can fix, the land count, is not what the oracle hand's +0.048 is made of. In searched decisions, R=4 changed the net's move as often as honest worlds did (23.9% against 24.5%). The oracle hand changed it more often (26.9%).

**Cost.** The belief costs little and gains nothing. World setup per searched decision rose from 3.6 ms (honest) to 5.2 ms (R=4) and 7.1 ms (R=8), out of about 140 ms of search. Search time per decision varied more between runs (134–171 ms) than the belief adds, so wall times are not compared.

**What it means.** The ceiling is small too: the oracle hand is worth +0.048 against raw MagicLP-6 but only +0.012 ± 0.009 against Deep v26 (E30 with t5: +0.054 / +0.026). Any gain from opponent modelling has to come from the proposal: drawing unseen cards from what is consistent with the opponent's shown colours and cards, rather than reweighting format-pool draws. Even a perfect version of that would capture part of +0.05 against MagicLP-6 and of +0.01 against Deep. Keep honest worlds: `msearch:6:8:16:1:0.99` stays the recommended setting.

## Checks

- Self-play without `--hands` is byte-identical to the previous kit's.
- With `--hands`, the shards are identical too: hand lines use their own random stream.
- All 678 hand checks of a pilot matched: the logged first sample's hand equals the hand of the world search would build from it.

## Reproducing

Run on the box, in `~/work/runs/e34`, with kit `f1a18443d-d7e732070` (`engine_cycle.py kit --build box`).
- `scripts/data.sh`: the self-play hand logs (`train`, `heldout`).
- `cd ml/mlp_selfplay; python belief.py --net magiclp-6.bin --data ~/work/runs/e34/train --test ~/work/runs/e34/heldout --out ~/work/runs/e34/belief.bin` (writes `belief.bin` and `belief.bin.json`).
- `scripts/m.sh`: the seven matches (`scripts/ev.sh` runs one), about 1.7 h on 16 workers. Then `python3 scripts/pair.py r-honest r-b4 … d-hand:d-honest` as in [matches.txt](matches.txt).
- `python3 scripts/proposals.py heldout.hands.jsonl`: the proposal-overlap numbers.
