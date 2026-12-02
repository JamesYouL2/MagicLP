# E30: what hidden information is worth to MagicLP's search

Simulator f1a18443d (sim-engine-v277), kit f1a18443d-625bc7e, magiclp-6. Every match reuses E29's seed, 1,130,000,000, on heldout-64 with knowledge format-pool-v1, so each game pairs with the same game in E29. Scores are for the searching side against raw magiclp-6, with standard errors over mirrored deal pairs.

**Question.** E29's search (`msearch`) samples its worlds honestly, from what the seat knows. How much stronger would it be if it could see the hidden cards? This asks whether the search is held back by hidden information, the "information-bound" claim of the Gin Rummy paper (arXiv 2607.06854), tested here directly.

**Answer.**
- Against raw magiclp-6, seeing the opponent's hand is worth **+0.054 ± 0.022** to the search (0.666 against honest 0.613). That is about half of what honest search already gains over the raw net (+0.11).
- Against Deep v26 it is worth **+0.026 ± 0.011** (0.814 against honest 0.788), about a third of honest search's own gain there (+0.068).
- Seeing everything, including the library order and the dice, gains only +0.010 ± 0.022. That run is limited by its switch rule (below), not by what it knows.

## The worlds

`search.rs` has a `WorldMode`, chosen by the side's prefix. Everything else is the same (`K:W:H:Z:G` = 4:16:16:2:0.9 except where noted):

| side | worlds |
|---|---|
| `msearch:` (honest, E29) | `SeatGame::mask_knowing`, then hidden cards sampled from the seat's knowledge basis |
| `msearch-hand:` | the true hands and every other hidden card; libraries reshuffled except pinned cards; fresh randomness per world (`noise::reshuffled` of the true world) |
| `msearch-full:` | the true hidden world as it is (`HiddenWorld::true_of`), including library order and the game's own random state: every rollout replays the real future of its line, to the extent both seats play the net greedily |

The net in the rollouts still sees only its normal view; only the worlds cheat.

## Results (200 pairs each)

| run | side | score | vs honest (paired) | switched / searched | search s/game |
|---|---|---|---|---|---|
| s2-h16 (E29) | `msearch:4:16:16:2:0.9` | 0.613 ± 0.018 | | 11.4% | 6.6 |
| hon-h16 | the same, new binary | 0.613 ± 0.018 | identical game by game | 11.4% | 8.9 |
| **oh-h16** | `msearch-hand:4:16:16:2:0.9` | **0.666 ± 0.018** | **+0.054 ± 0.022** | 16.8% | 9.0 |
| of-h16 | `msearch-full:4:2:16:2:0.9` | 0.623 ± 0.019 | +0.010 ± 0.022 | 34.3% | 2.1 |

Against deep-format-v26 (400 pairs), paired with E29's honest d1-h16:

| run | side | score | vs honest (paired) | switched / searched |
|---|---|---|---|---|
| d1-h16 (E29) | `msearch:4:16:16:2:0.9` | 0.788 ± 0.013 | | 9.8% |
| **oh-d16** | `msearch-hand:4:16:16:2:0.9` | **0.814 ± 0.013** | **+0.026 ± 0.011** | 14.0% |

No match had an error, a refused search or a fallback world. hon-h16 reproduces E29's s2-h16 exactly, so the new code leaves honest search unchanged.

- **The opponent's hand is worth about +0.05.** The hand oracle switches more often (16.8% against 11.4% of searched decisions) and wins more, with the same budget.
- **The full oracle doesn't help as much as it should.** Its worlds are identical, so W=2 is enough, the paired standard error is 0, and z=2 becomes "switch on any positive lead". It switches on 34% of searched decisions, including leads that are only noise in the value head at the horizon. A fair full-oracle run needs a minimum lead in place of the z rule. Not run.
- **Caveat: the opponent is the rollout policy.** Raw magiclp-6 is the opponent here, and it is also the policy that plays the opponent in the rollouts. So an oracle rollout predicts this opponent unusually well. Against Deep v26, whose play the rollouts don't model, the hand is worth half as much (+0.026).

## What it means

- **MagicLP's search is not mainly limited by hidden information.** Honest search gains +0.11 over the net. Knowing the opponent's hand adds +0.05 on top against the mirror opponent and +0.026 against Deep, against honest search's +0.068 there. The bigger lever is search itself, not information.
- **Hidden information matters more here than in Twilight Struggle.** DeepStruggle measured privileged search as worth "nothing measurable (+2.5 pp)" once its nets matured (`research/log/search_cost_and_coverage.md`). An oracle critic there gained 0.002 AUC (`P30_oracle_critic_auc.md`). In Magic, the hand is worth a measurable 0.03–0.05 to the search.
- **Search gains more in Magic than in Twilight Struggle on mature nets.** DeepStruggle's rollout root `4:32:4:z2` is the same design as msearch, and scores 55.9% ± 1.1 (+41 Elo) against its net (`E7_rollout_root_tuning_R39.md`). Gumbel MCTS at 256 evaluations scores 58.8% (+61 Elo, `E7_gumbel_headroom.md`). msearch scores 0.613 (about +80 Elo) at z=2 and 0.637 at z=1. The nets and games differ, so this compares rough sizes only.
- **For the Gin Rummy paper's claim:** in a game where it can be tested cleanly, a search with perfect information about the opponent's hand gains, but honest search already gains twice as much. The agents aren't "information-bound".

## Cheap tuning of honest search (2026-12-01)

Six more honest settings on the same 200 pairs against raw magiclp-6, each paired with E29's runs. `K:W:H:Z:G` as above. The search time is per game and per search side. The tuning runs shared the 16-core box four or two at a time, so their times compare with each other but not with the table above.

| run | `K:W:H:Z:G` | score | vs s2-h16 (z2) | vs s3-h16z1 (z1) | switched / searched | search s/game |
|---|---|---|---|---|---|---|
| s2-h16 (E29) | 4:16:16:2:0.9 | 0.613 ± 0.018 | | | 11.4% | |
| s3-h16z1 (E29) | 4:16:16:1:0.9 | 0.637 | +0.024 | | | |
| t3-k6z1 | 6:16:16:1:0.9 | 0.634 ± 0.018 | +0.021 ± 0.019 | −0.004 ± 0.014 | 26.8% | 21.9 |
| t1-z1h32 | 4:16:32:1:0.9 | 0.651 ± 0.019 | +0.039 ± 0.019 | +0.014 ± 0.020 | 23.0% | 24.9 |
| t2-w32 | 4:32:16:2:0.9 | 0.655 ± 0.019 | +0.043 ± 0.017 | +0.018 ± 0.016 | 14.0% | 28.0 |
| t4-g95z1 | 4:16:16:1:0.95 | 0.659 ± 0.020 | +0.046 ± 0.019 | +0.021 ± 0.015 | 25.6% | 16.0 |
| t6-h32g95z1 | 4:16:32:1:0.95 | 0.669 ± 0.018 | +0.056 ± 0.020 | +0.031 ± 0.019 | 22.1% | 26.8 |
| **t5-w32g95z1** | **4:32:16:1:0.95** | **0.674 ± 0.020** | **+0.061 ± 0.020** | **+0.036 ± 0.018** | 26.7% | 28.6 |

- **The switch threshold matters most.** Going from z=2 to z=1 is worth +0.024 on its own (E29).
- **Each of these helps a little on top of z=1:** a wider gate (search when the net's top move is below 0.95 rather than 0.9), more worlds, and a longer horizon. Each gains about +0.015–0.02, about one standard error apiece. More candidates (K=6) add nothing: the net's top four already hold the move worth switching to.
- **Combined, more worlds plus the wider gate (t5) score 0.674**, +0.061 over E29's setting. Paired with t4, the extra worlds add +0.015 ± 0.017. That is a little above the hand oracle at E29's setting (0.666), at about 2.3 times the search cost: twice the rollouts per searched decision, on 14% more decisions.
- **Caveat: this is the best of six settings on one set of pairs**, so its score is biased upward. The next section re-scores it on fresh seeds.

## Fresh-seed confirmation (2026-12-01)

t5 (4:32:16:1:0.95) and E29's s2 (4:16:16:2:0.9) were re-scored on 400 new pairs (seed 1201000000), against the raw net and against Deep v26. The raw net also played Deep on the same pairs. Every row shares the same deals, so the differences are paired.

| search side | vs raw magiclp-6 | vs Deep v26 |
|---|---|---|
| none (raw net) | | 0.741 ± 0.014 |
| s2, 4:16:16:2:0.9 | 0.616 ± 0.012 | 0.799 ± 0.013 |
| **t5, 4:32:16:1:0.95** | **0.659 ± 0.014** | **0.818 ± 0.013** |

- **Against the raw net, t5 beats s2 by +0.043 ± 0.014** (paired, about 3 standard errors). On the tuning pairs the gap was +0.061, so about a third of it was selection bias, but most of it holds.
- **Against Deep v26, t5 − s2 is +0.018 ± 0.012**, not significant on its own, but in the same direction. Search as a whole is worth +0.076 ± 0.015 over the raw net here (t5 − raw).
- **The raw net scores 0.741 against Deep on these seeds**, against 0.721 on E29's. That spread is just the deals; compare only within one set of pairs.
- **t5 costs about twice s2's search time.** It is now the recommended honest setting (pass it as `msearch:4:32:16:1:0.95:NET`; nothing in the code defaults to it).

## Reproducing

On the box in `~/work/runs/e30` (binary `mlp_actor` built from this branch, `ev.sh NAME A B SEED PAIRS WORKERS`, `cmp.py` for the table):

```
N=$HOME/work/runs/magiclp/magiclp-6.bin
./ev.sh oh-h16 msearch-hand:4:16:16:2:0.9:$N mlp:$N 1130000000 200 5
./ev.sh of-h16 msearch-full:4:2:16:2:0.9:$N mlp:$N 1130000000 200 5
./ev.sh oh-d16 msearch-hand:4:16:16:2:0.9:$N deep-format-v26 1130000000 400 15
python3 cmp.py s2-h16 hon-h16 oh-h16 of-h16
# tuning: tune.sh and tune2.sh in the same folder (t1-t6 above)
# fresh-seed confirmation: confirm.sh, then pair.py c-t5-raw c-s2-raw (same folder)
```
