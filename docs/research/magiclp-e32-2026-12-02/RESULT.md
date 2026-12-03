# E32: cheaper search, and why the net can't learn what search finds

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26; magiclp-6 (sha256 2f12027ae784…). Matches use kit f1a18443d-10e4a94b0 (E31's ~3× faster msearch). The afterstate log uses kit f1a18443d-c954c7feb, which only adds `v1` to the search log; its games are identical. Run by hand in the box's `runs/e32s`. Seeds are in `ml/mlp_selfplay/remote/plans/e32.json`.

**Questions.**
1. Can msearch be made cheaper without losing strength? E30's recommended setting, t5 (`4:32:16:1:0.95`), costs about 19 s of search a game.
2. Why do E29's distilled students fail? Is what search knows already in the net's features, one step of lookahead away, or neither?

**Answers.**
1. **`6:8:16:1:0.99` plays as well as t5 for about a quarter of the search time** (5.0 s a game against 19.3 s). It scores 0.654 against the raw net (t5: 0.659, paired −0.005 ± 0.014) and 0.825 against Deep v26 (t5: 0.818, paired +0.007 ± 0.013). Use fewer worlds per decision, more candidates, and search on more decisions.
2. **Neither.** A probe that reads everything the frozen net computes, plus each move's afterstate value, recovers under 5% of search's gain on held-out games. Picking moves by the net's value one step later is worse than the net's own choice. What search finds only shows up after a line is played out over many decisions.

## 1. Cheaper search

### Offline replay

`mlp_actor searchplay` with a wide spec, `6:48:16:1:0.99`, logged every search's per-world rollout values: 320 games on heldout-64, seed 1,160,000,000, 17,212 searched decisions, no refusals and no fallback worlds. `ml/mlp_selfplay/search_rules.py` replays cheaper rules on those values.
- Each rule sees 32 of the 48 worlds and picks a move. The pick is scored on the 16 held-out worlds as its paired lead over the net's argmax; three folds rotate which worlds are held out.
- Cost is the number of rollouts the rule would run.
- Error bars resample games (5th and 95th percentiles).

Full table: [replay.txt](replay.txt). Selected rows, per game, both seats searching:

| rule | rollouts × t5 | held-out gain × t5 [90%] |
|---|---|---|
| t5: K4, W32, z1, gate 0.95 | 1.00 | 1.00 |
| E29's s2: K4, W16, z2, gate 0.9 | 0.44 | 0.65 [0.62, 0.68] |
| W8 (t5 otherwise) | 0.25 | 0.85 [0.83, 0.86] |
| W16 | 0.50 | 0.93 [0.92, 0.94] |
| K6 | 1.24 | 1.16 [1.13, 1.18] |
| gate 0.99 | 1.21 | 1.24 [1.21, 1.28] |
| racing (look every 8 worlds, drop challengers below −1 SE) | 0.78 | 0.99 [0.99, 1.00] |
| skip challengers with p < 0.02 | 0.74 | 0.70 [0.67, 0.73] |
| gate 0.99, W8 | 0.30 | 1.04 [1.00, 1.08] |
| gate 0.99, K6, W4 | 0.19 | 1.00 [0.94, 1.05] |
| **gate 0.99, K6, W8** | **0.37** | **1.19 [1.14, 1.24]** |
| gate 0.99, K6, W16 | 0.74 | 1.32 [1.27, 1.37] |

- **Worlds have sharply diminishing returns.** 8 worlds keep 85% of 32 worlds' gain.
- **Breadth pays.** Searching more decisions (gate 0.99) and more candidates (K6) each add more gain per rollout than more worlds do.
- **Low-probability candidates matter.** Skipping challengers the net gives under 2% loses 30% of the gain: many good switches go to moves the net barely considered.
- **Racing saves little.** Rollouts are already cheap per look, so early elimination saves about 20% at no loss.
- **About 20% of candidate rollouts exactly repeat another candidate's** (equivalent actions, such as two copies of a card). The engine has no state equality (`GameSim` is only `Clone`), so removing them would need a DeckLogic change. Not done.

### Matches

400 pairs each on E30's confirmation pairs (seed 1,201,000,000, heldout-64, format-pool-v1), so every row pairs game by game with E30's t5 and s2. t5 rerun on the new binary reproduces E30's games exactly. Rule fixed before the matches: a spec counts as t5's strength for less if it scores no more than 0.02 below t5 (paired) at no more than half of t5's search time.

| search side | vs raw magiclp-6 | − t5 (paired) | vs Deep v26 | − t5 (paired) | search s/game | × t5 |
|---|---|---|---|---|---|---|
| none (raw net) | | | 0.741 ± 0.014 | | | |
| t5 `4:32:16:1:0.95` | 0.659 ± 0.014 | | 0.818 ± 0.013 | | 19.3 | 1.00 |
| `6:4:16:1:0.99` | 0.642 ± 0.013 | −0.017 ± 0.016 | | | 3.6 | 0.19 |
| `4:8:16:1:0.99` | 0.651 ± 0.014 | −0.009 ± 0.014 | | | 4.95 | 0.26 |
| **`6:8:16:1:0.99`** | **0.654 ± 0.013** | **−0.005 ± 0.014** | **0.825 ± 0.012** | **+0.007 ± 0.013** | **4.96** | **0.26** |
| `6:16:16:1:0.99` | 0.674 ± 0.013 | +0.014 ± 0.014 | 0.826 ± 0.013 | +0.009 ± 0.012 | 13.6 | 0.71 |

Search time is per game for the searching seat, from a separate run of each spec alone on the 16-core box (first 100 of the same pairs, 16 workers), so the times compare with each other. No match had an error, a refused search or a fallback world.

- **`6:8:16:1:0.99` passes the rule** and is the new recommended setting: level with t5 against both opponents at 0.26× the search time.
- **`6:16:16:1:0.99` is the stronger option** if time allows: a little above t5 against both opponents (about 1 SE each) at 0.71× its time.
- **The offline gain overstates the cheap specs.** It predicted `6:8` at 1.19× t5's gain; in matches the two are level. The replay's units are rollout values against the rollout policy, so it ranks rules but doesn't measure strength. The ranking held.

## 2. Can the net learn what search finds?

E29's students fitted 66% of search's switches on training games but copied only 11–16% on held-out ones. Three readings:
- **Training:** the knowledge is in the net's features, and fine-tuning fails to use it.
- **Lookahead:** it is one step away, in the value of the position a move leads to.
- **Neither:** it is not in the net's features at all.

`ml/mlp_selfplay/search_probe.py` separates the three. Each searched decision gives one row per challenger (a candidate other than the net's argmax), with the target being its paired lead over the argmax.
- The worlds are split in halves A and B. The probe trains on A-half leads from training games (70% by game id) and is scored against B-half leads on test games, so target noise and scoring noise are independent.
- The probe is a small MLP (one hidden layer of 128, dropout, early stopping on validation games), averaged over seeds.
- At test time it plays the challenger with the highest predicted lead, if that lead is above a threshold chosen on validation games, and the argmax otherwise. **Gain** is the B-half lead of its pick, per searched decision.
- **search(A)** is the search itself read off half A: the ceiling.

Feature sets, all from frozen magiclp-6:
- **F0**: the probabilities: log p of the challenger and of the argmax, rank, number of actions, value, entropy, and both actions' kinds.
- **F1**: F0 plus the action head's hidden layer for both moves and the trunk output: everything the policy head reads.
- **F2**: F0 plus the challenger's afterstate lead on half A, the net's value at the first choice after the move minus the same after the argmax. This is one step of lookahead.
- **1ply(A)**: plays the afterstate lead alone, a search without rollouts.

The afterstate value costs nothing to log: every rollout already evaluates its first position after the candidate. The search log now carries it as `v1`.

E29's searchplay data (2,400 games, `4:16:16:2:0.9`, 101,688 searched decisions; [probe-e29.txt](probe-e29.txt)):

| predictor | corr with B lead | gain per searched decision |
|---|---|---|
| search(A) | 0.880 | +0.0103 ± 0.0003 |
| F0 | 0.312 | −0.0000 ± 0.0001 |
| F1 | 0.371 | +0.0001 ± 0.0001 |
| F1, ¼ of the training games | 0.312 | −0.0019 ± 0.0001 |
| F1, ½ of the training games | 0.343 | +0.0000 ± 0.0001 |

A new log with afterstate values (`6:32:16:1:0.99`, 1,200 games on heldout-64, seed 1,211,000,000, 68,536 searched decisions; [probe-v1.txt](probe-v1.txt)):

| predictor | corr with B lead | gain per searched decision |
|---|---|---|
| search(A) | 0.951 | +0.0132 ± 0.0004 |
| 1ply(A) | 0.384 | **−0.0076 ± 0.0005** |
| F0 | 0.384 | −0.0004 ± 0.0001 |
| F1 | 0.462 | +0.0004 ± 0.0002 |
| F2 | 0.492 | −0.0005 ± 0.0002 |
| F1 + F2 | 0.516 | +0.0005 ± 0.0002 |

- **The net's features don't carry search's corrections.** With every feature the policy head reads, the probe recovers +0.0004 of search's +0.0132 per decision, about 3%. Its correlation with the lead comes from recognising bad challengers; it cannot pick out the good ones.
- **This isn't a data shortage.** From ¼ to all of E29's 2,400 games, correlation rises slowly but the gain stays at zero.
- **One step of lookahead doesn't help.** Adding the afterstate lead doesn't change the gain. Played alone, it is worse than the net (−0.0076): the value head right after a move misjudges it more often than the policy does.
- **So search's knowledge comes from playing lines out.** It appears only when a candidate is rolled out over many decisions. That fits E29 and E30: horizon 16 beats full rollouts and short ones lose, and horizon 32 is a little better than 16.

## What it means

- **Run search at `6:8:16:1:0.99`** wherever search is used, or at `6:16:16:1:0.99` when time allows. The Forge and XMage benches still name older settings.
- **The plateau is not a missing input feature.** The net's representation, its value one step ahead, a bigger net (E17, E27), more opponents (E25, E26, E31) and plasticity were each tested; none of them holds what search finds. What search adds is the result of computing lines forward, which a single forward pass does not reproduce, and it cannot be fitted afterwards from logged corrections (E29).
- **A training-side route would have to put search inside the training loop**: AlphaZero-style policy targets from search on every training game, with the net trained toward them throughout, rather than distilling a finished net afterwards. At 5 s of search a game, that is about 60× the cost of a raw self-play game. Not run.
- **Hidden information was not probed here.** E30 measured it directly: seeing the opponent's hand adds about half of honest search's gain.

## Reproducing

On the box in `~/work/runs/e32s` (copies in [scripts/](scripts/)):
- `sp.sh` (wide log) and `sp2.sh` (`v1` log): searchplay.
- `m.sh`: matches against the raw net. `d.sh`: matches against Deep. `tm.sh`: timing. `pair.py`: tables.
- `search_probe.py --net magiclp-6.bin --data PREFIX[,PREFIX] [--fracs 0.25,0.5,1]`: the probe.

Locally, `search_rules.py LOG.search.jsonl` replays the rules.
