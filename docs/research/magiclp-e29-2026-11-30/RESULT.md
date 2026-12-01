# E29: search around MagicLP-6, and whether expert iteration can learn from it

Simulator f1a18443d (sim-engine-v277), kit f1a18443d-625bc7e. Every match is on seed 1,130,000,000, heldout-64, knowledge format-pool-v1. Scores are for the first-named side, with standard errors over mirrored deal pairs.

E29 asks two questions:

1. **How much stronger is MagicLP-6 with search at decision time?**
2. **Can that search be distilled back into the net (expert iteration)?** DeepStruggle (Twilight Struggle) found that a mature net's search corrections were reproducible but couldn't be learnt (`~/deepstruggle/research/log/E7_distill_ladder.md`).

**Answers:**

1. Search adds a lot. Against raw MagicLP-6 it scores **0.613–0.637**. Against Deep v26 it scores **0.788**, where raw MagicLP-6 scores 0.721: a paired **+0.068 ± 0.012**.
2. Distillation doesn't work. On 600, 1,200 and 2,400 self-play games with search, no student departed usefully from the net. Every student lost value on held-out games, though the search's own corrections there are worth +0.012 per searched decision and reproduce 88% of the time. That is DeepStruggle's result, again.

## The search (`msearch`)

`mlp_actor` has a new side, `msearch:K:W:H:Z:G:<net>` (`examples/mlp_actor/search.rs`):

- **Gate.** It searches only when the net's top action has probability below G (0.9). That's about 29% of the decisions with a choice.
- **Candidates.** It takes the net's top K (4) actions.
- **Worlds.** It samples W (16) worlds honestly. It masks the game to what the seat knows (`SeatGame::mask_knowing`), then samples the hidden cards from the same knowledge basis the seat plays with. Every candidate is played in the same worlds, so the comparison is paired.
- **Rollouts.** Each candidate is played on with the net's greedy choices for both seats, for H (16) choice decisions or to the end. A rollout that stops early is scored with the net's value head.
- **Switch.** It plays the best candidate instead of the net's top only if the paired lead is positive and at least Z (2) standard errors.

## 1. Search strength

| run | spec K:W:H:Z:G | opponent | pairs | score | searched / switched | search per game |
|---|---|---|---|---|---|---|
| s2-h16 | 4:16:16:2:0.9 | raw magiclp-6 | 200 | **0.613 ± 0.018** | 29% / 11.4% of searched | 7 s |
| s3-h16z1 | 4:16:16:1:0.9 | raw magiclp-6 | 200 | **0.637 ± 0.020** | 30% / 25.7% | 10 s |
| s4-h32 | 4:16:32:2:0.9 | raw magiclp-6 | 200 | 0.631 ± 0.017 | 29% / 7.1% | 14 s |
| s5-h8 | 4:16:8:2:0.9 | raw magiclp-6 | 200 | 0.616 ± 0.018 | 29% / 18.6% | 4 s |
| s1-full | 4:16:0:2:0.9 (to the end) | raw magiclp-6 | 200 | 0.560 ± 0.013 | 28% / 1.7% | 39 s |
| d1-h16 | 4:16:16:2:0.9 | deep-format-v26 | 400 | **0.788 ± 0.013** | 32% / 9.8% | 8 s |
| d0-raw | (raw magiclp-6) | deep-format-v26 | 400 | 0.721 ± 0.014 | | |

Against s2-h16 game by game: s3 +0.025 ± 0.017, s4 +0.019 ± 0.018, s5 +0.004 ± 0.021, s1 **−0.052 ± 0.020**. d1 against d0: **+0.068 ± 0.012**.

No match had an error, a refused search or a fallback world.

- **Search makes MagicLP-6 clearly stronger.** It gains about 0.11–0.14 against itself and 0.068 against Deep v26. That's more than any retrain since E21 (E24–E28 moved by about 0.01 against the incumbent).
- **The critic matters.** Rollouts truncated at 8–32 decisions and scored by the value head beat full rollouts by 0.05, at a fifth of the cost.
  - Full rollouts almost never switch (1.7%). Greedy play to the end is too noisy to clear 2 standard errors at 16 worlds.
  - This matches DeepStruggle, where the critic carried the search.
- **Cost.** At H=16 a search takes 0.33 s and adds about 7 s to a game, against well under a second for the raw net.
- **z=1 and H=32 may be a little better** than the default, but neither is clearly so at 200 pairs.

## 2. Expert iteration

### Data

`mlp_actor searchplay` plays msearch (4:16:16:2:0.9) in both seats on the training pod (`fra-pod-96`, seed 29001). It records every decision with a choice: the net's own logits and value, the action played (the search's pick where it ran), and whether the search ran and switched. `<out>.search.jsonl` keeps each search's candidates, probabilities and per-world values.

| shards | games | decisions | searched | switched |
|---|---|---|---|---|
| sp-0 | 600 | 95,873 | 26,258 | 3,123 |
| sp-600 | 600 | 86,739 | 24,288 | 3,140 |
| sp-1200 | 600 | 87,236 | 23,476 | 2,966 |
| sp-1800 | 600 | 93,103 | 27,666 | 3,118 |
| all | 2,400 | 362,951 | 101,688 | 12,347 |

A shard of 600 games takes 18–26 minutes at 8 workers, with no errors. Worlds fell back to a reshuffle of the true hidden cards 2,528 times in 5.6M rollouts (0.05%).

### The check, fixed before training

`ml/mlp_selfplay/distill.py` fine-tunes a student from magiclp-6. The last 15% of games by id are held out. On held-out searched decisions it reports:

- `depart`: the share where the student's top action differs from the net's;
- `agree`: the share of the search's switches where the student plays the search's pick (DeepStruggle's "held-out agreement on departures");
- `gain`: the student's departures, scored with the search's own per-world values. A decision where the student keeps the net's action scores 0. This is an honest estimate of what its departures are worth, in win probability per searched decision.

**The rule: a student plays games only if `gain` > 0 with `depart` ≥ 5%.**

Two reference points on sp-0's held-out games (3,553 searched decisions, 467 switched):

- **The teacher's corrections are real.** Choosing on 8 of the 16 worlds and scoring on the other 8, the search gains **+0.0127 ± 0.0010** per searched decision.
- **They reproduce.** When a z=2 switch is chosen on 8 worlds, the other 8 agree in **88%** of cases, with a mean lead of +0.077. That's higher than DeepStruggle's teachers (51–75%).

### Students

All runs start from magiclp-6 with an anchor: KL to the net's stored policy (`kl`) and MSE to its stored value. The rows below are the final epoch.

| run | data | target | kl | lr | epochs | depart | agree | fit (train switches) | gain |
|---|---|---|---|---|---|---|---|---|---|
| x1 | sp-0 | search's pick, all searched | 1 | 1e-4 | 4 | 0.084 | 0.036 | | −0.0015 ± 0.0004 |
| x2 | sp-0 | pick, switches ×10 | 0.3 | 1e-4 | 6 | 0.257 | 0.146 | 0.384 | −0.0031 ± 0.0006 |
| x3 | sp-0 | switches only | 0.3 | 3e-4 | 8 | 0.194 | 0.133 | 0.572 | −0.0022 ± 0.0006 |
| x4 | sp-0 | soft: softmax(value / 0.03) over candidates | 0.3 | 1e-4 | 6 | 0.294 | 0.161 | 0.198 | −0.0037 ± 0.0007 |
| x5 | sp-0 | soft, τ 0.01 | 0.3 | 1e-4 | 6 | 0.297 | 0.163 | 0.217 | −0.0034 ± 0.0007 |
| x3q | ¼ of sp-0's training games | as x3 | 0.3 | 3e-4 | 8 | 0.174 | 0.111 | 0.656 | −0.0019 ± 0.0005 |
| x3h | ½ of sp-0's training games | as x3 | 0.3 | 3e-4 | 8 | 0.178 | 0.109 | 0.613 | −0.0018 ± 0.0006 |
| x6 | sp-0 + sp-600 | as x3 | 0.3 | 3e-4 | 8 | 0.207 | 0.160 | 0.521 | −0.0008 ± 0.0005 |
| x7 | all four shards | as x3 | 0.3 | 3e-4 | 8 | 0.167 | 0.145 | 0.469 | −0.0007 ± 0.0003 |

x6 and x7 hold out different games, so their reference points differ. The teacher's split-world gain is +0.0116 ± 0.0007 on x6's held-out games (7,370 searched, 977 switched) and +0.0092 ± 0.0004 on x7's (18,174 searched, 1,857 switched).

**No student passes.** At every epoch of every run, the gain is below 0. Only x6, at −0.0005 to −0.0009, is within two standard errors of 0.

- **The student can fit the corrections but not generalise them.** x3 learns 57% of the training switches, while its agreement on held-out switches stays at 13%. At most 16% of held-out switches are copied by any student, against the teacher's 88% self-agreement. DeepStruggle's students got 18–20% against 75%.
- **More data doesn't help.** Compare students on the same held-out games:
  - On sp-0's held-out games, training on a quarter, half or all of sp-0 moves agreement from 0.11 to 0.13, and gain stays at −0.002.
  - On x6's held-out games (late sp-600 games, unseen by both), x3's student (600 games) scores −0.0006 ± 0.0003 with agreement 0.14. x6 (1,200 games) scores −0.0008 ± 0.0005 with agreement 0.16.
  - x6's smaller loss comes from easier held-out games, not from the extra data.
  - On x7's held-out games (late sp-1800 games), x3's student scores −0.0010 ± 0.0002 with agreement 0.12. x7 (2,400 games, four times the data) scores −0.0007 ± 0.0003 with agreement 0.145.
- **The students are unstable.** At epoch 4, x7 suddenly departed on 36% of held-out searched decisions and lost −0.0038 ± 0.0002, then dropped back to 16% at epoch 5. x6's final student does the same on x7's held-out games (36%, −0.0040). Small changes to the weights move many held-out choices, and the moves are mostly wrong.
- **The rest of the student's departures cost more than the copies earn.** About 20% of the time the student departs from the net, and most of those departures aren't the search's pick.
- **Confidence doesn't single out good departures.** x3's held-out departures were binned by how much more the student prefers its pick over the net's (log-probability margin, 0 to 5.4). In every bin the gain per departure was negative (−0.008 to −0.019), and only 5–17% matched the search. So no threshold on the student's confidence would find a profitable subset.
- **Soft targets do no better.** Learning toward the search's values over all its candidates, rather than its single pick, departs most (30%) and loses most.

## What this means

- **In Magic, as in Twilight Struggle, search corrections on a mature net are real and stable, but the net can't learn them from hundreds or a few thousand games.** The corrections look tied to specific situations that the net's features don't generalise across. DeepStruggle suspected plasticity loss and its tandem effect. Nothing here separates those explanations.
- **Search is the gain to keep.** MagicLP with msearch is about 0.07 stronger against Deep v26 and about 0.12 against itself, for about 7 s a game. Wherever play time allows (benches against XMage or Forge, a playable opponent), run MagicLP with msearch instead of the raw net.
- **Not tried:** a full iteration loop, retraining with PPO on searchplay games or mixing search into self-play at scale. DeepStruggle's search CE on weak nets did work (+74 to +262 Elo at about 40× cost). Distillation here is tested only as a fine-tune of the mature net, which is the case that failed there.

## Reproducing

On the box, in `~/work/runs/e29` (scripts there):

```
N=$HOME/work/runs/magiclp/magiclp-6.bin
./ev.sh s2-h16 msearch:4:16:16:2:0.9:$N mlp:$N 1130000000 200 8
./ev.sh d1-h16 msearch:4:16:16:2:0.9:$N deep-format-v26 1130000000 400 8
./sp.sh sp-h16 4:16:16:2:0.9 600 29001 0 8      # then first ids 600, 1200, 1800
python ml/mlp_selfplay/distill.py --init $N --data sp-h16/sp-0 --work x3 --epochs 8 --keep-weight 0 --kl 0.3 --lr 3e-4
```

`distill.py` options: `--soft TAU` (soft targets), `--switch-weight`, `--keep-weight` (0 = switches only), `--train-frac` (learning curve). The seed is recorded in `ml/mlp_selfplay/remote/plans/e29.json`.
