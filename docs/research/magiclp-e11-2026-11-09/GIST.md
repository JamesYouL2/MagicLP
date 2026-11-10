# MagicLP: a no-search card-game bot from cloning, PPO self-play and weight averaging

MagicLP is a small neural network that plays Magic: The Gathering Limited inside a
rules simulator. It picks each move with one forward pass and no lookahead. It was
trained by copying a search bot, then playing itself, and it now beats that search
bot about 69% of the time on decks it never trained on.

This note describes the architecture and the training recipe in enough detail to
rebuild it for another game. It is not a code release. The game engine and the
search bot belong to a private project.

MagicLP has no search by choice: that measures the network alone and keeps a
decision under 0.1 ms. Search on top of it would obviously make it stronger.

## What you need before you start

1. **A fast, deterministic simulator** with two calls: "what does this seat see?" and
   "which actions are legal now?". Ours runs a full decision (engine, encoding and
   network) in under 0.1 ms on one CPU core. Data generation is the bottleneck, so
   simulator speed sets how long everything takes.
2. **A view type that cannot leak hidden information.** The encoder reads only the
   acting seat's view. Enforce it in the type system, not by convention.
3. **An existing bot to copy** (optional, but it saved most of the work). Ours is a
   search bot called Deep. A network started from random weights has to discover
   basics like playing lands; a clone starts near the teacher's level.
4. **Fixed opponents and a held-out test set.** In a card game the test set is decks:
   we train on one pool of decks and score on 64 others.

## Architecture

The state is a variable-size set of objects (cards in hand, permanents, stack items)
plus a fixed vector of globals. The actions are a variable-size list, and most of
them refer to objects. The network handles both without attention.

```
per object:   x   = concat(card_embedding[card_id], 72 features)
              h_o = relu(L2(relu(L1(x))))                        # width 128

per decision: pools = for each of 8 groups (zone x owner):
                         concat(sum of h_o, max of h_o)          # 8 x 2 x 128
              h = MLP(concat(pools, 66 global features))         # 2 layers, width 512

value:        v = sigmoid(MLP(h))                                # P(win), 1 number

per action:   z = A_h(h)
                + kind_embedding[action_kind]                    # 47 kinds
                + A_src(sum of h_o over the action's source objects)
                + A_tgt(sum of h_o over the action's target objects)
                + A_args(20 argument features)                   # X, mode, kicked, ...
                + A_card(card_embedding[card])                   # if the action names a card
              logit = Linear(relu(z))                            # width 256 -> 1

policy:       softmax over the offered actions' logits
```

Sizes used: card embedding 64, object 128, trunk 512, head 256, about 1.8M
parameters. That is 4x the width we started with; in the cloning stage, going from
2x to 4x width was worth about 0.01.

Design points that carried over from experiment to experiment:

- **Score actions, don't index them.** There is no fixed action space. Each legal
  action gets its own logit from the state plus the action's own features, so the
  action list can be any length and illegal actions never exist.
- **Actions point at objects.** An action carries up to 6 object references, each
  tagged source or target, and reads those objects' hidden vectors. This is how
  "attack with *this* creature" differs from "attack with that one".
- **Sum and max pooling per group** replaces attention. We tested self-attention
  blocks over the objects and found no gain at this scale.
- **Inputs are raw small integers** times a fixed per-column scale. The simulator
  side (Rust) and the trainer (PyTorch) then feed the first layer bit-identical
  numbers, and a parity test compares the two forward passes.
- **Forced decisions are skipped.** A decision with one legal action is applied and
  never recorded or trained on.
- **Card embedding = W · static card features + per-card delta**, with weight decay
  on the delta only. A rarely seen card borrows from cards that do the same thing.
  It helped most with little data. The exported network folds it back into a plain
  table.
- **Version the encoder and bind it into the weight file.** Weights from one encoder
  version are refused by another even when the shapes match.

Features, briefly. Object: owner, zone, power/toughness/damage, tapped, summoning
sick, counters, combat state, mana value, type bits, 32 keyword bits, and stack-item
details. Global: turn, step, whose turn, both players' life/hand/library/graveyard
counts, what kind of question is being asked, stack size. All of it is what the
seat can legally see.

## Training recipe

The split is one Rust binary that plays games and writes binary shards, and Python
scripts that read a shard, update the network and write new weights. One iteration
is: play 100 games, take one update, delete the shard.

### Stage 1: clone the teacher (behaviour cloning)

- The search bot plays 100,000 games against itself and every decision is logged.
- Train a fresh network with cross-entropy on the teacher's pick, plus a value
  regression on the game's outcome. 6 epochs, Adam, lr 1e-3 with cosine decay,
  minibatch 2048.
- Result: 0.467 against the teacher (0.5 would be an even match).
- The clone improved about +0.03 per doubling of data, so data, not the network,
  was the limit.

### Stage 2: one DAgger round

- The clone plays 100,000 games and the teacher labels what it would have done in
  each position the clone reached. Train a fresh network on all games so far.
- Result: 0.483. Later rounds gained about 0.01 each, so we stop at one.

### Stage 3: PPO self-play

Two runs from the same clone, with different seeds.

| Setting | Value |
|---|---|
| Reward | terminal win/loss only, no shaping |
| Advantage | GAE, gamma 1, lambda 0.98, per game and seat |
| PPO | clip 0.2, 2 epochs, minibatch 2048, value coef 0.5, entropy coef 0.01, grad-norm clip 1.0 |
| Learning rate | adaptive toward KL 0.01 per update (x1.5 or /1.5), capped at 3e-4 |
| Games per update | 100 |
| KL anchor | loss adds 0.1 x KL(policy ‖ reference); the reference starts as the clone and is replaced by the current network every 25 updates |
| Opponents | up to 30% of games against the fixed search bot, 40% of the rest against one of the last 12 snapshots, otherwise the network against itself |
| Snapshots | every 25 updates |
| Length | 15M recorded decisions per seed was enough; 22.5M added nothing |

What mattered, by measured effect:

- **The refreshed KL anchor was the largest single gain** (0.585 head to head against
  the same recipe with a fixed anchor). It is the "magnet" from NashPG: stay close
  to a recent version of yourself, and move the magnet periodically. Refresh
  intervals from 5 to 100 updates gave no improvement over 25.
- **Fixed opponents stay in the mix for the whole run.** We weight each by how hard it
  still is, w = min(1, 4(1 - p)^2) for learner score p, with a floor of 0.2 once
  beaten. In the one run that removed beaten opponents, the score against them
  fell 0.03.
- **A wider pool of training decks** gave about +0.01-0.02 on held-out decks.
- **No effect:** auxiliary heads predicting the opponent's hand and next action, more
  games per update, a larger share of games against the search bot. Doubling the
  learning-rate cap was worse.

### Stage 4: average the weights

- **SWA:** average each run's last four snapshots.
- **Soup:** average the two seeds' SWAs, element by element. Both runs started from
  the same clone, which is what makes this valid. Two networks from independent
  initialisations cannot be averaged.
- The soup scored 0.02-0.05 above either seed alone at every checkpoint. It costs a
  few lines of numpy.

### Stopping rule

Every 2.5M decisions per seed, score the soup against the search bot. Stop once four
checkpoints in a row fail to beat the best earlier score by 0.01. Fix this rule
before training starts, so the stopping point isn't picked by hand.

## Evaluation

- **Mirrored deals.** Each seed is played twice with the seats swapped, so card luck
  cancels. Use the paired standard error.
- **Held-out decks.** Scores come from 64 decks never used in training.
- **1,000 mirrored deals per report**, two seeds pooled, gives a standard error of
  about 0.006. Scores closer than about 0.01 are a tie.
- **Seed noise between training runs is about 0.02.** One seed per arm cannot detect
  a smaller effect; we used two seeds per arm and compared arms head to head.
- **Re-score the winner on fresh seeds.** Picking the best of several checkpoints
  biases its score upward.

## Results

Score is the share of games won; 0.5 is even.

| Stage | vs the search bot (Deep v20) |
|---|---|
| Clone | 0.467 |
| + one DAgger round | 0.483 |
| PPO, single seed, plateau | 0.66-0.68 |
| PPO, soup of two seeds, best checkpoint | 0.701 ± 0.006 |
| Same network, fresh evaluation seeds | 0.685 ± 0.006 |

The fresh-seed 0.685 is the fair number; 0.701 was the best of nine checkpoints.

Robustness checks, still running as of 2026-11-09:

- Against bots it never trained with: 0.698 and 0.720 against two older versions of
  the search bot, 0.810 against a bot built to race.
- An exploiter trained only to beat the frozen MagicLP stood at 0.50 after 7.5M
  decisions. No cheap exploit has turned up so far.

Not shown: strength against humans, and any card set other than the one it trained
on. Each new card set needs a new card vocabulary and retraining.

## Failure modes we hit

- **A final minibatch of one decision** has an undefined advantage standard deviation
  and produced NaN. Drop minibatches smaller than two.
- **A sharp cloned policy overflows the PPO ratio.** Clamp log(pi/pi_old) to ±20 before
  the exp, and skip any step whose loss or gradient is not finite.
- **Rare simulator bugs surface after millions of games.** A game the engine rejects
  must be set aside and the batch replayed, not crash a 12-hour run.
- **Health alarms, each against the run's own early baseline:** advantage spread
  collapsing, value explained-variance saturating near 1.0, and policy entropy
  staying high or low for 25 updates. Log them; don't auto-stop on them.
- **An evaluation that plays zero games can still exit 0.** Check the game count in
  every report.

## Porting checklist

1. Write the seat view and legal-action list; make the encoder read only those.
2. Encode objects, globals and actions as integer columns with fixed scales. Give
   actions references to objects.
3. Implement the forward pass twice (simulator language and PyTorch) and test parity.
4. Add three actor modes: self-play (records policy data), imitate (records a
   teacher's picks, optionally in the student's positions) and paired evaluation.
5. Clone the best bot you have. Check it against a random bot and with simple probes
   (does it play a land when it can?).
6. Run PPO from the clone with a refreshed KL anchor, a snapshot pool and the fixed
   bots as permanent opponents. Two seeds.
7. Average snapshots within a run, then across seeds. Score the average.
8. Stop by a rule fixed in advance. Re-score the result on fresh seeds.

Hardware: the network trains on a CPU; a GPU only speeds up the update. Our final
run (the last of the cloning plus all the PPO) took about 12.5 hours on a 16-core
desktop using 12 threads and one GPU. The search teacher was the slow part of
cloning, at about 12 games per second.

## References

- Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
- Ross et al., "A Reduction of Imitation Learning and Structured Prediction to
  No-Regret Online Learning" (DAgger, 2011).
- Izmailov et al., "Averaging Weights Leads to Wider Optima and Better
  Generalization" (SWA, 2018).
- Wortsman et al., "Model Soups" (2022).
- Vinyals et al., "Grandmaster level in StarCraft II" (league and prioritized
  fictitious self-play, 2019).
