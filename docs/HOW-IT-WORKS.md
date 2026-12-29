# How MagicLP works

> **Claudeslop disclaimer.** Claude (an AI model) wrote this page, like most of the prose in this
> repository, and it hasn't been checked line by line. It was written from the code on
> 2026-12-01, and each section names the files it describes. Where this page and the code
> disagree, the code is right. Numbers quoted here come from the linked result notes; check
> them there before repeating them.

This page explains the whole system in pictures, from one game decision up to the training
runs. Each box in a diagram is a real thing you can open: a file, a binary or a machine.
Arrows show where data goes.

1. [The whole system on one page](#1-the-whole-system-on-one-page)
2. [One game, one decision](#2-one-game-one-decision)
3. [What the network sees](#3-what-the-network-sees)
4. [The network](#4-the-network)
5. [How it was trained](#5-how-it-was-trained)
6. [Which machine does what](#6-which-machine-does-what)
7. [How a result is measured](#7-how-a-result-is-measured)
8. [Search on top of the net (E29, E30)](#8-search-on-top-of-the-net-e29-e30)
9. [Playing inside XMage and Forge](#9-playing-inside-xmage-and-forge)
10. [What this repository doesn't contain](#10-what-this-repository-doesnt-contain)
11. [Glossary](#11-glossary)

---

## 1. The whole system on one page

```
 DeckLogic (private repo)                     this repo
 ┌───────────────────────────┐   ┌──────────────────────────────────────────────────────────┐
 │ decklogic-sim             │   │  src-tauri/sim/examples/mlp_actor/   (Rust binary)       │
 │  - MTG rules engine       │◄──┤   main.rs   plays games: selfplay | imitate | eval |     │
 │  - card pack sim_FRA.json │   │             searchplay                                   │
 │  - "Deep", a search bot   │   │   encode.rs one decision -> integer rows                 │
 │    (the teacher / judge)  │   │   net.rs    forward pass of the weights file             │
 └───────────────────────────┘   │   search.rs msearch (optional lookahead)                 │
       pinned by git rev in      │                        │ writes                          │
       Cargo.toml                │                        ▼                                 │
                                 │              shard file  (<out>.bin, one block per game) │
                                 │                        │ read by                         │
                                 │                        ▼                                 │
                                 │  ml/mlp_selfplay/      (Python, torch)                   │
                                 │   shard.py  bytes -> arrays                              │
                                 │   net.py    same network as net.rs                       │
                                 │   bc.py     cloning   learn.py  one PPO update           │
                                 │   train.py  the loop: play, learn, snapshot              │
                                 │   average.py  SWA + soups                                │
                                 │                        │ writes                          │
                                 │                        ▼                                 │
                                 │              weights file  magiclp-N.bin  (MLPW3)        │
                                 │                        │                                 │
                                 │       loaded again by mlp_actor  ───────────────► (loop) │
                                 └──────────────────────────────────────────────────────────┘
```

Training is a loop between two programs that share only two file formats:

- **mlp_actor** (Rust) plays games. It writes every decision the network made to a **shard**.
- **The Python learner** reads the shard, updates the network, and writes a new **weights
  file**.

The two languages compute the same network. `check_actor.py` checks that they produce the
same numbers on the same positions.

---

## 2. One game, one decision

The loop is `play()` in `main.rs`. The engine is a state machine: the actor asks it what
happens next, and it answers either "game over" or "seat S must choose one of these
actions".

```
              ┌──────────────────────────────┐
              │ Game (decklogic-sim)         │
              │  game.next_decision()        │
              └──────────────┬───────────────┘
                             │
             ┌───────────────┴────────────────┐
             ▼                                ▼
      Decision::Over(outcome)        Decision::Choose(ActionSet)
      win / draw / capped             seat S, question Q, legal actions [a0..an]
             │                                │
             ▼                       ┌────────┴──────────┐
        score the game               │ only one action?  │── yes ──► apply it, record nothing
                                     └────────┬──────────┘           ("forced")
                                              │ no
                                              ▼
                       view  = game.policy_value_view(S)   only what S may see
                       enc   = encode(view, actions)       integer rows (section 3)
                       out   = net.forward(enc)            value + one logit per action
                       pick  = argmax(logits)               (eval)
                             or sample(softmax(logits))     (selfplay)
                             or search::decide(...)         (msearch, section 8)
                                              │
                                              ▼
                       record (enc, pick, logp, value) in the shard   (selfplay only)
                       game.apply(actions[pick])  ──► back to next_decision()
```

Things worth knowing:

- **There is no fixed action space.** The engine offers a list of legal actions, and the
  network gives each one a score. The list can be any length, and an illegal action is never
  offered, so the network can't pick one.
- **The view can't leak.** `policy_value_view` returns a `SeatView`, a type that has no field
  for hidden zones. So the encoder can't read the opponent's hand by accident.
- **Seats can hold different players.** A seat is `Mlp` (the net), `Other` (any engine bot,
  such as Deep), `Dagger` (the net plays while a teacher labels each position) or `Search`
  (the net plus msearch). Selfplay, imitate, eval and searchplay differ only in who sits
  where and what gets recorded.
- **Speed:** one decision (engine, encode and forward pass) takes under 0.1 ms on one core.
  In E29's games each seat made about 140 real (unforced) choices per game.

---

## 3. What the network sees

`encode.rs` (encoding `mlp-enc-v3`) turns one decision into three tables of small integers.
The network multiplies each column by a fixed scale (`OBJ_SCALE`, `GLOBAL_SCALE`,
`ARG_SCALE`). Rust and Python therefore feed the first layer exactly the same numbers.

```
 one decision
 ├── globals: 1 row × 66 columns
 │     turn, step, whose turn, the question being asked (24 kinds),
 │     both players' life / hand size / library size / graveyard size, stack size, ...
 │
 ├── objects: 1 row per visible object × (card id + 76 columns)
 │     every card the seat can see: its hand, both battlefields, graveyards, exile, the stack
 │     card id                 -> looked up in the card embedding (307 FRA cards)
 │     group (0..7)            zone × owner, used for pooling
 │     76 features             mine?, zone, power, toughness, damage, tapped, summoning sick,
 │                             counters, attacking/blocking, mana value, creature/land,
 │                             32 keyword bits, stack-item kind and targets, ...
 │
 └── actions: 1 row per legal action
       kind (47 kinds)         pass, play land, cast, activate, attack, block, target, ...
       refs (up to 6)          pointers into the object rows, each tagged SOURCE or TARGET
       args (20 columns)       X value, mode, kicked, ...
       card                    a card id, if the action names one
```

An example (made-up cards) of a declare-attackers decision with three offered actions:

```
 objects                                   actions
 ┌────┬───────────────────┬───────┐        ┌──────────────┬────────────────────────┐
 │ #0 │ Bear (mine, bf)   │ 2/2   │◄───────┤ attack       │ refs: [#0 SOURCE]      │
 │ #1 │ Ogre (mine, bf)   │ 3/3   │◄───┐   ├──────────────┼────────────────────────┤
 │ #2 │ Wall (opp, bf)    │ 0/4   │    └───┤ attack       │ refs: [#1 SOURCE]      │
 │ #3 │ Shock (mine,hand) │       │        ├──────────────┼────────────────────────┤
 └────┴───────────────────┴───────┘        │ done attack  │ refs: []               │
                                           └──────────────┴────────────────────────┘
```

The two "attack" rows differ only in which object they point at. That is how the network
tells "attack with the Bear" from "attack with the Ogre".

---

## 4. The network

These are the shapes of `magiclp-6.bin`, read from the file: 1,761,986 parameters in all.
The same code with smaller defaults is `net.py`, and its Rust twin is `net.rs`.

```
 OBJECT ENCODER (shared by every object)
   card id ──► emb [307 × 64] ─┐
   76 features × scale ────────┴─► concat (140) ─► obj1 140→128 ─► relu ─► obj2 128→128 ─► relu
                                                                                     = h_o (128)
 POOLING (no attention)
   for each of 8 groups (zone × owner):  sum of h_o (128)  and  max of h_o (128)
   ─► 8 × 2 × 128 = 2048 numbers

 TRUNK
   [2048 pooled | 66 globals × scale] = 2114 ─► tr1 2114→512 ─► relu ─► tr2 512→512 ─► relu
                                                                                     = h (512)
 VALUE HEAD
   h ─► v1 512→256 ─► relu ─► v2 256→1 ─► sigmoid  = P(this seat wins)

 POLICY HEAD (once per offered action)
   z =  a_h(h)                         512→256   what the position says
      + a_kind[kind]                   47×256    what kind of action it is
      + a_src( Σ h_o of SOURCE refs )  128→256   which of my objects it uses
      + a_tgt( Σ h_o of TARGET refs )  128→256   what it points at
      + a_args(20 args × scale)        20→256    X, mode, kicker, ...
      + a_card(emb[card])              64→256    the card it names, if any
   logit = a_out( relu(z) )            256→1

   policy = softmax over the offered actions' logits
```

The order to draw it in:

1. Each object becomes a 128-number vector.
2. The objects are summarised per group by sum and max.
3. The summary plus the globals becomes the 512-number position vector `h`.
4. `h` predicts who wins.
5. `h`, plus the vectors of the objects an action points at, scores that action.

Attention over the objects was tried in E6 and gave nothing at this scale. Neither did
growing the net deeper and wider in E27.

---

## 5. How it was trained

### The history, as a pipeline

```
 Deep (search bot in DeckLogic)
   │  plays 100k games vs itself; every decision logged      mlp_actor imitate
   ▼
 Clone ── bc.py: cross-entropy on Deep's pick + value regression on the result
   │      scores 0.467 vs Deep
   ▼
 DAgger round ── the clone plays, Deep labels the positions it reached   imitate --student
   │      0.483 vs Deep
   ▼
 PPO self-play, two seeds (31, 47) from the same start                   train.py
   │      the loop in the next diagram, for millions of decisions
   ▼
 SWA: average each seed's last 4 snapshots   ─┐
 Soup: average the two seeds' SWAs  ◄─────────┘                          average.py
   │
   ▼
 MagicLP-1 (E11, 2026-11-09)                0.685 vs Deep v20 on fresh seeds
   │
   │  each later MagicLP-N = the previous one, trained further with the same loop
   │  (soups at "marks"), promoted only if it beats the previous one on fresh seeds
   ▼
 MagicLP-2 … MagicLP-6 (E13 … E28)          MagicLP-6: 0.729 vs Deep v26 (0.680 vs v67)
```

MagicLP-7 is one more step of the same loop (E36). MagicLP-8 is a different kind of step (E46, E50 to E53): it goes on
from MagicLP-7 with a card table computed from each card's features instead of learned card by card, and
`train_multi.py` trains it on six sets at once. One network serves all six; only the card table differs, so it is
published as one weights file per set. It comes from one training run: the average of its last four snapshots.

MagicLP-9 goes on from MagicLP-8 on 14 sets (E55 to E59). Averaging returned as part of training: in E58 and E59, three
runs train side by side and are averaged every hour, and all three go on from the average. MagicLP-9 is the average of
three nets trained that way at different learning rates.

### One PPO iteration

`train.py` repeats this loop, one iteration at a time:

```
          ┌──────────────────────────────────────────────────────────────────┐
          │                                                                  │
          ▼                                                                  │
 ┌──────────────────────┐   100 games   ┌───────────┐  one update  ┌─────────┴────────┐
 │ mlp_actor selfplay   │──────────────►│ shard.bin │─────────────►│ learn.py (PPO)   │
 │  learner net in one  │               └───────────┘  then delete │  new weights.bin │
 │  or both seats       │                                          └─────────┬────────┘
 │  opponent seat:      │                                                    │
 │   - itself           │                         every 25 updates:          │
 │   - a past snapshot ◄┼──────────────────────── snapshot joins the pool ◄──┤
 │   - a fixed partner  │                         KL reference := current ◄──┘
 │     (Deep, frozen    │
 │      nets)           │
 └──────────────────────┘
```

- **Reward:** only win (1), draw (0.5) or loss (0) at the end of the game. Advantages use
  GAE with gamma 1. The lambda is 0.98 in the original recipe and 0.9 from E21 on.
- **The loss** is the PPO clipped surrogate, plus 0.5 × value error, minus an entropy bonus,
  plus η·KL(π ‖ reference). The reference is replaced by the current net every 25
  updates (the "magnet"). This was the largest single gain.
- **Fixed partners** (Deep, frozen nets) stay in the opponent mix for the whole run. Each is
  weighted by how hard it still is: w = min(1, 4(1−p)²), with a floor once beaten.
- **Learning rate:** adaptive toward a KL of 0.01 per update, capped (1e-4 from E21 on).

The details, with measured effects, are in
[GIST.md](research/magiclp-e11-2026-11-09/GIST.md).

### A "mark" and a promotion

Later runs (`retrain.py`, `train_arms.py`) train both seeds for a fixed number of
**marks** of 250 updates each. At each mark, the soup L_k is scored against the current
MagicLP (the **incumbent**). After the last mark, the best soup gets one **verdict** on
seeds never used before. It is promoted to `magiclp-(N+1).bin` only if it beats the
incumbent by more than 2 standard errors pooled over the two seeds, and scores above 0.5 on
each seed. E28 replayed E27's verdict on fresh seeds before MagicLP-6 was promoted.

---

## 6. Which machine does what

```
 your laptop (WSL)                                    the box (Linux, 16 cores)
 ┌─────────────────────────────────────┐   ssh via    ┌──────────────────────────────────────┐
 │ ~/MagicLP (this repo)               │ mss_proxy.py │ ~/work/runs/                         │
 │                                     │─────────────►│  kits/<sim>-<commit>/  actor, decks  │
 │ engine_cycle.py                     │              │  magiclp/magiclp-N.bin  incumbents   │
 │   bump    pin a newer DeckLogic,    │              │  eNN/  one folder per experiment     │
 │           port the actor (3-way     │              │                                      │
 │           merge), check parity      │   ship       │  retrain.py / train_arms.py /        │
 │   kit     build actor+pack+decks ───┼─────────────►│  confirm.py  read plans/eNN.json     │
 │   plan    write plans/eNN.json      │   launch     │   -> train.py loops, soups, evals    │
 │   ship / launch / status / stop     │─────────────►│   -> RESULT.md, summary.json         │
 │   fetch   copy RESULT.md back  ◄────┼──────────────│                                      │
 │   promote best soup -> magiclp-N+1  │   fetch      │                                      │
 └─────────────────────────────────────┘              └──────────────────────────────────────┘
```

- **A kit** is a folder with the actor binary, the card pack and the deck lists, all built
  from one simulator commit. It has a fingerprint: the hash of a small fixed-seed shard.
  Two machines with the same fingerprint play identical games.
- **A plan** (`ml/mlp_selfplay/remote/plans/eNN.json`) is the whole experiment as data: the
  driver, the incumbent's path and sha256, the opponents, the seeds and the verdict rule.
  The driver code stays the same from one experiment to the next.
- **Seeds** come from a ledger (`seeds.py`), so a verdict never reuses seeds that were used
  to choose the candidate.
- The older Windows GPU box (`*.ps1`, E1–E10) is history. Current runs are CPU only on the
  Linux box.

---

## 7. How a result is measured

```
 one "pair" = one seed, played twice with the seats swapped

     seed s, deck X vs deck Y      A plays X, B plays Y   ─► A scores 1 / 0.5 / 0
     same seed, same decks         B plays X, A plays Y   ─► A scores 1 / 0.5 / 0
                                                             pair score = mean of the two

 a match = P pairs over the 64 held-out decks (heldout-64, never trained on)
 score   = mean of the pair scores
 SE      = standard deviation of the pair scores / sqrt(P)
 A vs A' on the same seed = "paired": subtract pair by pair, which cancels the deal's luck
```

- **0.5 is even.** 1,000 pairs gives an SE of about 0.006, and 4,000 pairs about 0.003.
- **Paired comparisons** (E29, E30): two players face the same opponent on the same seed, so
  their games pair up one by one. The difference has a smaller SE than either score.
- **Engine version matters.** A score is comparable only with scores from the same simulator
  version (`sim-engine-v460` since E44). Deep gets a new version (v20, v21, v26, v67, v100) along
  with the engine; from E44 on, v67 is still the yardstick, played by name. On v431, MagicLP-6 scores 0.680 against Deep v67 and still 0.726 against Deep v26 (E35).
- **Knowledge** (`format-pool-v1`): what a bot may assume about cards it can't see, namely
  that they come from the format's card pool. The net itself doesn't use it. Deep and the
  world sampler in msearch do.

---

## 8. Search on top of the net (E29, E30)

`search.rs`. The side is spelled `msearch:K:W:H:Z:G:<weights>`, for example
`msearch:6:8:16:1:0.99:magiclp-6.bin` (the recommended setting, below).

```
 decision with n legal actions
          │
          ▼
 net.forward ─► probs = softmax(logits)
          │
          ▼
 ┌─────────────────────────┐
 │ top prob ≥ G (0.9)?     │── yes ──► play the net's argmax        (~85% of decisions)
 └───────────┬─────────────┘
             │ no: the net is unsure
             ▼
 candidates = the net's top K actions (c0 = argmax, c1, c2, c3)
             │
             ▼
 mask the game to what this seat knows (SeatGame::mask_knowing)
             │
             ▼
 for w in 1..W:    sample a world w: a guess at the hidden cards
                   (the opponent's hand, both libraries) consistent with the view
   for c in candidates:
       copy the game into world w ─► apply c ─► the net plays BOTH seats greedily
       for H more decisions ─► read the net's value (or the result, if the game ended)
       ─► values[w][c]
             │
             ▼
           c0     c1     c2     c3
   w1    0.61   0.70   0.40   0.58        lead of c over c0, world by world:
   w2    0.55   0.66   0.38   0.51           d[w] = values[w][c] − values[w][c0]
   ...                                     lead = mean(d), SE = sd(d) / sqrt(W)
   w16   0.72   0.75   0.52   0.69
             │
             ▼
 best = the candidate with the biggest lead
 play best only if lead > 0 and lead ≥ Z × SE, else play c0 (the net's own pick)
```

The cost is K × W rollouts per searched decision (64 at 4:16), each up to H net calls. That
is about 10 s of search per game on one core at 4:16:16:2:0.9 (5 s at the recommended
6:8:16:1:0.99), against well under a second without search.

**What it bought** ([E29](research/magiclp-e29-2026-11-30/RESULT.md),
[E30](research/magiclp-e30-2026-12-01/RESULT.md)), against the raw net on the same 200 pairs:

| setting | score | what changed |
|---|---|---|
| 4:16:16:2:0.9 | 0.613 | E29's main setting |
| 4:16:16:1:0.9 | 0.637 | switch at 1 SE instead of 2 |
| 4:16:16:1:0.95 | 0.659 | also search when the net is below 95% sure |
| 4:32:16:2:0.9 | 0.655 | twice the worlds |
| 4:32:16:1:0.95 | 0.674 | z=1, the wider gate and twice the worlds (best of six settings tried; 0.659 on 400 fresh pairs, where 4:16:16:2:0.9 scored 0.616) |
| 4:16:16:2:0.9, true hands | 0.666 | cheating: the worlds use the opponent's real hand (E30) |

Against Deep v26, E29's setting scores 0.788 where the raw net scores 0.721 on the same
deals. On 400 fresh pairs, 4:32:16:1:0.95 scores 0.818, E29's setting 0.799 and the raw net
0.741.

**The recommended setting is 6:8:16:1:0.99** ([E32](research/magiclp-e32-2026-12-02/RESULT.md)):
six candidates, eight worlds, search whenever the net is below 99% sure. On the same 400
pairs it scores 0.654 against the raw net and 0.825 against Deep v26, level with
4:32:16:1:0.95 (0.659 and 0.818), for about a quarter of the search time (5.0 s a game
against 19.3 s). Fewer worlds on more decisions and more candidates beat more worlds on
fewer decisions.

**Expert iteration:** E29 trained the net to imitate its own search's choices (`distill.py`,
mode `searchplay`). It didn't work, the same failure DeepStruggle saw.

**Search inside the training loop:** E33 (`train.py --teach`) let half the learner's seats
run `6:8:16:1:0.99` during self-play while still playing their own sampled move, and added
a loss pulling the policy towards the search's reweighting of it on those decisions. After
one mark it scored 0.474 against the same recipe without search. The net can't tell which
alternative the search will prefer, so it learned the average: less weight on its own first
choice. Its entropy rose from 0.27 to 0.42
([E33](research/magiclp-e33-2026-12-03/RESULT.md)).

**A belief over the opponent's hand:** E34 (`msearch-belief:R:K:W:H:Z:G:<belief>:<net>`) added a
small head on the frozen trunk (`belief.py`, `belief.rs`). It scores a sampled opponent hand
against the seat's own observation. Search draws R·W honest worlds and keeps the W that the
belief favours. The head picks the true hand out of 16 a third of the time, also on unseen
decks, but what it learns is the land count. At R=4 it scored −0.002 ± 0.007 against honest
worlds on the same deals, where the true hand is worth +0.048. Format-pool draws almost never
hold the opponent's real spells: even the best of 15 holds 16% of them. So any gain would have
to come from drawing better worlds, not from reweighting these
([E34](research/magiclp-e34-2026-12-03/RESULT.md)).

---

## 9. Playing inside XMage and Forge

Code: `ml/xmage_spike/`. The net doesn't run inside
the other engine. The engine asks a small Python server for each decision over a local TCP
socket.

```
 ┌───────────────── XMage server or Forge (Java) ─────────────────┐
 │  game loop                                                     │
 │   └─ MagicLP's seat                                            │
 │       XMage: MagicLPPlayer (patches in ml/xmage_spike/xmage/)  │
 │       Forge: PlayerControllerMagicLP (ml/xmage_spike/forge/)   │
 │                                                                │
 │   everything else (payment, X, modes, targets):                │
 │     the engine's own AI answers it                             │
 │   priority, attack, block, mulligan ─────┐                     │
 └──────────────────────────────────────────┼─────────────────────┘
                                            │ one JSON line: {state, question, rows}
                                            ▼
                      ┌──────────────────────────────────────────┐
                      │ decide_server.py   (python, numpy)       │
                      │  encode.py   rebuilds mlp-enc-v3 rows    │
                      │              from the engine's state     │
                      │  mlpnet.py   numpy forward of the        │
                      │              unchanged magiclp-N.bin     │
                      └─────────────────────┬────────────────────┘
                                            │ {"pick": k, "value": v, "logits": [...]}
                                            ▼
                                    the seat plays row k
                                    (a choice it can't carry out falls back to the AI)
```

- The engines report less than DeckLogic does, so columns they don't report stay 0. The
  net plays a little blind there, and still wins.
- **Forge search** (`run_forge.py --search K:W:Z:G`): at the net's own main-phase plays, the
  seat copies the game W times with the hidden cards re-dealt (`GameSimulator`). In each
  copy it applies one of the net's top K plays and lets Forge's AI play on through the
  opponent's next turn. It then asks the server for the value only (`value_only`). The
  switch rule is the same paired z rule as msearch. Score: 0.740 against Forge's AI,
  against 0.690 for the raw net.

---

## 10. What this repository doesn't contain

- **The rules engine and Deep.** Both live in DeckLogic (private), pinned in `Cargo.toml`.
  This page treats Deep as a black box: a bot that searches, plays well and gets a new
  version with each engine. How it searches is not described here.
- **Trained weights.** `magiclp-N.bin` lives on the box (`~/work/runs/magiclp/`) and in a
  local `runs/magiclp/`, each with a `.json` receipt.
- **XMage and Forge checkouts.** They live in `~/xmage-up` (the fork's branch
  magiclp-bench) and `~/forge-up` (uncommitted). The repo has only the patches and the
  MagicLP-side files.

---

## 11. Glossary

| word | meaning |
|---|---|
| **Deep** | DeckLogic's search bot. It was the teacher for cloning, and it is the yardstick (Deep v67 now). |
| **incumbent** | the current best MagicLP (`magiclp-N.bin`), which a candidate must beat |
| **shard** | one batch of recorded decisions, written by the actor and read by `shard.py` |
| **snapshot / pool** | a copy of the learner every 25 updates; past snapshots are opponents |
| **gauntlet / partner** | fixed opponents kept in training the whole run (Deep, frozen nets) |
| **SWA** | the average of one run's last 4 snapshots |
| **soup** | the average of the two seeds' SWAs. This works only because both seeds started from the same weights |
| **mark** | 250 updates; one soup and one tracking score per mark |
| **L_k** | the soup at mark k |
| **verdict** | the one deciding match on fresh seeds; above 0.5 by more than 2 SE, and above 0.5 on both seeds |
| **pair** | one seed played twice with seats swapped |
| **heldout-64** | the 64 test decks, never used in training |
| **pool-all** | the training decks |
| **kit** | actor, pack and decks built from one simulator commit, with a fingerprint |
| **plan** | `plans/eNN.json`: one experiment as data |
| **forced decision** | only one legal action; applied, never recorded |
| **msearch** | the decision-time search in section 8 |
| **world** | one guess at all the hidden cards, used by search |
