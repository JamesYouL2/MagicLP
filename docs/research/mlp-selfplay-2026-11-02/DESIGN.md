# A standalone MLP bot trained by self-play: what to take, what to skip

2026-11-02. Research only: nothing here is seated, and nothing goes under
`src-tauri/sim/src/policy/` (the admission tuple hashes those sources).

## Goal

A small, fast policy/value network that plays the whole game, trained from
scratch by self-play (PPO with NashPG's magnet KL), with search added only after
training to improve the raw network. It is judged by paired head-to-head against
`deep-format-v18` on held-out decks, and by nothing offline.

## Why a third attempt can work: what BOT-111 tells us

BOT-111 (parked 2026-09-23, `docs/research/bot111-policy-value/`) was a PPO
policy/value bot on this same sim. It did not fail on the algorithm. It failed
on sample count:

| | BOT-111 overnight (2026-09-14) | Jaxcalibur | DeepStruggle |
|---|---|---|---|
| Network | semantic-graph message passing | 8.5M transformer | 1.34M shallow MLP trunk |
| Decision latency | median p50 243 ms, max 3.1 s | batched on GPU | batched, 10–14k steps/s on a 4090 |
| Training volume | 320 games, 9 updates in 7.2 h | ~100M games in a week | 10⁹–10¹⁰ steps, still climbing |
| Update cost | 18–47 min, mostly re-preparing graphs | seconds | seconds |
| Result | 0–8 against v26 at every checkpoint | #1 on the Showdown ladder | beats every scripted bot |

Its own post-mortem names the same causes: too few independent game outcomes,
opponent batches that alternated between random and v3 and moved the value
target, and GAE credit spread across forced prompts. It also recorded the
classic failure for this game. BOT-11 learned to pass instead of playing lands
while its offline metrics improved.

**So the design rule is throughput first.** The network must cost microseconds
per decision in-process, so the rules engine, not inference, sets the games-per-
hour figure. Every other choice below is subordinate to that.

## What to take from Jaxcalibur

Sources: https://jaxcalibur.github.io/ and the Smogon thread
(https://www.smogon.com/forums/threads/jaxcalibur-a-gen-9-randbats-bot-that-reached-1-on-the-ladder.3787537/).
It is not open source, so this is the published recipe, not code.

| Take | Why |
|---|---|
| **Pure self-play from scratch, no search in the training loop** | Their search adds 100–150 Elo on top. Most of the strength is the raw network. This matches the plan. |
| **Undiscounted 0/1 terminal reward, PPO + GAE** | No reward shaping to get wrong. |
| **Smaller net trained longer beats a bigger one** | Their finding. DeepStruggle found the same independently. |
| **Auxiliary heads: value plus opponent hidden information** | Cheap labels in self-play: the true opponent hand is known to the trainer, never to the actor. They report the opponent-next-action head as "substantially stronger". |
| **Entropy bonus plus a KL-to-uniform floor** | Keeps rare-but-legal actions alive. Here the equivalent is NashPG's magnet KL (below). |
| **Test-time search over sampled worlds, truncated on surprise** | 32 worlds sampled from the network's beliefs, depth 4, pUCT with a regret-matching-like sampler. Opponent search stops after an action the network gave under 65%. Stage 4. |

| Skip | Why |
|---|---|
| Transformer over tokens, mixture of experts | Built to soak up a GPU. On 6 CPU cores we buy games, not parameters. Revisit only if a capacity probe says the MLP is the limit. |
| Pure-JAX vectorized engine | Our engine is Rust and stays the only rules engine (SIM law: no second rules engine). Parallelism comes from worker threads. |
| Mid-network damage-calc injection | Pokémon-specific. The analogue (combat-math features) is a later ablation, not a starting input. |

## What to take from DeepStruggle

`~/deepstruggle` (JamesYouL2/DeepStruggle). Its findings are measured
differences inside one engine, so they transfer as directions, not numbers.

| Take | Source in DeepStruggle |
|---|---|
| **NashPG loss**: PPO clip 0.2 + η·KL(π‖π_ref), η 0.1, π_ref refreshed every 200k learner steps. A slow π_ref loses from scratch. | `ai/training/nash_pg.py`; `research/findings/training/ref_update_freq_open_ablation.md` |
| **Defaults**: γ = 1.0 exactly, λ 0.98, entropy 0.01, value coef 0.5, 4 epochs, lr 3e-4, AdamW wd 1e-4, grad-norm 1.0. Keep Adam state across updates (BOT-111 reset it every update). | `nash_pg.py` lines 340–420 |
| **Shallow trunk.** Zero residual blocks beat four on two seeds and kept gaining after the deep one plateaued. | `findings/training/trunk_depth_and_state.md` |
| **State is lost at the input projections, so give each action its own entity.** Pooling the board into one vector is the bottleneck. The fix is per-entity heads that read the referenced object directly. | `trunk_depth_and_state.md` §2, `findings/training/forward_pass_trace.md` |
| **An opponent pool of past selves.** Pool starvation was a collapse: a pool of one beat its opponent 99.7% and fell to 24% against the anchor. A full league added nothing measurable. | `research/method/detecting_collapse.md`; `training_length_and_evaluation.md` |
| **SWA of late checkpoints**, +50–110 Elo for free. Soups +21–45. | `training_length_and_evaluation.md` |
| **Runs keep climbing long after they look flat** (plateaus at 3.7B, 6.8B, 9.2B steps). Do not stop on a flat window. | same |
| **Health alarms**: `opp_pool_size` logged and growing; `kl_div` ≥ 10× the run's own median. Description only: entropy, clip_frac, adv_std_raw, explained_variance. Entropy inflation was a −330 Elo failure, and explained_variance → 1.0 marked entry into side collapse. **The arbiter is win rate against a frozen opponent.** | `research/method/detecting_collapse.md`, `findings/training/entropy_inflation.md`, `side_collapse.md` |
| **Rollout root as the first search**: the network's top k = 4 moves, each played out in 16 sampled worlds shared across candidates (paired), horizon of a few turns, then the critic. Switch from the network's move only if the paired lead is ≥ 2 SE (`z2`). It cannot make the bot worse by much, and it reuses our paired-statistics habit. | `ai/search/rollout_root.py` |
| **Gumbel root** if the rollout root is too expensive: sequential halving over Gumbel-top-k candidates, which at 16–32 simulations tries moves pUCT would never visit. | `ai/search/gumbel_root.py` |
| **Measurement checklist**: hold out whole games and decks; one snapshot cannot resolve effects below the run's oscillation; temperature is part of the measurement (greedy vs T = 1 is hundreds of Elo); a flag can be printed and not describe the run (check pool size in the metrics). | `research/method/measurement_pitfalls.md` |

| Skip | Why |
|---|---|
| Card self-attention, cross-attention, hyperspherical trunk, the architecture ladder | Its own ladder found the shallow MLP best. Start there. |
| League training | Nothing measurable over a plain pool. |
| C++ engine bindings / nanobind | Our actors run inside Rust; Python only sees finished trajectories. |
| Searching only some decision kinds | Its `which_decisions_to_search.md`: scoping search to card decisions was wrong. Search whatever the network is unsure about. |

## What to keep from BOT-111 and this sim

- **Input is `Game::view(seat) -> SeatView` plus the `ActionSet`, nothing else.**
  `SeatView` cannot carry hidden zones, so the actor is information-safe by its
  signature. Do not use `eval::features::extract`, which reads the full
  `GameSim`. `ActorView` (`view/actor.rs`) adds public stack and target context
  if `SeatView` turns out to be too thin.
- **Sampled worlds are for search and labels, never actor input.** The true
  opponent hand is a training target for an auxiliary head only.
- **Forced decisions** (one offered action) are applied without inference and
  never become rows. BOT-111's KL and clip metrics were diluted by them, and its
  GAE spread credit across them.
- **One fixed opponent mixture inside every batch**, never alternating batches.
- **Policy RNG is separate from the deal RNG**, so games stay reproducible.
- **Report `ActionSet::truncated` and caps** separately from wins and losses.
- **Watch land drops.** A per-game "lands played vs lands available" counter
  catches the BOT-11 failure early.
- **Watch actions taken in response to one's own spell.** Since v202 the caster
  holds priority over its own spell (SIM-287). Doing that was nearly all of
  linear-only's stack loss in the divergence forks
  (`docs/research/deep-leaf-sibling-rollouts-2026-11-02/RESULT.md`). A random-init
  policy will do it constantly, so log its rate per update.

## Minimal architecture (v0)

All f32, a few hundred thousand parameters at most, and a hand-written forward
pass in Rust like `eval/bot110.rs` (no ML runtime dependency).

```
object features (per visible object: card-blind stats + zone + controller
   + tapped/sick/counters + learned per-set card embedding, 16-d)
        │ shared 2-layer MLP, width 32
        ▼
object embeddings e_i ────────────────┐
        │ sum + max pool per group:   │
        │ my battlefield, opp battle- │
        │ field, my hand, stack,      │
        │ graveyards                  │
        ▼                             │
concat with globals (life, turn,      │
phase/step, untapped mana by colour,  │
library/hand counts, question kind)   │
        │ 2-layer trunk, width 128    │
        ▼                             │
state vector h ──► value head (win probability)
        │      └─► (later) aux head: opponent hand composition, training only
        ▼                             │
action logit(a) = MLP([h, action kind one-hot (57), question kind one-hot (24),
                       e_source(a), e_target(a), numeric args])
policy = softmax over the offered actions
```

Scoring each offered action as f(state, action) handles the variable action set
with no flat action space. Reading e_source and e_target directly is
DeepStruggle's per-entity head: the decision about a card sees that card's own
embedding, not just the pooled board. Combat is already sequential
(`AddAttacker` … `DoneAttacking`), which suits this.

### v0 cuts (simplest version worth training)

| Cut | Saves | Cost |
|---|---|---|
| No auxiliary head in v0 (value + policy only) | A label pipeline | Possibly slower learning; add as the first ablation |
| No history, current `SeatView` only | Recurrence, history encoding | What was revealed and then hidden is lost; probe before adding |
| Card features = embedding + dynamic state only (current P/T, tapped, sick, damage, counters, zone, controller, mana value, card type) | Hand-built ability features | None known; the embedding learns what the card does |
| Factorized action head: `W_h·h` computed once per decision, then each action adds its own row lookups (kind, question) and `W_e·[e_src, e_tgt]` | Most per-action compute | None; it is the same function class for the first layer |
| Widths 32 (objects) / 128 (trunk) / 64 (action) | About 6× fewer multiply-adds (~0.2M vs ~1.2M per decision) | Raise only if a capacity probe says so |
| Anchors (`random-v1`, `beginner`) only in evaluation, not in the training mix | One sampling branch | None expected; the pool of past selves is the collapse guard |
| SWA only from stage 3 | Nothing early | None |

Kept on purpose: the per-action object embeddings (the per-entity head),
pooling by zone group, the value head, the pool of past selves, and the KL to
π_ref (about five lines, and η = 0 turns it back into PPO).

The per-set card embedding is the one deliberate choice. A card-blind net
generalizes across sets. An embedding learns a set's cards faster. Start with
both inputs (stats plus embedding). Ablate the embedding once a baseline exists.

## Loop

```
Rust actor binary (examples/, built with rustc against the sim rlib)
  N workers × games against an opponent drawn per game from:
     latest self (~60%) · uniform over last 12 snapshots (~40%)
     (anchors are evaluation-only in v0; see v0 cuts)
  writes rows: state tensors, offered-action tensors, chosen index,
  behaviour log-prob, value, seat, game id, terminal result
        │ binary shard per update
        ▼
Python learner (torch, CPU; ~/decklogic-research venv)
  NashPG update on the shard, Adam state kept, writes weights + metrics
        │ weights.bin
        ▼
actors reload; tier 1 metrics every update; every K updates: snapshot to
  pool and tier 2 probes; tier 3 rating per arm (see Measurement)
```

This is a synchronous on-policy loop, the simplest one that works. It goes
asynchronous only if the learner becomes the bottleneck, which at this model size
it should not.

## Stages and gates

| Stage | Output | Gate to advance |
|---|---|---|
| 0. Budget | Games/s and decisions per game for the ladder bots in self-play on HOB and FRA, 3 workers (done 2026-11-02, table below) | Sets the samples-per-hour figure: the engine runs 45-75k decisions/s, so the network must cost tens of µs per decision |
| 1. Plumbing | Encoder, Rust forward pass, row writer, learner, an eval mode that seats any `PlayerSpec`. Tests: Python and Rust logits agree to 1e-5; the actor only offers chosen actions from the set; same seeds give byte-identical games | A random-init net plays 1,000 games with zero invalid actions, and every tier 1 and tier 2 instrument below reports a value |
| 2. Learns | Training from scratch | No health alarm; tier 2 probes healthy (lands get played); then the tier 3 rating clears `quick-blind-v10` |
| 3. Climbs | Long run with SWA | The tier 3 rating clears `deep-format-v18` on both pods, two training seeds |
| 4. Search | Rollout root `4:16:z2` over `hypothetical::sample_world` on the SWA net | Tier 3 rating against its own raw network clears 2 SE at a stated per-decision latency |

"Clears X" means the paired score against X is above 0.5 by more than 2
paired SE.

## Measurement: DeepStruggle's tiers

Taken from DeepStruggle's `research/method/` (`measurement_tiers.md`,
`detecting_collapse.md`, `running_experiments.md`,
`measurement_pitfalls.md`). Place each probe by its cost, so a probe never
starves the run of signal or halves its throughput.

**Tier 1, every update (under ~1% of the step cost).**

| | Instrument | Use |
|---|---|---|
| Alarm | Opponent pool size not logged, or never above 1 for 100 updates | Pool starvation, DeepStruggle's commonest collapse |
| Alarm | KL to π_ref ≥ 10× the run's own median (with a floor) | KL domination; the pool instruments cannot see it |
| Alarm | Critic `brier_skill` ≤ 0, smoothed (one state per game per turn, the seat's first decision of the turn, scored once the result is known) | The critic is no better than a constant |
| Alarm | Any invalid action or internal error | A plumbing fault, not a learning signal |
| Description | Entropy, clip fraction, advantage std, critic AUC, explained variance, capped-game rate, decisions per game | Says what kind of wrong once an alarm fires; no threshold on these |
| Sanity | Greedy win rate against `random-v1` | Must stay high; never a ranking |

Never alarm on critic quality, explained variance (it rises toward 1.0 as
a policy collapses), seat or play/draw balance, or throughput.

**Tier 2, per snapshot (seconds).** Greedy, on the snapshot's own self-play
games. These are the failures this sim has produced before:

- Land drop taken when a land is in hand and the drop is available (BOT-11
  learned to pass instead).
- Acting in response to one's own spell or ability on the stack (SIM-287; the
  linear-only leaf's whole stack loss in the divergence forks).
- Passing with a castable spell and untapped mana at one's own main phase.
- Capped games: hitting the 4,000-decision cap means a pass loop.

A new probe first reproduces a number the loop already logs.

**Tier 3, per arm (minutes).** The rating.

- **Rate two things:** the block of late snapshots and the SWA of the last
  ~20% of training (one snapshot per 10%). A single snapshot carries the
  run's own oscillation. SWA is an evaluation device; it stays out of
  training.
- **Greedy (argmax) play.** Temperature is part of the measurement: at
  DeepStruggle, T = 1 cost 374 Elo against greedy.
- **A fixed panel of frozen opponents:** `quick-blind-v10` and
  `deep-format-v18`. Add `steady` once at the end, if wanted (0.23 games/s;
  Deep beats it and costs 30× less). Rate against the fixed panel plus any
  new additions, not all pairs.
- **Paired h2h, the leaf-gate protocol:** HOB `hob-pod-32` and FRA
  `fra-curated10` (held out of training), two eval seeds, about 1,000 pairs a
  pod, and paired SE (swept 1, split 0.5, lost both 0). Report on-play and
  on-draw rates as description; the paired score is the verdict.
- **Never rank against `random-v1`, `heuristic-v3` or `beginner`.**
  DeepStruggle's heuristic opponent overrated weaker arms and once reversed a
  sign.
- **Comparing two recipes:** measure the pair directly and against the panel.
  Never compare ratings from separate tournaments.

**Running a run.**

- Budget by trained decisions, never wall clock. A step is a decision the
  policy was asked about; forced decisions (one offered action) are applied
  by the actor and are not steps.
- One training run at a time on this box.
- Two training seeds for any effect claimed; one seed decides nothing small.
- Judge a recipe at its plateau. DeepStruggle runs kept climbing after they
  looked flat.
- Check the instruments that describe the setup (pool size, opponent mix,
  deck split) before explaining a result with learning dynamics.

Fallbacks if stage 2 stalls, one at a time:
1. A behaviour-cloning warm start from `quick`'s chosen actions (not a leaf argmax).
2. Larger batches.
3. More epochs.

Never change the architecture, reward and opponent mix at once.

## Open questions to settle by measurement

- **Samples per hour on this box.** Stage 0 measured the engine (below);
  stage 1 measured the network's cost and the forced share (answered in
  "Stage 1: plumbing" at the end).

### Stage 0: ladder self-play throughput (2026-11-02)

`simcli bot22-h2h`, X against X, seed 81261101, 3 workers, `normal-arena`,
`arena-like-bo1-three-candidate-land-distance-v1`, `format-pool-v1`
(`blind-public-v1` for beginner); HOB `hob-pod-32`, FRA `fra-curated10`.
Games per run: 3,968 HOB and 1,800 FRA for the first three bots, 992 and 360
for beginner and steady.
Outputs: `~/decklogic-research/2026-11-02-throughput/`.

| Bot | HOB games/s | FRA games/s | Decisions/game (HOB / FRA) | Decisions/s | Capped games (HOB / FRA) |
|---|---:|---:|---:|---:|---:|
| `random-v1` | 252 | 227 | 262 / 284 | ~65k | 110 / 77 |
| `heuristic-v3` | 376 | 359 | 199 / 208 | ~75k | 16 / 8 |
| `quick-blind-v10` | 227 | 215 | 200 / 211 | ~45k | 6 / 4 |
| `beginner-blind-v3` | 267 | 259 | 200 / 203 | ~53k | 4 / 2 |
| `steady` (`search-v3:96:48`) | stopped | 0.23 | — / 234 | ~54 | — / 1 |
| `deep-format-v18` (leaf gate) | ~11 | ~7 | | | |

What it means for the design:

- The engine itself is cheap: a no-search bot plays 200-375 games/s. A
  network that costs as much per decision as the engine (~40-60 µs on one
  core) halves that; one costing 1 ms per decision (about 200 decisions a
  game, both seats) cuts it to about 15 games/s on 3 workers, Deep's range. That is why v0 factorizes the action head and keeps widths small.
- At even 20 games/s, self-play makes about 70k games an hour, against
  BOT-111's 320 games in 7.2 h.
- `steady` is about 1,000× slower than `quick` (FRA 360 games took 26 min), so
  evaluation against `steady` and Deep, not training, is the slow part of
  stage 3. Budget those runs separately; HOB steady was stopped after FRA
  answered the question.
- **Is `SeatView` enough?** If v0 plateaus, probe what the trunk holds
  (DeepStruggle's `trunk_state_probe` method) before adding inputs.
- **Deck coverage.** Train on the format pool, and hold out decks for
  evaluation from the start.

## Stage 1: plumbing (2026-11-02)

Code: the Rust actor `src-tauri/sim/examples/mlp_actor/` (`encode.rs`,
`net.rs`, `main.rs`: modes `selfplay`, `eval`, `encoder`) and the Python
learner `ml/mlp_selfplay/` (`shard.py`, `net.py`, `learn.py`, `train.py`,
`check_actor.py`). Encoding `mlp-enc-v1`; weights travel as `MLPW1` files.
Outputs: `~/decklogic-research/2026-11-03-mlp/` (`gate.sh`, `gate.log`,
`check-*`, `gate-*`).

**Tests: all pass on HOB and FRA** (`check_actor.py`, 60 games each, head
weights scaled up so logits and values are O(1)).

| Check | HOB | FRA |
|---|---:|---:|
| max \|value\| error, torch vs Rust | 6.0e-8 | 6.0e-8 |
| max \|logit\| error | 4.2e-7 | 3.0e-7 |
| stored log-prob vs log-softmax | 2.3e-7 | 1.4e-7 |
| game blocks identical, 3 workers vs 1 | yes | yes |
| chosen outside offered set / forced recorded / invalid | 0 / 0 / 0 | 0 / 0 / 0 |

The whole loop is deterministic too: rerunning the HOB gate reproduced every
metric.

**Gate: passed.** A random-init net trained for 10 iterations of 100 games
per format (1,000 self-play games each), snapshot and probe every 5. Zero
invalid actions, zero alarms, and every tier 1 and tier 2 instrument
reported.

| | HOB it 5 | HOB it 10 | FRA it 5 | FRA it 10 |
|---|---:|---:|---:|---:|
| brier skill | 0.09 | 0.13 | 0.12 | 0.31 |
| AUC | 0.75 | 0.71 | 0.72 | 0.83 |
| explained variance | 0.16 | 0.25 | 0.27 | 0.49 |
| entropy (nats) | 1.22 | 1.18 | 1.26 | 1.20 |
| KL(old ‖ new) per update | 2e-4 | 3e-4 | 2e-4 | 6e-4 |
| greedy vs `random-v1` (paired SE) | 0.774 (0.018) | 0.809 (0.018) | 0.911 (0.028) | 0.867 (0.033) |
| land drop taken, per turn | 0.990 | 0.996 | 0.997 | 0.997 |
| acted on own stack item | 1.00 | 1.00 | 1.00 | 1.00 |
| passed with a castable spell | 0.00 | 0.00 | 0.00 | 0.00 |

HOB probes used 200 pairs of `hob-pod-32`. The FRA gate probes ran 45 pairs
(every pair of `fra-curated10` once); `train.py` now strides 200 tasks over
`--pairs 1000`, and the it-10 FRA snapshot re-probed at 200 pairs scores
0.859 ± 0.017. `random-v1` is a sanity floor, never a ranking (see the
measurement protocol).

The tier 2 probes already show the untrained net's shape: greedy argmax
never passes when anything else is offered, so it always responds to its own
stack item (the SIM-287 pathology) and never holds a castable spell. These
are the stage 2 instruments to watch, not stage 1 defects.

**Throughput** (3 workers, mean over the gate's 10 iterations):

| | HOB | FRA |
|---|---:|---:|
| decisions per game (both seats) | 257 | 311 |
| forced share (one offered action) | 0.57 | 0.56 |
| recorded decisions per game | 98 | 124 |
| self-play act time, 100 games | 1.1 s | 1.8 s |
| learner update (2 epochs) | 1.3 s | 1.9 s |
| iteration wall time, with probes | 3.3 s | 3.8 s |

So the actor plays about 90 HOB and 55 FRA games a second with the network
in the loop, a third to a quarter of the engine-only rate in stage 0, and an
iteration is about evenly split between acting and learning. Forced
decisions are well over half of all decisions and are never steps, so the
budget counts about 100-125 trained decisions a game. A shard costs about
2.6 KB per recorded decision (about 300 KB a game) and is deleted after
its update.

**Commands.** `cargo clippy -p decklogic-sim --example mlp_actor` builds the
actor. On this box the actor binary is built by
`~/decklogic-research/2026-11-03-mlp/build.sh` (plain `rustc` against the
release `decklogic-sim` rlib) to avoid a second release build of the crate.
Then:

```bash
PY=~/decklogic-research/2026-11-01-stage01/venv/bin/python   # torch (CPU), numpy
$PY ml/mlp_selfplay/check_actor.py --actor BIN --pack etl/sim/sim_HOB.json.gz --decks TRAIN --work DIR
$PY ml/mlp_selfplay/train.py --actor BIN --pack etl/sim/sim_HOB.json.gz --decks TRAIN \
    --eval-decks hob-pod-32.json --work DIR --iters 10 --games 100 --snapshot-every 5
```

Training decks: HOB `hob-generated-v1` plus `hob-heldout-v1`, FRA
`fra-pod-96`. Evaluation decks, held out: HOB `hob-pod-32`, FRA
`fra-curated10`.

## Stage 2: first runs (2026-11-02)

FRA, training seed 1, 1,500 iterations of 100 games each (about 11M trained
decisions, about 1.1 h per run), snapshot every 20 iterations. Outputs:
`~/decklogic-research/2026-11-03-mlp/runs/` (`stage2.sh`, `verdict.sh`,
`verdict/`).

| Run | Recipe | Late block | vs `quick-blind-v10` (block mean) | Between-snapshot SD | Alarms |
|---|---|---|---:|---:|---|
| `fra-s1` | v0: lr 3e-4 fixed, 2 epochs | snapshots 1220-1500 | 0.344 | 0.014 | none |
| `fra-s1-kl` | lr adapted to KL target 0.01 (cap 3e-3), no early stop | snapshots 820-1200 | 0.371 | 0.012 | one `kl_spike` (it 1218) |

Verdict protocol: greedy, `fra-curated10`, 1,000 pairs, eval seeds 9001 and
9002, `format-pool-v1`; each snapshot's paired SE is about 0.007. Neither
run clears `quick-blind-v10`, so stage 2 is not passed.

- **The fixed learning rate was too small.** v0 moved the policy about 1e-3
  KL per update with a 0.2% clip fraction. The adaptive rate sat at its 3e-3
  cap with KL 0.003-0.016 and 2-8% clipping, reached the baseline's final
  level by iteration 200-400 instead of 1,500, and ended about 0.03 higher.
  One seed each, so the size of that gap is not established.
- **Tier 2 moved as hoped.** Acting on one's own stack item fell from 1.0 to
  0.2-0.4, and passing with a castable spell rose from 0 to 0.1-0.2. Land
  drops stayed above 0.99.
- **Single snapshots oscillate.** The tracker (200 pairs) moved ±0.03 between
  200-iteration blocks, and `fra-s1-kl` slid from 0.36 to 0.33 after its KL
  spike before recovering to 0.37. Rate blocks of snapshots, not the last one.
- **The KL spike** (0.56 in one update, against a median near 0.005) came on
  a batch the acting net already valued badly (Brier skill -0.19, 304
  decisions a game against about 250). `learn.py` now stops an update early
  once a minibatch's exact KL to the acting policy passes 1.5 times the target
  (`--kl-stop`, 0 to disable).

## Stage 2, continued: imitate Deep, then DAgger (2026-11-03 to 2026-11-04)

PPO from scratch did not clear `quick-blind-v10`, so the next runs started from
imitation. `bc.py` trains the net on teacher-labeled shards (the actor's
`imitate` mode). With `--student NET`, the student plays and the teacher labels
every decision it reaches (DAgger). All verdicts use the stage 2 protocol
(greedy, `fra-curated10`, 1,000 pairs, `format-pool-v1`, eval seeds 9001 and
9002, paired SE about 0.008-0.009). Nets train for 6 epochs with card features
(`card_features.py`, embedding = W · features + a decayed per-card delta)
unless stated. Local runs are under `~/decklogic-research/2026-11-03-mlp/`.
Remote runs used a Windows GPU box (`ml/mlp_selfplay/remote/`).

### What came first

- **Card features help only when data is scarce.** For `quick-blind-v10`
  clones, scored against quick on the same deals, they added +0.021 at 2k
  games, +0.049 at 8k and +0.008 ± 0.006 at 40k.
- **PPO from the quick clone reached 0.491 vs quick**, short of the gate. A
  gauntlet that dropped beaten partners scored 0.458 (confounded: that run
  used `--kl-stop 1.5`, the baseline 0). `train.py` now weights partners by
  PFSP instead of dropping them.
- **Actor speed.** The forward pass was 52-56% of self-play time. An
  8-accumulator `dot` in `net.rs` doubled games/s per core (19 to 38), and
  reusing the policy's view in the probes added about 10% more. The engine is
  now about 64% of actor time (about 70 µs a decision), so at the default
  size batched GPU inference could save at most about 20%.
- **A Deep clone clears the stage 2 gate without search.** 40k
  `deep-format-v18` games gave 0.535 / 0.528 vs quick and 0.335 vs Deep
  (holdout agreement with Deep 0.833). The better teacher mattered more than
  RL had.

### E1: clone data scaling (remote)

| Deep games | vs quick (9001 / 9002) | vs Deep (9001) |
|---:|---:|---:|
| 40k | 0.545 / 0.521 | 0.339 |
| 100k | 0.572 / 0.569 | 0.362 |
| 200k | 0.604 / 0.597 | 0.397 |

Each doubling added about +0.03 vs quick and +0.035 vs Deep, with no sign of
flattening by 200k.

### E3: DAgger at matched size (local)

Rounds of 20k student games added to the 40k clone corpus (seeds 11-13):

| Round | Games trained on | vs quick | vs Deep |
|---|---:|---:|---:|
| r1 | 60k | 0.556 / 0.557 | 0.366 |
| r2 | 80k | 0.569 / 0.577 | 0.372 |
| r3 | 100k | 0.597 / 0.591 | 0.396 |

At 100k games DAgger beat the 100k plain clone by +0.025 / +0.022 vs quick and
+0.034 vs Deep, and equaled the 200k clone. At that scale, a DAgger game was
worth about two Deep games.

### E4: DAgger rounds of 100k games from the 200k clone (remote)

Each round's net plays 100k games (seed 20+k) that Deep labels. A fresh net
then trains on every game so far. The score vs Deep is the mean of seeds 9001
and 9002. Driver: `ml/mlp_selfplay/remote/e4.ps1`.

| Round | Games trained on | vs Deep (9001 / 9002) | Mean | vs quick (9001) |
|---|---:|---:|---:|---:|
| r0 (E1 200k clone) | 200k | 0.397 / 0.405 | 0.401 | 0.604 |
| r1 | 300k | 0.419 / 0.405 | 0.412 | 0.618 |
| r2 | 400k | 0.425 / 0.423 | 0.424 | 0.634 |
| r3 | 500k | 0.429 / 0.420 | 0.425 | 0.632 |

Rounds 1 and 2 added about +0.012 each, and round 3 added +0.001: at the
default width, more DAgger data has stopped helping. Even before round 3, the
gain was less than E1's doubling trend predicts for plain Deep data at the same
game counts (about 0.432 at 400k by extrapolation, not measured). E4 stopped
after round 3, as planned. The default net's capacity, not its data, is the
limit (E5 below).

### Architecture sweep on the 200k corpus (remote)

One change at a time from the default net, one training seed each, holdout
shard 399. Driver: `ml/mlp_selfplay/remote/sweep.ps1`.

| Net | Change | Holdout ce | Holdout acc | vs Deep (mean) |
|---|---|---:|---:|---:|
| base (E1 n399) | none | 0.441 | 0.864 | 0.401 |
| `w2` | 2x width (emb 32, obj 64, trunk 256, head 128) | 0.387 | 0.886 | 0.418 |
| `attn1` | one attention block over objects | 0.416 | 0.873 | not playable in the Rust actor |
| `d3` | trunk depth 3 | 0.431 | 0.866 | 0.400 |
| `w4` | 4x width (emb 64, obj 128, trunk 512, head 256) | 0.358 | 0.894 | 0.439 |
| `ep12` | 12 epochs | 0.422 | 0.871 | 0.405 |
| `w2s2`, `attn1w2` | `w2` with training seed 2, attention + 2x width | pending | | |

- **The default net underfits.** Its train-holdout gap is +0.016 ce and
  -0.003 acc. Width moved both holdout loss and score: +0.017 at 2x and
  +0.038 at 4x, against about +0.012 per DAgger round. Depth moved neither.
  Twelve epochs lowered holdout ce (0.441 to 0.422) but not the score
  (0.405 against 0.401): longer training is not the lever width is.
- **4x width still does not overfit.** Its gap grows to +0.026 ce, but its
  holdout loss is the lowest of the sweep.
- **Where the base clone disagrees with Deep** (share of holdout cross
  entropy): Cast 27% (acc 0.78), PlayLand 17% (0.93), Activate 16% (0.63),
  Pass 11%, AddBlock 8% (0.67), Pick 7%.
- One training seed per row. Differences under about 0.01 may be training
  noise, which is not yet measured.

### E5: E4 at 2x width (remote, started 2026-11-04)

Round 3 trains a `w2` net on exactly E4 round 3's data (same holdout and
seed), so E5 r3 against E4 r3 is the width effect at equal data. Rounds 4-8
are DAgger rounds with E5's preceding net as the student (w2 for r4, w4
thereafter). They stop on the
same plateau rule as E4: two rounds in a row without beating the best by
0.01, with the best starting at E4 r2's 0.424. E4 stops after round 3. Driver:
`ml/mlp_selfplay/remote/e5.ps1`.

| Round | vs Deep (9001 / 9002) | Mean | vs quick (9001) |
|---|---:|---:|---:|
| r3 (E4 r3's data, `w2`) | 0.451 / 0.445 | 0.448 | 0.666 |

At equal data, 2x width gives +0.023 vs Deep and +0.034 vs quick over E4 r3,
with holdout ce 0.389 against 0.439. That is a bigger gain than the sweep's
+0.017 on 200k games, so the extra data is worth more to the wider net. After
`w4`'s sweep row beat `w2` by 0.021, E5 trains at 4x width from round 4. Round
4's games still come from the `w2` r3 net.

**Actor cost of width.** On the remote box, 400 self-play games per net, one
worker, beside the running jobs. Engine time swung 2.5x with that load, so the
forward pass per net call is the clean number:

| Net | Forward per call | Forward per game | Games/s vs default (est.) |
|---|---:|---:|---:|
| default | 41 us | 4.3 ms | 1.0x |
| `w2` | 108 us | 11.3 ms | about 0.75x |
| `w4` | 183 us | 19.3 ms | about 0.6x |

The estimate takes the engine at about 17 ms a game (240 decisions at about
70 us). At `w4` the net is over half the actor's time. That hardly matters
for DAgger, where Deep labelling every decision dominates, but self-play RL
pays it in full.

### Status and next

The best net is E5 r3, at 0.448 vs Deep and 0.666 vs quick. Stage 3 needs a
clear win over Deep on both pods with two training seeds. Imitation alone tops
out near 0.5 against its own teacher, so beating Deep will take RL or a
stronger teacher. In order:

1. **E5 at `w4`** (running): DAgger rounds 4-8 until the plateau rule stops
   them.
2. **Noise floor** (running in the sweep): `w2s2` retrains `w2` with a second
   training seed before sweep differences of about 0.01-0.02 are trusted.
   `attn1w2` follows it.
3. **DAgger against plain data.** A 400k plain Deep clone at the E5 width tells
   whether later rounds should be DAgger or plain Deep games.
4. **PPO from the best imitation net**, once E5 levels off. `train.py` now
   takes it: `--init` with a `bc.py` net, `--eta` for the KL pull toward that
   net, `--card-features` (the init's plain table refit by least squares, so
   it starts as the same function), Deep as a PFSP partner, and `--kl-stop 0`.
   It passed a two-iteration CPU smoke test with resume. Self-play throughput
   at `w4` is about 0.6x the default net's (above).
5. **Attention.** Port it to the Rust actor only if `attn1w2` beats `w2` on
   holdout by a clear margin.

### Remote completion and order review (2026-11-05)

The worker logs now supersede the running/pending labels above:

- E5 r4: Deep 0.460 / 0.451, mean about 0.456; quick 0.671.
  E5 r5: Deep 0.451 / 0.460, mean about 0.456; quick 0.667.
  The log ends `PLATEAU after round 5`, `E5 ALL DONE`. An earlier r5
  attempt failed on a NumPy host allocation; a later attempt completed all
  six epochs and verdicts. The stopping rule fired as specified; this does
  not establish that more data can never help.
- The sweep ends `SWEEP ALL DONE`. w2s2 scored 0.427 / 0.445 against Deep
  (mean 0.436), versus the first w2 seed's reported 0.418. This approximately
  0.018 spread is a warning about training variability, not a noise estimate
  from enough seeds. attn1w2 holdout CE is 0.3693 versus w2's approximately
  0.387. Attention still has no Rust verdict; imitation loss alone does not
  establish stronger play.

Recommended order:

1. **Record completed results and verify host resources.** Stop treating
   E5/the sweep as active. Keep one learner at a time; the NumPy failure
   concerns host allocation, and the logs alone do not identify its cause.
2. **Run the prepared 400k plain w4 baseline on two training seeds.**
   `ml/mlp_selfplay/remote/plain.py` shares one fixed corpus between seeds,
   resumes completed stages and preserves failed attempts. This tests whether
   increasing plain teacher data at w4 is promising. It uses the same frozen
   panel and evaluation seeds. Compare both seeds; do not select a winner
   from a small change in one seed. Its 399,500 training games are fewer than
   E5 r4/r5's approximately 600k/700k: **this is not a matched-data estimate
   of DAgger's benefit**. Equal epochs also do not mean equal optimizer steps.
3. **Choose the follow-up from that question.** To claim a DAgger advantage,
   match plain and DAgger data budgets, width, training seeds and held-out
   evaluation deals (e.g. a new 600k plain run against r4, with replicated
   DAgger training too). Match trained-decision counts or disclose their
   difference, since games can contain different numbers of decisions. For
   the goal of beating Deep, PPO from a fixed strong imitation checkpoint is
   the more direct next method experiment once the baseline is understood;
   an indefinite plain-data scaling campaign is not required first.
4. **PPO versus its own starting checkpoint and frozen panel.** Preserve an
   imitation control, use two training seeds and a declared decision budget,
   and judge a block of late snapshots/SWA rather than picking a lucky
   checkpoint. A Deep imitation policy need not be mathematically bounded
   at 0.5 against Deep, but improving teacher agreement is not evidence that
   it will beat its teacher. The stage-3 gate still requires both pods;
   FRA-only results cannot clear it.
5. **Defer attention and search implementation.** The attention loss gain is
   a reason for a later policy ablation, not sufficient evidence to prioritize
   a Rust port ahead of the data/RL comparisons.

**2026-11-05 order update:** the owner chose PPO first. Defer plain-data scaling.
`remote/ppo.py` prepares a bounded E5 r4 warm-start pilot: 20 updates of 100
games, training seed 31, CUDA, eta 0.1 toward the frozen r4 policy, Deep in the
partner mixture, KL target 0.01. Freeze the learner source beside the run because
the worker's older learner lacks the anchor/card-feature implementation. Save
the unchanged r4 control and compare both against Deep/quick on identical deals,
plus PPO against r4, on two fresh evaluation seeds. This single-training-seed,
FRA-only pilot tests health and direction; it does not establish improvement or
clear the two-pod gate. Record actual trained decisions before a larger
two-training-seed comparison. See `remote/README.md` for paths and resumption.

The first pilot was launched on the Windows worker at
`C:\Users\simwork\work\ppo-e5r4-pilot` and completed all 20 learner updates:
2,000 training games, 153,252 recorded decisions, zero invalid actions and zero
skipped optimizer steps. The final update's KL was 0.0026 and the 200-pair
quick tracker read 0.662 ± 0.021 (paired SE). These are health observations;
the fixed-control comparison is recorded separately under the run's `verdict/`.

The completed final panel (500 paired deals per evaluation seed, seeds
710000000 / 720000000, same deals for the two policies) read:

| Policy | vs Deep | vs quick | vs unchanged r4 |
|---|---|---|---|
| Unchanged r4 | .4700 / .4545 | .6755 / .6410 | — |
| PPO update 20 | .4900 / .4650 | .7080 / .6760 | .5070 / .5300 |

All ten verdict reports had zero invalid/errors/internal. This is a promising
direction on this pod: Deep score increased on both evaluation seeds but stayed
below .5. It is one training seed and a single final checkpoint, so it does not
replace replicated training or late-snapshot and two-pod evaluation. Raw reports
remain on the worker under the run's `verdict/`; stdout ends `PPO PILOT DONE`.

**Longer comparison authorized 2026-11-05:** `remote/ppo_compare.py` runs fresh
training seeds 31 and 47 sequentially from frozen r4. Each targets 5M recorded
decisions (first complete 100-game update crossing the target); report the
overshoot rather than calling the counts exactly equal. The pilot's optimizer,
KL anchor, architecture and partner mixture stay fixed. Save/evaluate snapshots
every 25 updates; the comparison uses the last three earlier snapshots and the
final checkpoint, never a score-selected winner. Each plays r4, Deep and quick
over 1,000 paired deals per seed at 730000000/740000000, with unchanged-r4 panel
controls on the same deals. Snapshot-block means do not make the correlated
snapshots independent repeats. Run directory: `C:\Users\simwork\work\ppo-e5r4-5m`;
details and resumption in `remote/README.md`. This remains FRA-only research.
Deployment checks passed on both hosts. A disposable worker smoke run stopped
at 15,533 recorded decisions after crossing its 10,000-decision target, exported
two distinct late checkpoints, completed their evaluations, and resumed with
exit zero and the same two metric rows. The full comparison was then launched
with stdout/stderr under `comparison.log` / `comparison.err`.

The plain driver has been prepared but is deferred. Its corpus is independent
on disk and regenerates the seed-1
teacher prefix, leaving E1 and the sweep's old holdout untouched.

The completed longer comparison and separate-pod validation are recorded in
[`ppo-validation/RESULT.md`](ppo-validation/RESULT.md), with paired statistics
and a pinned research-branch archive of the raw reports. These FRA results do
not establish cross-format transfer or evaluate the newer Deep v19.
