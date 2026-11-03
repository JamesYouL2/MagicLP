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

- **Samples per hour on this box.** Stage 0 measured the engine (below). The
  open part is the network's own cost, which stage 1 measures, and the share
  of decisions that are forced (one offered action), which `simcli` does not
  count and the stage 1 actor will.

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
