# MagicLP

> **Claudeslop disclaimer.** Most of the code comments, notes and write-ups in this repository,
> including everything under `docs/research/`, were written by Claude (an AI model) while running
> the experiments. They have not all been checked by a person. Treat them as lab notes: the code and
> the raw result files are the record, and a claim in prose may be wrong, stale or overstated.

MagicLP is a small neural network (1.8M parameters) that plays Magic: The Gathering Limited
inside a rules simulator. By default it picks each move with one forward pass and no
lookahead. It was trained by cloning a search bot called Deep, then by PPO self-play.
MagicLP-1 to MagicLP-7 play one set, Reality Fracture (FRA), and each is an average of two training
runs. MagicLP-8 plays six sets and comes from one run. MagicLP-9 plays 14 sets and averages several runs.

**Start with [How MagicLP works](docs/HOW-IT-WORKS.md)**, which covers the whole system in box
diagrams: one decision, the network, training, the machines, measurement, search, and play in
other engines. For a one-page summary aimed at outside readers, see the
[gist](https://gist.github.com/JamesYouL2/09fadef7cc8c245f84a11e19fcaef06c).

This repository holds the training code, the Rust actor that plays the games, and the research
notes. It does not hold the simulator, the card data or the trained weights (see
[What you need to run it](#what-you-need-to-run-it)).

## Results

Win rates over mirrored deals on 64 held-out decks, ± one standard error. 0.5 is even.

### MagicLP-9: 14 sets

One network for 14 Limited sets, playing without search on simulator v491. Deep v119 is the strongest Deep
measured so far. The v100 scores are 2,000 pairs of games a set
([E59](docs/research/magiclp-e59-2026-12-28/RESULT.md)); the v119 scores are 100 pairs a set, so a single set
there says little ([match](docs/research/magiclp-9-2026-12-28/RESULT.md)).

| Set | vs Deep v100 | | vs Deep v119 | |
|---|---|---|---|---|
| TLA | 0.734 ± 0.006 | wins | 0.530 ± 0.028 | too close to call |
| FRA | 0.647 ± 0.007 | wins | 0.610 ± 0.028 | wins |
| DFT | 0.574 ± 0.007 | wins | 0.480 ± 0.029 | too close to call |
| TMT | 0.559 ± 0.007 | wins | 0.537 ± 0.027 | too close to call |
| SOS | 0.558 ± 0.006 | wins | 0.583 ± 0.028 | wins |
| OM1 | 0.539 ± 0.007 | wins | 0.520 ± 0.027 | too close to call |
| ECL | 0.522 ± 0.006 | wins | 0.485 ± 0.025 | too close to call |
| TRK | 0.516 ± 0.007 | wins | 0.495 ± 0.029 | too close to call |
| MSH | 0.513 ± 0.006 | too close to call | 0.465 ± 0.028 | too close to call |
| TDM | 0.512 ± 0.007 | too close to call | 0.475 ± 0.030 | too close to call |
| EOE | 0.505 ± 0.006 | too close to call | 0.480 ± 0.029 | too close to call |
| HOB | 0.497 ± 0.006 | too close to call | 0.525 ± 0.030 | too close to call |
| FDN | 0.496 ± 0.006 | too close to call | 0.485 ± 0.032 | too close to call |
| FIN | 0.495 ± 0.006 | too close to call | 0.470 ± 0.030 | too close to call |
| **mean of all 14** | **0.548 ± 0.002** | **wins** | **0.510 ± 0.008** | **too close to call** |

- **On FRA, use MagicLP-7.** It is still the stronger net there: MagicLP-9 scores 0.468 ± 0.006 against it.
- **The v100 mean leans on TLA,** where v100 is unusually weak. Without TLA it is 0.533.
- **In argentum-engine** it is level with that engine's strongest AI: 0.480 ± 0.033 over 200 FRA games.
- **Search was not measured with MagicLP-9.** The net before it (E58) scored 0.632 ± 0.008 against Deep v119 with it.

### MagicLP-8: six sets

One network for six Limited sets, playing without search against Deep v100, the strongest Deep
measured at the time ([E53](docs/research/magiclp-e53-2026-12-24/RESULT.md), simulator v487):

| Set | MagicLP-8 vs Deep v100 | |
|---|---|---|
| TLA | 0.712 ± 0.009 | wins |
| FRA | 0.609 ± 0.009 | wins |
| TMT | 0.519 ± 0.007 | wins narrowly |
| ECL | 0.505 ± 0.006 | too close to call |
| MSH | 0.489 ± 0.007 | too close to call |
| HOB | 0.479 ± 0.006 | loses |

- **On FRA, use MagicLP-7.** It is still the stronger net there: MagicLP-8 scores 0.446 ± 0.006 against it
  ([match](docs/research/magiclp-8-2026-12-25/RESULT.md)).
- **Search was not measured with MagicLP-8.** An earlier net from the same training beat Deep v100 on all
  six sets with it ([E49](docs/research/magiclp-e49-2026-12-19/RESULT.md)).
- **TLA says less than its score.** Deep v100 looks weak on that set (E49).

### MagicLP-1 to MagicLP-7: FRA only

| Opponent | MagicLP-7 | MagicLP-6 |
|---|---|---|
| Deep v67, the Deep of simulator v431 | 0.672 ± 0.006 ([E36](docs/research/magiclp-e36-2026-12-04/RESULT.md)) | 0.680 ± 0.006 ([E35](docs/research/magiclp-e35-2026-12-03/RESULT.md)) |
| Deep v67, with search (`msearch:6:8:16:1:0.99`) | not measured | 0.760 ± 0.008 |
| Deep v26, the Deep of simulator v277 | not measured | 0.729 ± 0.003 |
| the previous MagicLP | 0.506 ± 0.003 | 0.511 ± 0.003 |

The two columns use different deals. On E36's tracking deals MagicLP-6 scores 0.667 ± 0.006 against
Deep v67, so MagicLP-7 is as strong against Deep as MagicLP-6, not stronger.

Each of these is the previous one trained further, and each was promoted only after beating the
previous one on fresh seeds. MagicLP-8 and MagicLP-9 did not go through that rule: they were released for
covering more sets.

| | promoted | how it was made | vs the previous MagicLP | vs Deep (version) |
|---|---|---|---|---|
| MagicLP-1 | 2026-11-09 | clone of Deep v20, one DAgger round, PPO, soup ([E11](docs/research/magiclp-e11-2026-11-09/GIST.md)) | | 0.685 ± 0.006 (v20) |
| MagicLP-2 | 2026-11-13 | more PPO ([E13–E15](docs/research/magiclp-e14-2026-11-13/RESULT.md)) | 0.554 ± 0.006 | 0.702 ± 0.006 (v21) |
| MagicLP-3 | 2026-11-21 | ~15.6M more, GAE λ 0.9 and lr cap 1e-4 ([E19](docs/research/magiclp-e19-2026-11-17/RESULT.md), [E20](docs/research/magiclp-e20-2026-11-19/RESULT.md)) | 0.536 ± 0.006 | 0.711 ± 0.006 (v21) |
| MagicLP-4 | 2026-11-24 | ~70M more decisions per seed ([E21](docs/research/magiclp-e21-2026-11-21/RESULT.md), [E22](docs/research/magiclp-e22-2026-11-23/RESULT.md)) | 0.529 ± 0.005 | 0.739 ± 0.006 (v21) |
| MagicLP-5 | 2026-11-25 | ~21M more ([E23](docs/research/magiclp-e23-2026-11-24/RESULT.md)) | 0.505 ± 0.003 | 0.742 ± 0.006 (v21) |
| MagicLP-6 | 2026-11-30 | ~22M more on simulator v277 with Deep v26 as partner ([E27](docs/research/magiclp-e27-2026-11-28/RESULT.md), confirmed in [E28](docs/research/magiclp-e28-2026-11-30/RESULT.md)) | 0.511 ± 0.003 | 0.729 ± 0.003 (v26) |
| MagicLP-7 | 2026-12-07 | ~37M more decisions per seed on simulator v431 with Deep v67 as partner ([E36](docs/research/magiclp-e36-2026-12-04/RESULT.md)) | 0.506 ± 0.003 | 0.672 ± 0.006 (v67) |
| MagicLP-8 | 2026-12-25 (released) | MagicLP-7 with its card table computed from card features, then ~219M more decisions on six sets ([E46](docs/research/magiclp-e46-2026-12-17/RESULT.md), [E50](docs/research/magiclp-e50-2026-12-20/RESULT.md)–[E53](docs/research/magiclp-e53-2026-12-24/RESULT.md)) | 0.446 ± 0.006 (FRA) | 0.609 ± 0.009 (v100) |
| MagicLP-9 | 2026-12-28 (released) | ~450M more decisions on 14 sets, with parallel runs averaged ([E55](docs/research/magiclp-e55-2026-12-25/RESULT.md), [E56](docs/research/magiclp-e56-2026-12-26/RESULT.md), [E58](docs/research/magiclp-e58-2026-12-27/RESULT.md), [E59](docs/research/magiclp-e59-2026-12-28/RESULT.md)) | 0.468 ± 0.006 against MagicLP-7 (FRA) | 0.548 ± 0.002 (v100, 14 sets) |

Scores against different Deep versions or simulator versions don't compare. MagicLP-5 scored
0.727 ± 0.003 against Deep v26 on the same deals as MagicLP-6's 0.729, so the last step shows
only head to head. On simulator v431, MagicLP-6 still scores 0.726 ± 0.006 against Deep v26, so
the engine change cost it nothing. Deep v67 is the stronger opponent
([E35](docs/research/magiclp-e35-2026-12-03/RESULT.md)). MagicLP-7 is MagicLP-6 retrained on simulator v431:
it passed the promotion rule narrowly and plays at the same level, so the recipe is spent on v431 too.

Other findings:

- **Search helps.** Decision-time search around the net (`msearch`, [E29](docs/research/magiclp-e29-2026-11-30/RESULT.md), [E30](docs/research/magiclp-e30-2026-12-01/RESULT.md)) raises
  the score against Deep v26 from 0.741 to 0.825, and scores 0.65–0.66 against the raw net,
  confirmed on fresh seeds. The recommended setting, `6:8:16:1:0.99`, costs about 5 s of search a game
  ([E32](docs/research/magiclp-e32-2026-12-02/RESULT.md)). Training the net to imitate its search did not work,
  after training or inside the training loop, where it made the net less sure and weaker
  ([E33](docs/research/magiclp-e33-2026-12-03/RESULT.md)).
- **What search finds is not in the net.** A probe on every feature the net computes, plus its value
  one move ahead, recovers about 3% of search's gain on held-out games; search's corrections appear
  only when lines are played out ([E32](docs/research/magiclp-e32-2026-12-02/RESULT.md)).
- **Hidden information is worth less than search.** Letting the search see the opponent's hand
  adds +0.05 against the raw net and +0.03 against Deep ([E30](docs/research/magiclp-e30-2026-12-01/RESULT.md)).
  A learned belief over the opponent's hand, used to reweight search's sampled worlds, gained
  nothing (−0.002 ± 0.007). It learns how many lands the opponent holds, but the sampled hands
  almost never hold the opponent's actual cards ([E34](docs/research/magiclp-e34-2026-12-03/RESULT.md)).
- **No hole was found.** An exploiter trained only against MagicLP-5 found no weakness
  ([E25](docs/research/magiclp-e25-2026-11-26/RESULT.md)). A league of opponents and a bigger net did not beat the plain
  recipe ([E26](docs/research/magiclp-e26-2026-11-28/RESULT.md), [E27](docs/research/magiclp-e27-2026-11-28/RESULT.md)).
- **It wins in other engines too.** In XMage and Forge, with the engine's own AI handling the
  prompts the net doesn't answer, it beats their AIs: 0.63–0.69 against XMage's, 0.66 against
  Forge's default, 0.73–0.74 with search. Forge's strongest Monte Carlo setting does as well as the net
  on the decisions the net makes (0.56). See the [XMage](docs/research/xmage-spike-2026-11-29/RESULT.md)
  and [Forge](docs/research/forge-spike-2026-11-30/RESULT.md) write-ups. MagicLP-5 also played inside
  the Rust engine phase ([spike](docs/research/phase-spike-2026-11-29/RESULT.md)), scoring 0.675
  against its Medium and Hard AIs.
- **It grades cards less well than Deep.** Used to grade cards, the first MagicLP agreed with
  human results less than Deep does: a rank correlation of 0.101 against 0.25–0.35
  ([trials](docs/research/rsch50-magiclp-trk-trials-2026-11-09/RESULT.md)). Winning simulated games and valuing cards as people do are different
  things.

## Where to read more

| Note | What it covers |
|---|---|
| [How MagicLP works](docs/HOW-IT-WORKS.md) | The whole system in diagrams; start here |
| [Gist](https://gist.github.com/JamesYouL2/09fadef7cc8c245f84a11e19fcaef06c) | One-page summary for outside readers |
| [Write-up](docs/research/magiclp-e11-2026-11-09/GIST.md) | Architecture and training recipe, in enough detail to rebuild it for another game |
| [Design](docs/research/mlp-selfplay-2026-11-02/DESIGN.md) | The original plan, its gates, and the results of each stage |
| [Robustness checks](docs/research/magiclp-e12-2026-11-09/RESULT.md) | Fresh-seed scores, the exploiter, and training with MagicLP as teacher |
| [Attention experiments](docs/research/mlp-selfplay-2026-11-02/ATTENTION-FINAL-RESULT.md) | Object attention gave no gain over the plain network |
| [Experiment log](ml/mlp_selfplay/remote/README.md) | Every remote run, with its design and result table |

## Layout

| Path | What |
|---|---|
| `ml/mlp_selfplay/` | The Python learner: shard reader, network, PPO update, cloning, weight averaging, tests. Its [README](ml/mlp_selfplay/README.md) describes each file. |
| `ml/mlp_selfplay/remote/` | Drivers for the long runs: `engine_cycle.py`, `retrain.py` and the experiment plans for the Linux box, plus the older Windows GPU scripts |
| `src-tauri/sim/examples/mlp_actor/` | The Rust actor: plays games with the current network and writes training shards; `search.rs` is msearch, `loop_guard.rs` stops a net repeating a move forever |
| `lib_actor/` | The actor on DeckLogic's public simulator library: evaluation, msearch, self-play and imitation shards, no DeckLogic source needed |
| `ml/xmage_spike/` | Bridges to XMage and Forge: the decision server, the Java players, the match drivers and XMage patches |
| `ml/phase_spike/` | The adapter that seats MagicLP in the phase engine |
| `docs/research/` | The notes listed above, with their evidence files |
| `Cargo.toml`, `Cargo.lock` | The actor's build, pinned to one simulator commit |

The paths are the ones this code had in DeckLogic, the project it was split from
in November 2026, so `git log --follow` reads through the split.

## What you need to run it

The actor is built against `decklogic-sim`, the rules simulator from DeckLogic,
by git revision. DeckLogic is a private repository, so the build needs read access
to it. The card packs (`etl/sim/sim_*.json.gz`) and sample decks also come from
DeckLogic at the same commit.

Trained weights are not in the repository tree. They are attached to three releases, with their hashes:
[MagicLP-9](https://github.com/JamesYouL2/MagicLP/releases/tag/weights-v9), one file per set,
[MagicLP-8](https://github.com/JamesYouL2/MagicLP/releases/tag/weights-v8), one file per set, and
[MagicLP-1 to MagicLP-7](https://github.com/JamesYouL2/MagicLP/releases/tag/weights-v7).

`lib_actor/` is the exception: it plays, searches and writes training shards on
DeckLogic's public simulator library and needs nothing private. See [The public simulator library](#the-public-simulator-library).

## Build and check

```bash
cargo build --release                 # target/release/mlp_actor(.exe)
python -m venv .venv
.venv/bin/pip install numpy torch==2.11.0 pytest==8.4.2 \
    --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest ml/mlp_selfplay -q
.venv/bin/python ml/mlp_selfplay/check_actor.py --actor target/release/mlp_actor \
    --pack <DeckLogic>/etl/sim/sim_HOB.json.gz \
    --decks <DeckLogic>/bots/sample/hob/decks.json --work out/check
```

A CPU build of torch is enough for the tests and for small runs. `check_actor.py`
compares the Rust and Python networks on the same positions, checks that every
recorded choice was legal, and checks that the output is identical across worker
counts.

### A kit for the remote drivers

The `remote/` drivers were written before the split. They take a DeckLogic checkout
as `repo` and read four files from it: the actor at
`target/release/examples/mlp_actor.exe`, the FRA pack and two deck lists.
`kit.py` builds those four from the pin and lays them out the same way, so a
driver takes the kit folder as `repo` and no DeckLogic clone is needed:

```bash
python ml/mlp_selfplay/remote/kit.py build               # kits/<sim rev>-<commit>/
python ml/mlp_selfplay/remote/kit.py same KIT_A KIT_B    # two machines, same kit?
python ml/mlp_selfplay/remote/kit.py data --decklogic <DeckLogic> KIT
```

The data files come from cargo's own checkout of the pinned commit. Each kit has a
`manifest.json` with both commits, a sha256 per file and a fingerprint: the hash
of a small fixed-seed shard, which is the same on every machine for one engine and
one actor source. `same` compares the fingerprint and the data files, not the
binaries, which differ by platform.

## The public simulator library

DeckLogic publishes its simulator as a prebuilt shared library in the
[decklogic-botkit](https://github.com/Unrealities-Media/decklogic-botkit) releases, and
its card packs in a [public manifest](https://unrealities-media.github.io/DeckLogic/sim/manifest.json).
`lib_actor/` is the actor on that route. It loads the library at run time through the
kit's Rust wrapper and reads each decision as the bot protocol's JSON, so it builds
with no access to DeckLogic:

```bash
cd lib_actor && cargo build --release          # lib_actor/target/release/mlp_lib
export DECKLOGIC_SIMLIB=<kit>/libdecklogic_simlib.so   # or --lib on each call
./target/release/mlp_lib info
./target/release/mlp_lib eval --pack sim_FRA.json.gz --decks decks.json \
    --a mlp:magiclp-6.bin --b deep --pairs 1 --limit 1000 --seed 1 --workers 8
```

Because it takes `mlp_actor`'s arguments and writes its reports and shards, the
Python trainers run on it unchanged:

```bash
.venv/bin/python ml/mlp_selfplay/train.py --actor lib_actor/target/release/mlp_lib \
    --pack sim_FRA.json.gz --decks decks.json --eval-decks heldout.json --work out/run ...
```

- **What it shares with the typed actor.** `net.rs` (the forward pass),
  `encode_core.rs` (the tensor's sizes, scales and card vocabulary),
  `encode_json.rs` (the `mlp-enc-v3` encoder reading JSON) and `shard.rs` (the
  shard format and the actor's random stream).
- **What it plays.** `eval` (a net `mlp:<weights>`, a searching net
  `msearch:K:W:H:Z:G:<weights>`, or a player the library seats: `random`,
  `beginner`, `quick`, `deep`, or an engine label), `selfplay` (pool and gauntlet
  partners), `imitate` (with `--student`, DAgger) and `encoder`. Each deals, seats and
  samples as the same `mlp_actor` mode, and msearch draws its worlds with the
  library's `sample` and `clone`.
- **Parity.** Checked on simulator v431, the pin before E44; not yet rechecked on v460, whose new
  questions and actions `encode_json.rs` sends to its default slots. On a library built from v431, the two actors
  write byte-identical shards for `imitate` (the kit fingerprint), DAgger and
  `selfplay` with pool and gauntlet partners, and `train.py` run on each gives the same
  net after three updates. `eval` and msearch `eval` give the same score, decision
  counts, probes and search counters pair by pair.
- **What stays in `mlp_actor`.** `searchplay`, the `--teach` and `--hands` options,
  `noise`, `luck`, and the oracle, belief and plan variants of msearch read simulator
  state the protocol does not carry.
- **Speed.** The library actor reads every decision as JSON: self-play and imitation take
  about 1.2 to 1.4 times as long as on `mlp_actor`, msearch about 2.7 times (its rollouts
  parse a decision at every step).
- **Knowledge.** The library seats its ladder players, Deep included, with a knowledge
  profile of its own and refuses `--knowledge` for them. `mlp_actor` gives Deep the
  pod's card pool. The report's `seated` block says which applied. The library also
  refuses `blind-public-v1` for engine labels that need the pool (`deep-format-v20`),
  which `mlp_actor` seats anyway.
- **Engine.** A library is one engine version (`mlp_lib info`; every report's `engine`).
  The report's `deep` is the policy version of the player the library seats as `deep`,
  not `mlp_actor`'s label for it (`deep-format-v67` on v431). The public kit is
  `sim-engine-v281`; MagicLP-7 was trained on v431 and MagicLP-6 on v277. Scores
  compare only within one engine and one opponent.

`cargo test --release` in `lib_actor/` runs a whole match on the kit's demo pack when
`DECKLOGIC_SIMLIB` names the library and `DECKLOGIC_KIT_DEMO` the kit's
`sdk/sample/demo` folder.

## The simulator pin

`Cargo.toml` names the simulator commit under `decklogic-sim`. To adopt a newer
engine, change `rev`, rebuild, then rerun `check_actor.py` and a baseline
evaluation. Every result records the engine version it was played on, and results
are only comparable within one version.

## License

MIT. See [LICENSE](LICENSE).
