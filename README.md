# MagicLP

MagicLP is a small neural network that plays Magic: The Gathering Limited inside a
rules simulator. It picks each move with one forward pass and no lookahead. It was
trained by cloning a search bot called Deep, then by PPO self-play, and the final
weights are an average of two training runs.

This repository holds the training code, the Rust actor that plays the games, and
the research notes. It does not hold the simulator, the card data or trained
weights (see [What you need to run it](#what-you-need-to-run-it)).

## Results

Win rates over mirrored deals on 64 held-out decks, ± one standard error.

| Opponent | MagicLP's win rate |
|---|---|
| Deep v26, the Deep of simulator v277 | 0.729 ± 0.003 |
| The previous MagicLP (2026-11-25) | 0.511 ± 0.003 |

MagicLP changed on 2026-11-30. The current one is the previous MagicLP retrained about 22M
more decisions per seed on simulator v277, with Deep v26 as partners
([E27](docs/research/magiclp-e27-2026-11-28/RESULT.md), confirmed on fresh seeds in
[E28](docs/research/magiclp-e28-2026-11-30/RESULT.md)). Against Deep v26 it is level with the
previous MagicLP, which scored 0.727 ± 0.003 on the same deals; the gain shows only head to head.
The previous MagicLP (2026-11-25) was the MagicLP of 2026-11-24 trained about 21M
more decisions per seed with the same recipe
([E23](docs/research/magiclp-e23-2026-11-24/RESULT.md)); it scored 0.742 ± 0.006 against
Deep v21 and 0.505 ± 0.003 against the MagicLP of 2026-11-24. The MagicLP of 2026-11-24 was the MagicLP of 2026-11-21 trained about 70M
more decisions per seed ([E21](docs/research/magiclp-e21-2026-11-21/RESULT.md),
[E22](docs/research/magiclp-e22-2026-11-23/RESULT.md)); it scored 0.739 ± 0.006 against
Deep v21 and 0.529 ± 0.005 against the MagicLP of 2026-11-21. The MagicLP of 2026-11-21
scored 0.711 ± 0.006 against Deep v21 and 0.536 ± 0.006 against the MagicLP of 2026-11-13
([E19](docs/research/magiclp-e19-2026-11-17/RESULT.md),
[E20](docs/research/magiclp-e20-2026-11-19/RESULT.md)). The MagicLP of 2026-11-13 scored
0.726 ± 0.006 against Deep v20, 0.702 ± 0.006 against Deep v21 and 0.554 ± 0.006 against
the first MagicLP ([E13, E14](docs/research/magiclp-e14-2026-11-13/RESULT.md),
[E15](docs/research/magiclp-e15-2026-11-13/RESULT.md)). The first MagicLP scored
0.685 ± 0.006 against Deep v20 and 0.732 ± 0.009 against the Deep v20 clone it started
from, and a bot trained only to beat it reached 0.500 (no weakness found); those checks
have not been repeated on later MagicLPs.

One result goes the other way. When its play is used to grade cards, the first MagicLP's
grades agree with human results less than Deep's do: a rank correlation of 0.101
on one set, against 0.25 to 0.35 for Deep. Winning games in the simulator and
valuing cards as people do are different things.

MagicLP has no search by choice, which measures the network alone and keeps a
decision under 0.1 ms. Search on top of it would make it stronger.

## Where to read more

| Note | What it covers |
|---|---|
| [Write-up](docs/research/magiclp-e11-2026-11-09/GIST.md) | Architecture and training recipe, in enough detail to rebuild it for another game |
| [Design](docs/research/mlp-selfplay-2026-11-02/DESIGN.md) | The original plan, its gates, and the results of each stage |
| [Robustness checks](docs/research/magiclp-e12-2026-11-09/RESULT.md) | Fresh-seed scores, the exploiter, and training with MagicLP as teacher |
| [Card-grading trials](docs/research/rsch50-magiclp-trk-trials-2026-11-09/RESULT.md) | MagicLP's card grades against human results |
| [Attention experiments](docs/research/mlp-selfplay-2026-11-02/ATTENTION-FINAL-RESULT.md) | Object attention gave no gain over the plain network |
| [Experiment log](ml/mlp_selfplay/remote/README.md) | Every remote run, with its design and result table |

## Layout

| Path | What |
|---|---|
| `ml/mlp_selfplay/` | The Python learner: shard reader, network, PPO update, cloning, weight averaging, tests. Its [README](ml/mlp_selfplay/README.md) describes each file. |
| `ml/mlp_selfplay/remote/` | Drivers for the long runs on a Windows GPU machine |
| `src-tauri/sim/examples/mlp_actor/` | The Rust actor: plays games with the current network and writes training shards |
| `docs/research/` | The notes listed above, with their evidence files |
| `Cargo.toml`, `Cargo.lock` | The actor's build, pinned to one simulator commit |

The paths are the ones this code had in DeckLogic, the project it was split from
in November 2026, so `git log --follow` reads through the split.

## What you need to run it

The actor is built against `decklogic-sim`, the rules simulator from DeckLogic,
by git revision. DeckLogic is a private repository, so the build needs read access
to it. The card packs (`etl/sim/sim_*.json.gz`) and sample decks also come from
DeckLogic at the same commit.

Trained weights are not in this repository.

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

## The simulator pin

`Cargo.toml` names the simulator commit under `decklogic-sim`. To adopt a newer
engine, change `rev`, rebuild, then rerun `check_actor.py` and a baseline
evaluation. Every result records the engine version it was played on, and results
are only comparable within one version.

## License

MIT. See [LICENSE](LICENSE).
