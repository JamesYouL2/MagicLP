# MagicLP, split out of DeckLogic

This repository was split out of `Unrealities-Media/DeckLogic` on 2026-11-10
with `git filter-repo`. It keeps every commit that touched MagicLP's paths,
with original authors, emails and dates. Only the hashes are new.

## What is here

| Path | What |
|---|---|
| `ml/mlp_selfplay/` | The Python learner, exporters, shard reader, tests and the `remote/` drivers |
| `src-tauri/sim/examples/mlp_actor/` | The Rust actor (was a `decklogic-sim` example, now the `mlp_actor` bin) |
| `docs/research/mlp-selfplay-2026-11-02/`, `magiclp-e11-2026-11-09/`, `rsch50-magiclp-trk-trials-2026-11-09/` | The research notes and evidence |
| `Cargo.toml`, `Cargo.lock` | The actor's standalone build, pinned to one DeckLogic simulator commit |

Paths are unchanged from DeckLogic so `git log --follow` reads straight through
the split. Restructure freely afterwards; only `[[bin]] path` in `Cargo.toml`
needs to follow the actor.

Branches: `main` (the history as it reached DeckLogic's main, one commit per
merged PR) and the research branches that were still on GitHub with the
individual commits: `research/mlp-*`, `research/attention-*`,
`research/ppo-validation*`.

`commit-map.txt` (beside the bundle) maps each new hash to its DeckLogic
original, so a hash quoted in a note or ledger can be looked up.

## Build and check

```bash
cargo build --release                 # target/release/mlp_actor(.exe)
python -m venv .venv && .venv/bin/pip install numpy torch==2.11.0 pytest==8.4.2 \
    --index-url https://download.pytorch.org/whl/cpu   # numpy/pytest: default index is fine too
.venv/bin/python -m pytest ml/mlp_selfplay -q          # 104 tests
.venv/bin/python ml/mlp_selfplay/check_actor.py --actor target/release/mlp_actor \
    --pack <DeckLogic>/etl/sim/sim_HOB.json.gz \
    --decks <DeckLogic>/bots/sample/hob/decks.json --work out/check
```

Verified on Linux, Rust 1.97, Python 3.13, torch 2.11.0 CPU: the build takes
about 3 minutes from empty, the 104 learner tests pass, and `check_actor.py`
reports value/logit/logp errors under 2e-7 and byte-identical blocks across
worker counts.

**One path changed.** The actor binary is now `target/release/mlp_actor.exe`,
not `target/release/examples/mlp_actor.exe`. The `remote/` drivers and `.ps1`
scripts still name the old path. Update them when you first run one.

## The simulator pin

`decklogic-sim` comes from DeckLogic by git `rev` (currently `26af1370`, engine
`sim-engine-v213`, ABI 212). You need read access to DeckLogic to build. The
packs (`etl/sim/sim_*.json.gz`) and sample decks also come from DeckLogic at
the same commit. They are Arena-derived and stay private (DeckLogic OSS-1).

To adopt a newer engine, bump `rev`, rebuild, and re-run `check_actor.py` plus
a baseline evaluation. The engine stamp in every result changes with the pin,
so results are only comparable within one pin.

## What stays in DeckLogic

DeckLogic owns the rules, cards and Deep, and it owns the shared contracts in
`ml/bot_eval/` (`policy_value` flat encoder and its compatibility test). When
DeckLogic adopts a MagicLP checkpoint, it pins a release of this repository.
The outside-developer protocol kit (`bots/`, `botkit`) is another way in.
MagicLP can enter the DeckLogic tournament as a protocol bot without a sim pin.
