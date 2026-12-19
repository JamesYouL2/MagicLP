# mlp_selfplay — standalone MLP bot by self-play

Research code for a no-search MLP Limited bot trained by self-play. The Rust
actor (`src-tauri/sim/examples/mlp_actor/`) plays games with the current net
and writes shards; this directory reads them and updates the net. Nothing
here is a shipped bot or a ladder label. Design, gates and results:
`docs/research/mlp-selfplay-2026-11-02/DESIGN.md`.

| File | What |
|---|---|
| `shard.py` | Reads the actor's explicitly versioned `mlp-enc-v1` / `mlp-enc-v2` / `mlp-enc-v3` shards (game blocks of decision, object and action rows) into a flat `Batch`. |
| `net.py` | The torch `MlpNet`, the same network as the actor's `net.rs`, `save_weights` (current encoder-v2 `MLPW3`; explicit legacy `MLPW1` plain / `MLPW2` attention), and the card-feature embedding (`CardEmbedding`, folded by `plain`, refit by `split`). |
| `learn.py` | One PPO update (NashPG's KL-to-reference term behind `eta`, 0 in v0; optional KL(uniform ‖ π) and opponent auxiliary losses) and the tier 1 numbers read off a shard. |
| `train.py` | The resumable loop: act, learn, snapshot to the opponent pool, probe against `random-v1`, alarms. `--init` starts from a `bc.py` net, `--eta` anchors to it by KL, `--card-features` as in `bc.py`. `--ref-refresh N` copies the net into the KL reference every N updates; `--uniform-coef`, `--aux-kind`, `--aux-hand` and `--aux-card` turn on the new loss terms. |
| `health.py` | Training-health alarms `train.py` logs each update: advantage collapse, a saturated critic, and sustained entropy inflation or collapse, each against the run's own early baseline. They never stop a run. |
| `aux_heads.py` | Opponent auxiliary targets and heads on the trunk output: the kind of the opponent's next chosen action, the cards of its first source and target object, and the multi-hot of the opponent's hand at that decision, labeled only in two-seat self-play games. |
| `average.py` | Uniform weight averaging of `MLPW1`/`MLPW2` files (SWA over one run's snapshots, or a soup of branches from one checkpoint), numpy only, with a SHA-256 receipt. |
| `bc.py` | Imitation: the actor's `imitate` mode writes teacher-labeled shards, and this trains a fresh net on them. `--student` turns it into DAgger, `--extra-data` adds earlier rounds, and the size flags set the architecture. |
| `card_features.py` | The per-card feature table behind `--card-features` (embedding = W · features + a decayed delta). |
| `mechanics.py`, `mechanics.json` | Card features v2 (`train_multi.py --features v2`): every mechanic a card uses (DSL names, keyword bits, card fields, printed keywords and ability words) mapped to shared concepts. See *A new set* below. |
| `diagnose.py` | Scores a trained net on a train sample and the holdout, by action kind. |
| `remote/` | Drivers and setup notes for the Windows GPU box runs, including the resumable E6 attention comparison in `attention.py`. |
| `check_actor.py` | Stage 1 checks: torch/Rust value and logit parity, legality of every recorded choice, determinism across worker counts. |

Needs Python with `torch` (CPU is enough) and `numpy`. The shard and weight
layouts are defined twice, here and in the actor; change both together and
rerun `check_actor.py`.

Object attention (`--attn 1 --heads 4 --obj 64`) runs before pooling and
action reference readout. Its reviewed controls, export contract and paired
evaluation plan are in
[ATTENTION-REVIEW.md](../../docs/research/mlp-selfplay-2026-11-02/ATTENTION-REVIEW.md).
`attention_fixture.py` regenerates the small Torch golden fixture consumed
by the Rust actor tests; `test_attention.py` checks padding and permutation
behavior. Gameplay parity uses `check_actor.py --attn 1` on each format.

```bash
cargo build --release -p decklogic-sim --example mlp_actor    # the actor
python check_actor.py --actor BIN --pack etl/sim/sim_HOB.json.gz --decks TRAIN --work DIR
python train.py --actor BIN --pack etl/sim/sim_HOB.json.gz --decks TRAIN \
    --eval-decks EVAL --work DIR --iters 10 --games 100 --snapshot-every 5
```

`--decks` takes comma-separated deck files. `train.py` resumes from
`DIR/state.json` and `DIR/ckpt.pt`, and writes one line per iteration to
`DIR/metrics.jsonl`.

Current encoder-v2 runs save full encoder metadata in checkpoints, including
checkpoints with reference-refresh and auxiliary-head state. Initialization and
resume reject old or unbound metadata even when tensor shapes match. Auxiliary
heads remain training-only; snapshots and final exports retain MLPW3's explicit
encoder version 2. `average.py` supports current MLPW3 SWA/soup and compatible
legacy MLPW1/2 averages separately, preserves the input header, and refuses mixed
encoder identities. Averaging does not qualify or upgrade historical weights.

## A new set: mapping its mechanics

Features v2 only work if every mechanic of a set is in `mechanics.json`; a pack
that uses an unmapped name is refused by `train_multi.py --features v2`. When
DeckLogic adds a set (or an engine bump adds operations), run

```bash
python mechanics.py check --pack etl/sim/sim_NEW.json.gz
```

and map everything it lists:

- **a DSL word** (`word 'x' (in op:...)`): add it to the `words` of each concept
  it means, or to `inert` if it carries no meaning of its own. If the name means
  something its words do not (`counter_spell` is not about counters), add the
  whole name, or the part that misleads, to `phrases`.
- **a keyword bit**: add the engine's new `KeywordSet` entry
  (`src-tauri/sim/src/keywords.rs`) to `keywords` with its bit and concepts;
  `test_mechanics.py` checks the table against the engine.
- **a card field**: add it to `card_fields.fields` with its concepts, or to
  `card_fields.structural`.
- **a printed mechanic**: a set's own keyword or ability word goes in
  `mechanics` with the concepts it stands for (what it does, not its name), so
  cards of the next set that do the same thing share columns with it. A flavor
  word with no rules meaning goes in `flavor`.

Prefer existing concepts. A new concept adds five columns that start at zero
in every trained net and carry nothing to an unseen set until some trained set
uses it. `python mechanics.py show --pack ... --card NAME` prints one card's
concepts by role, to check a mapping reads right.

