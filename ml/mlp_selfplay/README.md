# mlp_selfplay — standalone MLP bot by self-play

Research code for a no-search MLP Limited bot trained by self-play. The Rust
actor (`src-tauri/sim/examples/mlp_actor/`) plays games with the current net
and writes shards; this directory reads them and updates the net. Nothing
here is a shipped bot or a ladder label. Design, gates and results:
`docs/research/mlp-selfplay-2026-11-02/DESIGN.md`.

| File | What |
|---|---|
| `shard.py` | Reads the actor's `mlp-enc-v1` shards (game blocks of decision, object and action rows) into a flat `Batch`. |
| `net.py` | The torch `MlpNet`, the same network as the actor's `net.rs`, and `save_weights` for the `MLPW1` file the actor loads. |
| `learn.py` | One PPO update (NashPG's KL-to-reference term behind `eta`, 0 in v0) and the tier 1 numbers read off a shard. |
| `train.py` | The resumable loop: act, learn, snapshot to the opponent pool, probe against `random-v1`, alarms. |
| `check_actor.py` | Stage 1 checks: torch/Rust value and logit parity, legality of every recorded choice, determinism across worker counts. |

Needs Python with `torch` (CPU is enough) and `numpy`. The shard and weight
layouts are defined twice, here and in the actor; change both together and
rerun `check_actor.py`.

```bash
cargo build --release -p decklogic-sim --example mlp_actor    # the actor
python check_actor.py --actor BIN --pack etl/sim/sim_HOB.json.gz --decks TRAIN --work DIR
python train.py --actor BIN --pack etl/sim/sim_HOB.json.gz --decks TRAIN \
    --eval-decks EVAL --work DIR --iters 10 --games 100 --snapshot-every 5
```

`--decks` takes comma-separated deck files. `train.py` resumes from
`DIR/state.json` and `DIR/ckpt.pt`, and writes one line per iteration to
`DIR/metrics.jsonl`.
