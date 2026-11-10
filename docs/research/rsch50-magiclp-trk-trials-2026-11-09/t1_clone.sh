# Trial 1: clone Deep v20 on the 20 TRK candidate decks (name-bound), then score vs Deep.
set -e
cd /c/Users/tom/Documents/GitHub/DeckLogic
PY="$USERPROFILE/.venvs/decklogic-mlp/Scripts/python.exe"  # CUDA torch venv kept OUTSIDE the checkout: one inside it overflows the gate's git status --ignored
W=.scratch/mlp-trk/t1
ACT="C:/Users/tom/Documents/GitHub/DeckLogic/target/release/examples/mlp_actor.exe"
PACK=etl/sim/sim_TRK.json.gz
DECKS=.scratch/mlp-trk/trk-pop20.json
mkdir -p $W
date
$PY ml/mlp_selfplay/card_features.py --pack $PACK --out $W/cardfeat.npz
$PY ml/mlp_selfplay/bc.py --actor $ACT --pack $PACK --decks $DECKS --work $W --teacher deep-format-v20 --knowledge format-pool-v1 \
  --games 20000 --per-shard 500 --epochs 6 --seed 101 --card-features $W/cardfeat.npz --delta-decay 1.0 \
  --device cuda --workers 12 --threads 4 --emb 64 --obj 128 --trunk 512 --head 256
date
$ACT eval --pack $PACK --decks $DECKS --a mlp:$W/bc-ep6.bin --b deep-format-v20 --knowledge format-pool-v1 --workers 12 --pairs 500 --limit 500 --seed 810000001 --out $W/eval-clone-vs-deep
date
