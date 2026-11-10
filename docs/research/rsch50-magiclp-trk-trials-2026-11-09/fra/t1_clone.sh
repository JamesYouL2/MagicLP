# FRA test: clone Deep v20 on the 96 human trophy decks + the slate's 1720 arm decks + 16 funnel opponents.
set -e
cd /c/Users/tom/Documents/GitHub/DeckLogic
PY="$USERPROFILE/.venvs/decklogic-mlp/Scripts/python.exe"  # CUDA torch venv kept OUTSIDE the checkout: one inside it overflows the gate's git status --ignored
R="C:/Users/tom/Documents/GitHub/DeckLogic"
W=.scratch/mlp-fra/t1
ACT="$R/target/release/examples/mlp_actor.exe"
PACK="$R/etl/sim/sim_FRA.json.gz"
DECKS="$R/docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json,$R/.scratch/mlp-fra/fra-arm-decks.json,$R/.scratch/mlp-fra/fra-funnel16.json"
date
$PY ml/mlp_selfplay/bc.py --actor "$ACT" --pack "$PACK" --decks "$DECKS" --work $W --teacher deep-format-v20 --knowledge format-pool-v1 \
  --games 40000 --per-shard 500 --epochs 6 --seed 101 --card-features $W/cardfeat.npz --delta-decay 1.0 \
  --device cuda --workers 28 --threads 4 --emb 64 --obj 128 --trunk 512 --head 256
date
"$ACT" eval --pack "$PACK" --decks "$R/docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json" --a mlp:$W/bc-ep6.bin --b deep-format-v20 --knowledge format-pool-v1 --workers 28 --pairs 500 --limit 500 --seed 730000001 --out $W/eval-clone-vs-deep-curated10
date
