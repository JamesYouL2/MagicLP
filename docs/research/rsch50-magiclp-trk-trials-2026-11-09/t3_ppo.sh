# Trial 3: PPO continued from t2 iteration 120 on the slate funnel decks + the 20 candidate decks.
cd /c/Users/tom/Documents/GitHub/DeckLogic
PY="$USERPROFILE/.venvs/decklogic-mlp/Scripts/python.exe"  # CUDA torch venv kept OUTSIDE the checkout: one inside it overflows the gate's git status --ignored
R="C:/Users/tom/Documents/GitHub/DeckLogic"
W=.scratch/mlp-trk/t3
mkdir -p $W
date
$PY ml/mlp_selfplay/train.py --actor "$R/target/release/examples/mlp_actor.exe" --pack "$R/etl/sim/sim_TRK.json.gz" \
  --decks "$R/.scratch/mlp-trk/trk-funnel16.json,$R/.scratch/mlp-trk/trk-pop20.json" --eval-decks "$R/.scratch/mlp-trk/trk-funnel16.json" --work $W \
  --init .scratch/mlp-trk/t2/plain-120.pt --card-features .scratch/mlp-trk/t1/cardfeat.npz --delta-decay 1.0 \
  --iters 120 --games 200 --workers 28 --threads 4 --device cuda --seed 47 --snapshot-every 20 \
  --probe-pairs 200 --rate-pairs 200 --eta 0.1 --kl-target 0.01 --kl-stop 0 --lr-max 0.0003 \
  --gauntlet deep-format-v20@format-pool-v1
date
