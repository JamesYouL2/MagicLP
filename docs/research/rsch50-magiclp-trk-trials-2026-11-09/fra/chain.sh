# FRA test chain after the clone: PPO -> evals -> sampled MagicLP slate -> tiers.
set -e
cd /c/Users/tom/Documents/GitHub/DeckLogic
PY="$USERPROFILE/.venvs/decklogic-mlp/Scripts/python.exe"  # CUDA torch venv kept OUTSIDE the checkout: one inside it overflows the gate's git status --ignored
R="C:/Users/tom/Documents/GitHub/DeckLogic"
ACT="$R/target/release/examples/mlp_actor.exe"
PACK="$R/etl/sim/sim_FRA.json.gz"
HUMAN="$R/docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json"
CUR10="$R/docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
DECKS="$HUMAN,$R/.scratch/mlp-fra/fra-arm-decks.json,$R/.scratch/mlp-fra/fra-funnel16.json"
W=.scratch/mlp-fra/t2
while [ ! -f .scratch/mlp-fra/t1/eval-clone-vs-deep-curated10.json ]; do sleep 30; done
date; echo "== PPO"
$PY ml/mlp_selfplay/train.py --actor "$ACT" --pack "$PACK" --decks "$DECKS" --eval-decks "$CUR10" --work $W \
  --init .scratch/mlp-fra/t1/bc.pt --card-features .scratch/mlp-fra/t1/cardfeat.npz --delta-decay 1.0 \
  --iters 360 --games 200 --workers 28 --threads 4 --device cuda --seed 31 --snapshot-every 60 \
  --probe-pairs 200 --rate-pairs 200 --eta 0.1 --kl-target 0.01 --kl-stop 0 --lr-max 0.0003 \
  --gauntlet deep-format-v20@format-pool-v1
date; echo "== evals"
for s in 180 360; do
  "$ACT" eval --pack "$PACK" --decks "$CUR10" --a mlp:$W/pool/snap-000$s.bin --b deep-format-v20 --knowledge format-pool-v1 --workers 28 --pairs 500 --limit 500 --seed 730000001 --out $W/eval-snap$s-vs-deep-curated10
done
"$ACT" eval --pack "$PACK" --decks "$R/.scratch/mlp-fra/fra-arm-decks.json" --a mlp:$W/pool/snap-000360.bin --b deep-format-v20 --knowledge format-pool-v1 --workers 28 --pairs 500 --limit 500 --seed 731000001 --out $W/eval-snap360-vs-deep-arms
date; echo "== slate"
$PY - <<'PYEOF'
import json
c=json.load(open('.scratch/mlp-fra/config-base.json',encoding='utf-8'))
w="C:/Users/tom/Documents/GitHub/DeckLogic/.scratch/mlp-fra/t2/pool/"
pk="@C:/Users/tom/Documents/GitHub/DeckLogic/etl/sim/sim_FRA.json.gz"
c['policy_panel']=[f"mlp-v3s@{w}snap-000180.bin{pk}",f"mlp-v3s@{w}snap-000360.bin{pk}"]
c['config_id']='fra-magiclp-t2-sampled-v213'
c['resource_budget']['max_workers']=28
json.dump(c,open('.scratch/mlp-fra/slate-config.json','w',encoding='utf-8'),indent=1)
PYEOF
"C:/Users/tom/Documents/GitHub/DeckLogic-mlpseat/target/release/simcli.exe" rsch17-evaluate --pack etl/sim/sim_FRA.json.gz --setlist src-tauri/sim/cards/FRA/setlist.json \
  --config .scratch/mlp-fra/slate-config.json --out-dir .scratch/mlp-fra/slate --source-commit $(git rev-parse --short=9 HEAD) \
  --workers 28 --task-wall-budget-secs 600 --artifact-version fra-magiclp-t2 > .scratch/mlp-fra/slate.log 2>&1
date; echo "== tiers"
python docs/research/rsch40-fra-slate-v5/population_reliability.py .scratch/mlp-fra/slate/ledger.json | tee .scratch/mlp-fra/rel.txt
gzip -dc etl/sim/sim_FRA.json.gz > .scratch/mlp-fra/sim_FRA.json
target/release/simresearch.exe rsch23-tiers --ledger .scratch/mlp-fra/slate/ledger.json --pack .scratch/mlp-fra/sim_FRA.json \
  --grade-policy "mlp-v3s@C:/Users/tom/Documents/GitHub/DeckLogic/.scratch/mlp-fra/t2/pool/snap-000360.bin@C:/Users/tom/Documents/GitHub/DeckLogic/etl/sim/sim_FRA.json.gz" \
  --out .scratch/mlp-fra/tiers.json --markdown .scratch/mlp-fra/tiers.md | tail -3
date; echo "CHAIN DONE"
