# FRA slate inputs regenerated on the current pack (MagicLP FRA test, 2026-11-09).
set -e
cd /c/Users/tom/Documents/GitHub/DeckLogic
S=target/release/simcli.exe
W=.scratch/mlp-fra/slate-work
P=etl/sim/sim_FRA.json.gz
L=src-tauri/sim/cards/FRA/setlist.json
H=$(git rev-parse --short=9 HEAD)
mkdir -p $W/pools $W/holdout $W/populations
date
$S rsch12-sealed-pool --pack $P --setlist $L --seed 4000000000 --pools 400 --out-dir $W/pools | tail -1
$S rsch12-sealed-pool --pack $P --setlist $L --seed 4050000000 --pools 2 --out-dir $W/holdout | tail -1
for i in 0 1; do
  $S rsch12-funnel --pack $P --pool $W/holdout/pool-FRA-seed405000000$i.json --policy heuristic-activate-v23 \
    --deal-model arena-like-bo1-three-candidate-land-distance-v1 --seed 406000000$i --self-panel 6 \
    --samples 400 --survivors 8 --refine-steps 20 --finalists 8 --workers 28 --source-commit $H \
    --out $W/populations/funnel-$i.json --finalists-out $W/populations/pod-$i.json | tail -1
done
date
