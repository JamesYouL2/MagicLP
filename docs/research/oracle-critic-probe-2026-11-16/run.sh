#!/bin/bash
# Oracle-critic probe: 4000 MagicLP self-play games (40 shards of 100), features, then fits.
set -euo pipefail
W=/home/james/work/runs
P=$W/oracle-probe
K=$W/kits/b0be6af0b-ce7b8a014
PY=/home/james/work/venv/bin/python
mkdir -p $P/shards $P/feat
for k in $(seq 0 199); do
  f=$P/feat/s$k.npz
  [ -f $f ] && continue
  $K/target/release/examples/mlp_actor.exe selfplay --pack $K/etl/sim/sim_FRA.json.gz --decks $W/e11/decks/pool-all.json \
    --workers 16 --net $W/magiclp/magiclp-2.bin --games 100 --seed 9100 --first-id $((k*100)) --out $P/shards/s$k
  OMP_NUM_THREADS=8 $PY $P/extract.py --repo $P/repo --net $W/magiclp/magiclp-2.bin --shard $P/shards/s$k.bin --out $f
  rm $P/shards/s$k.bin
done
OMP_NUM_THREADS=16 $PY $P/fit.py --out $P/report.json $P/feat/s*.npz
echo done
