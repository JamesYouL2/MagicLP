#!/bin/bash
# sp.sh OUTDIR SPEC GAMES SEED FIRST_ID WORKERS: searchplay with magiclp-6 (kit c954c7f, logs v1)
K=$HOME/work/runs/kits/f1a18443d-c954c7feb
R=$HOME/work/runs
mkdir -p $1 && cd $1
$K/target/release/examples/mlp_actor.exe searchplay --pack $K/etl/sim/sim_FRA.json.gz \
  --decks $R/e11/decks/heldout-64.json --knowledge format-pool-v1 \
  --net $R/magiclp/magiclp-6.bin --spec $2 --games $3 --seed $4 --first-id $5 --workers $6 --out sp-$5 > sp-$5.log 2>&1
echo "done $?" >> sp-$5.log
