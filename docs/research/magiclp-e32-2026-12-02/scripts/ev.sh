#!/bin/bash
# ev.sh NAME A B SEED PAIRS WORKERS: one eval in ~/work/runs/e32s (fast kit 10e4a94)
K=$HOME/work/runs/kits/f1a18443d-10e4a94b0
R=$HOME/work/runs
cd $R/e32s
$K/target/release/examples/mlp_actor.exe eval --pack $K/etl/sim/sim_FRA.json.gz \
  --decks $R/e11/decks/heldout-64.json --knowledge format-pool-v1 \
  --a "$2" --b "$3" --seed $4 --pairs $5 --limit $5 --workers $6 --out $1 > $1.log 2>&1
echo "done $?" >> $1.log
