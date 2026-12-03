#!/bin/bash
# ev.sh NAME A B SEED PAIRS WORKERS: one eval in ~/work/runs/e35 (kit d5cfce40a-dc0c4d6d1: sim-engine-v431, Deep v67)
K=$HOME/work/runs/kits/d5cfce40a-dc0c4d6d1
R=$HOME/work/runs
cd $R/e35
$K/target/release/examples/mlp_actor.exe eval --pack $K/etl/sim/sim_FRA.json.gz \
  --decks $R/e11/decks/heldout-64.json --knowledge format-pool-v1 \
  --a "$2" --b "$3" --seed $4 --pairs $5 --limit $5 --workers $6 --out $1 > $1.log 2>&1
echo "done $?" >> $1.log
