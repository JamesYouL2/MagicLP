#!/bin/bash
# E34 belief data: selfplay --hands on pool-all (train) and heldout-64 (transfer).
K=$HOME/work/runs/kits/f1a18443d-d7e732070
R=$HOME/work/runs
B=$K/target/release/examples/mlp_actor.exe
P=$K/etl/sim/sim_FRA.json.gz
N=$R/magiclp/magiclp-6.bin
mkdir -p $R/e34 && cd $R/e34
$B selfplay --pack $P --decks $R/e11/decks/pool-all.json --net $N --games 3000 --seed 1241000000 \
  --workers 16 --hands 15 --hands-frac 0.5 --out train > train.json 2> train.err
echo "train done $?" >> data.log
$B selfplay --pack $P --decks $R/e11/decks/heldout-64.json --net $N --games 600 --seed 1251000000 \
  --workers 16 --hands 15 --hands-frac 0.5 --out heldout > heldout.json 2> heldout.err
echo "heldout done $?" >> data.log
