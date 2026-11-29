#!/usr/bin/env bash
# Self-play cost on both engines, and a rerun of the jobs that hit the re-equip loop.
# phase: MagicLP-5 sampling on both seats (mlps vs mlps, nomirror), one thread per job.
# DeckLogic: E27's actor in selfplay mode, one worker, the same held-out decks.
cd ~/work/phase
echo 1000 > /proc/self/oom_score_adj
mkdir -p sp_out
B=./target/server-release/mlp-adapter
W=$HOME/work/runs/magiclp/magiclp-5.bin
K=$HOME/work/runs/kits/f1a18443d-18e7a74f6
date -u
nice -n 5 $K/target/release/examples/mlp_actor.exe selfplay --pack $K/etl/sim/sim_FRA.json.gz \
  --decks $HOME/work/runs/e11/decks/heldout-64.json --net $W --games 200 --workers 1 --seed 777 \
  --out sp_out/decklogic_sp > sp_out/decklogic_sp.log 2>&1
echo "job decklogic_sp exit $?"
cat > sp_jobs.txt <<'J'
sp_phase_0 mlps mlps 25 200000 nomirror
sp_phase_1 mlps mlps 25 210000 nomirror
sp_phase_2 mlps mlps 25 220000 nomirror
sp_phase_3 mlps mlps 25 230000 nomirror
fix_med_0 mlp ai:Medium 25 10000 mirror
fix_med_1 mlp ai:Medium 25 20000 mirror
fix_rnd_1 mlp rnd 25 95000 mirror
J
export B W
# a second DeckLogic run while the phase jobs load the box the same way
(sleep 60; nice -n 5 $K/target/release/examples/mlp_actor.exe selfplay --pack $K/etl/sim/sim_FRA.json.gz \
  --decks $HOME/work/runs/e11/decks/heldout-64.json --net $W --games 400 --workers 1 --seed 778 \
  --out sp_out/decklogic_sp_loaded > sp_out/decklogic_sp_loaded.log 2>&1; echo "job decklogic_sp_loaded exit $?") &
xargs -P 7 -L 1 bash -c 'nice -n 5 $B client/public heldout64_names.json fra_vocab.json $W $1 $2 $3 $4 Medium 300 $5 > sp_out/$0.jsonl 2> sp_out/$0.log; echo "job $0 exit $?"' < sp_jobs.txt
wait
rm -f sp_out/decklogic_sp.bin sp_out/decklogic_sp_loaded.bin
date -u
echo ALLDONE
