#!/usr/bin/env bash
# MagicLP-in-phase matchups. Each job line: name agentA agentB pairs seed
cd ~/work/phase
echo 1000 > /proc/self/oom_score_adj
mkdir -p adapter_out
B=./target/server-release/mlp-adapter
W=$HOME/work/runs/magiclp/magiclp-5.bin
date -u
cat > adapter_jobs.txt <<'J'
mlp_med_0 mlp ai:Medium 25 10000
mlp_med_1 mlp ai:Medium 25 20000
mlp_med_2 mlp ai:Medium 25 30000
mlp_med_3 mlp ai:Medium 25 40000
rnd_med_0 rnd ai:Medium 25 10000
rnd_med_1 rnd ai:Medium 25 20000
rnd_med_2 rnd ai:Medium 25 30000
rnd_med_3 rnd ai:Medium 25 40000
mlp_hard_0 mlp ai:Hard 15 50000
mlp_hard_1 mlp ai:Hard 15 60000
mlp_hard_2 mlp ai:Hard 15 70000
mlp_hard_3 mlp ai:Hard 15 80000
mlp_rnd_0 mlp rnd 25 90000
mlp_rnd_1 mlp rnd 25 95000
mlp_random_0 mlp random 20 99000
J
export B W
xargs -P 8 -L 1 bash -c 'nice -n 5 $B client/public heldout64_names.json fra_vocab.json $W $1 $2 $3 $4 Medium 300 > adapter_out/$0.jsonl 2> adapter_out/$0.log; echo "job $0 exit $?"' < adapter_jobs.txt
date -u
echo ALLDONE
