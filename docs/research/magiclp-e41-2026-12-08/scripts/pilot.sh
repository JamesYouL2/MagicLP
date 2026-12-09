#!/bin/bash
# pilot.sh: E41 sequence-search pilot vs raw MagicLP-7, local (5 workers), one arm at a time.
# Usage: pilot.sh PACK DECKS NET ACTOR. PACK = DeckLogic d5cfce40a etl/sim/sim_FRA.json.gz,
# DECKS = e11/decks/heldout-64.json, NET = magiclp/magiclp-7.bin, ACTOR = target/release/mlp_actor.
# The 20-pair pilot ran before the FOLLOW field existed; its sa/sc/sm/sv are the `f` specs below.
P=$1; D=$2; N=$3; T=$4; S=1411000000
ev() { $T eval --pack $P --decks $D --knowledge format-pool-v1 --a "$2:$N" --b "mlp:$N" \
  --seed $S --pairs $3 --limit $3 --workers 5 --out $1 > $1.log 2>&1; }
ev pilot-m6  msearch:6:8:16:1:0.99 20
ev pilot-m10 msearch:10:8:16:1:0.99 20
ev pilot-sa  mseq:all:p:f:4:8:8:6:8:16:1:0.99 20
ev pilot-sc  mseq:combat:p:f:4:8:8:6:8:16:1:0.99 20
ev pilot-sm  mseq:main:p:f:4:8:8:6:8:16:1:0.99 20
ev pilot-sv  mseq:all:v:f:4:8:8:6:8:16:1:0.99 20
ev p80-m6    msearch:6:8:16:1:0.99 80
ev p80-saf   mseq:all:p:f:4:8:8:6:8:16:1:0.99 80
ev p80-sar   mseq:all:p:r:4:8:8:6:8:16:1:0.99 80
ev p80-safc  mseq:all:p:fc:4:8:8:6:8:16:1:0.99 80
ev p80-sarc  mseq:all:p:rc:4:8:8:6:8:16:1:0.99 80
python3 $(dirname $0)/pair.py p80-m6 p80-saf p80-sar p80-safc p80-sarc \
  p80-saf:p80-m6 p80-sar:p80-m6 p80-safc:p80-m6 p80-sarc:p80-m6
