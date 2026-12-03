#!/bin/bash
# tm.sh: clean timing, one spec at a time, 16 workers, first 100 pairs of seed 1201000000
cd $HOME/work/runs/e32s
N=$HOME/work/runs/magiclp/magiclp-6.bin
for s in t5:4:32:16:1:0.95 k6w4:6:4:16:1:0.99 k4w8:4:8:16:1:0.99 k6w8:6:8:16:1:0.99 k6w16:6:16:16:1:0.99; do
  ./ev.sh tm-${s%%:*} msearch:${s#*:}:$N mlp:$N 1201000000 100 16
done
./ev.sh tm-raw mlp:$N mlp:$N 1201000000 100 16
echo done > tm.done
