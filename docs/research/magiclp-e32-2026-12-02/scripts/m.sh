#!/bin/bash
# m.sh: cheaper search specs vs raw magiclp-6 on E30 confirmation pairs (seed 1201000000)
cd $HOME/work/runs/e32s
N=$HOME/work/runs/magiclp/magiclp-6.bin
S=1201000000
./ev.sh r-t5   msearch:4:32:16:1:0.95:$N mlp:$N $S 400 8 &
./ev.sh m1-k6w4 msearch:6:4:16:1:0.99:$N mlp:$N $S 400 8 &
wait
./ev.sh m2-k6w8 msearch:6:8:16:1:0.99:$N mlp:$N $S 400 8 &
./ev.sh m3-k4w8 msearch:4:8:16:1:0.99:$N mlp:$N $S 400 8 &
wait
./ev.sh m4-k6w16 msearch:6:16:16:1:0.99:$N mlp:$N $S 400 16
echo done > m.done
