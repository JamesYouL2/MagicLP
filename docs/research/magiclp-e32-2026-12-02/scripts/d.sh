#!/bin/bash
# d.sh: cheaper specs vs Deep v26 on E30 confirmation pairs (seed 1201000000)
cd $HOME/work/runs/e32s
N=$HOME/work/runs/magiclp/magiclp-6.bin
S=1201000000
./ev.sh d-k6w8  msearch:6:8:16:1:0.99:$N deep-format-v26 $S 400 6 &
./ev.sh d-k6w16 msearch:6:16:16:1:0.99:$N deep-format-v26 $S 400 6 &
wait
echo done > d.done
