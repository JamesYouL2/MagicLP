#!/bin/bash
# m.sh: E35 baseline on sim-engine-v431 (seed 1271000000, heldout-64, mirrored deals), one at a time on 16 workers.
cd $HOME/work/runs/e35
N=$HOME/work/runs/magiclp/magiclp-6.bin
S=1271000000
./ev.sh raw-v67 mlp:$N deep-format-v67 $S 2000 16
./ev.sh raw-v26 mlp:$N deep-format-v26 $S 2000 16
./ev.sh search-v67 msearch:6:8:16:1:0.99:$N deep-format-v67 $S 1000 16
./ev.sh search-raw msearch:6:8:16:1:0.99:$N mlp:$N $S 1000 16
echo done > m.done
