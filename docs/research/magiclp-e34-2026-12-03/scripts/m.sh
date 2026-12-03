#!/bin/bash
# m.sh: E34's matches on seed 1261000000 (heldout-64, mirrored deals), one at a time on 16 workers.
# Honest msearch, the belief at R=4 and R=8, and the oracle hand (the ceiling), each against raw
# magiclp-6 (2,000 pairs) and Deep v26 (1,000 pairs).
cd $HOME/work/runs/e34
N=$HOME/work/runs/magiclp/magiclp-6.bin
B=$HOME/work/runs/e34/belief.bin
S=1261000000
./ev.sh r-honest msearch:6:8:16:1:0.99:$N mlp:$N $S 2000 16
./ev.sh r-b4 msearch-belief:4:6:8:16:1:0.99:$B:$N mlp:$N $S 2000 16
./ev.sh r-b8 msearch-belief:8:6:8:16:1:0.99:$B:$N mlp:$N $S 2000 16
./ev.sh r-hand msearch-hand:6:8:16:1:0.99:$N mlp:$N $S 2000 16
./ev.sh d-honest msearch:6:8:16:1:0.99:$N deep-format-v26 $S 1000 16
./ev.sh d-b4 msearch-belief:4:6:8:16:1:0.99:$B:$N deep-format-v26 $S 1000 16
./ev.sh d-hand msearch-hand:6:8:16:1:0.99:$N deep-format-v26 $S 1000 16
echo done > m.done
