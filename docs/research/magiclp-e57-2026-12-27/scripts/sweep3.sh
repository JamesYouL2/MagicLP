#!/bin/bash
S=$HOME/magiclp-soup-2026-12-26; O=$S/sweep-r5; A=$HOME/MagicLP-e55/kits/f4a706780-898338479/target/release/examples/mlp_actor.exe
for t in n3-w1 n3-w5 n3-w2 n3-w3; do for s in FRA HOB ECL TMT MSH TLA SOS TRK TDM FDN DFT EOE FIN OM1; do o=$O/$t-$s; [ -f $o.json ] && continue
 $A eval --pack $S/packs/sim_$s.json.gz --decks $S/pods/$s.json --a mlp:$S/sweep/$t/$s.bin --b mlp:$S/sweep/n1-w1/$s.bin --knowledge format-pool-v1 --workers 6 --pairs 1000 --limit 1000 --seed 770000000 --out $o >/dev/null || { echo FAIL $t $s; exit 1; }; done
 python3 -c "
import json,glob
r=[json.load(open(f)) for f in sorted(glob.glob('$O/$t-*.json'))]; n=len(r)
print('$t',n,'%.4f +- %.4f'%(sum(x['score'] for x in r)/n,sum(x['paired_se']**2 for x in r)**.5/n),flush=True)"; done
