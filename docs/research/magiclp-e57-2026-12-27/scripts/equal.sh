#!/bin/bash
# Averages of short runs against each long run at equal machine time. 500 pairs a set per reference, tracking seed.
S=$HOME/magiclp-soup-2026-12-26; O=$S/equal-out; A=$HOME/MagicLP-e55/kits/f4a706780-898338479/target/release/examples/mlp_actor.exe
S14="FRA HOB ECL TMT MSH TLA SOS TRK TDM FDN DFT EOE FIN OM1"; S6="FRA HOB ECL TMT MSH TLA"
m() { t=$1; shift; r=$1; shift; for s in "$@"; do o=$O/$t.vs.$r.$s; [ -f $o.json ] && continue
 $A eval --pack $S/packs/sim_$s.json.gz --decks $S/pods/$s.json --a mlp:$S/equal/$t/$s.bin --b mlp:$S/equal/$r/$s.bin --knowledge format-pool-v1 --workers 6 --pairs 500 --limit 500 --seed 770000000 --out $o >/dev/null || { echo FAIL $t $r $s; exit 1; }; done; }
rep() { python3 - "$O" "$1" <<'P'
import json,glob,sys,statistics as st,collections
O,t=sys.argv[1:]; d=collections.defaultdict(dict)
for f in glob.glob(f"{O}/{t}.vs.*.json"):
    _,r,s=f.split("/")[-1][:-5].replace(".vs.",".",1).split(".") ; d[r][s]=json.load(open(f))
def ms(x): return st.mean(x),st.variance(x)/len(x)
for r in sorted(d):
    q=[ms(v["pair_scores"]) for v in d[r].values()]; print(t,"vs",r,len(q),"%.4f +- %.4f"%(sum(a for a,_ in q)/len(q),sum(b for _,b in q)**.5/len(q)),flush=True)
ss=sorted(set.intersection(*[set(v) for v in d.values()])); q=[ms([st.mean(z) for z in zip(*[d[r][s]["pair_scores"] for r in d])]) for s in ss]
print(t,"vs all",len(d),"long runs: %.4f +- %.4f"%(sum(a for a,_ in q)/len(q),sum(b for _,b in q)**.5/len(q)),{s:round(a,3) for s,(a,_) in zip(ss,q)},"invalid/errors",sum(v["totals"]["invalid"]+v["totals"]["errors"] for x in d.values() for v in x.values()),flush=True)
P
}
for r in e56-even-r6 e56-weak-r6 e56-improving-r6; do m e56-soup3-r2 $r $S14 || exit 1; done; rep e56-soup3-r2
for r in e53-nodeep-r8 e53-deep20-r8 e53-deep10-r8 e53-deep30-r8; do m e53-soup4-r2 $r $S6; done; rep e53-soup4-r2
for r in e56-even-r3 e56-weak-r3 e56-improving-r3; do m e56-soup3-r1 $r $S14; done; rep e56-soup3-r1
