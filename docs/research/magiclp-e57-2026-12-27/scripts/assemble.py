"""One match report from singles.py's per-pair reports. A pair that could not be played counts as two draws at the cap."""
import json,os,sys
R=os.path.expanduser("~/work/runs"); sys.path.insert(0,os.path.expanduser("~/work/MagicLP-e58/ml/mlp_selfplay"))
def add(a,b):
    for k,v in b.items():
        if isinstance(v,dict): add(a.setdefault(k,{}),v)
        else: a[k]=a.get(k,0)+v
for s in sys.argv[1:]:
    ref=json.load(open(f"{R}/e56/evals/even-{s}.json")); t={}; pg=[]; un=[]; wall=0; head=None
    for k in range(2000):
        f=f"{R}/soupkill/{s}/{k}.json"
        if not os.path.exists(f):
            un.append(k); pg.append({"a_score":[.5,.5],"capped":[True,True],"decks":ref["pair_games"][k]["decks"],"turns":[0,0]}); add(t,{"games":2,"capped":2}); continue
        d=json.load(open(f)); g=d["pair_games"][0]; i,h=ref["pair_games"][k]["decks"]; assert g["decks"]==[0,1]
        g["decks"]=[i,h]; pg.append(g); add(t,d["totals"]); wall+=d["wall_s"]; head=head or d
        assert all(d[q]==head[q] for q in("engine","pack_checksum","a","b","encoder","mode"))
    assert head["pack_checksum"]==ref["pack_checksum"] and head["encoder"]==ref["encoder"] and head["b"]==ref["b"] and len(un)<=5,un
    ps=[sum(g["a_score"])/2 for g in pg]; m=sum(ps)/2000; se=(sum((x-m)**2 for x in ps)/1999/2000)**.5
    out=dict(head,pair_games=pg,pair_scores=ps,score=m,paired_se=se,pairs=2000,totals=t,wall_s=wall,assembled="one process per pair",unplayed=un)
    assert t["games"]==4000
    json.dump(out,open(f"{R}/e56-soup-deep/evals/soup-{s}.json","w")); print(s,m,round(se,5),"unplayed",un,"capped",t["capped"])
