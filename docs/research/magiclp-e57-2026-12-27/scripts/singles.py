"""One process per pair, same games as the soup match on one set, with a memory cap, to find the pair that eats memory."""
import json,os,subprocess,sys,resource,time
from concurrent.futures import ThreadPoolExecutor
s=sys.argv[1]; H=os.path.expanduser("~"); R=H+"/work/runs"; O=f"{R}/soupkill/{s}"; os.makedirs(O,exist_ok=True)
B=R+"/kits/f4a706780-898338479/target/release/examples/mlp_actor.exe"
pods=json.load(open(f"{R}/e55-decks/{s.lower()}-heldout-64.json")); pods=pods if isinstance(pods,list) else pods["decks"]
n=len(pods); P=[(i,h) for i in range(n) for h in range(i+1,n)]; N=len(P); CAP=2<<30
ref=json.load(open(f"{R}/e56/evals/even-{s}.json"))["pair_games"]
def cap(): resource.setrlimit(resource.RLIMIT_AS,(CAP,CAP))
def run(k):
    o=f"{O}/{k}"
    if os.path.exists(o+".json"): return
    i,h=ref[k]["decks"]; json.dump([pods[i],pods[h]]+[x for q,x in enumerate(pods) if q not in(i,h)],open(o+".decks","w")); t=time.time()
    try: r=subprocess.run(["nice","-n","10",B,"eval","--pack",f"{H}/work/e55-pin/decklogic/etl/sim/sim_{s}.json.gz","--decks",o+".decks","--a",f"mlp:{R}/e56-soup-deep/nets/{s}.bin","--b","deep-format-v100","--knowledge","format-pool-v1","--workers","1","--pairs","1","--limit","1","--seed",str(1621000000+k*N),"--out",o],stdout=subprocess.DEVNULL,stderr=open(o+".err","w"),timeout=600,preexec_fn=cap).returncode
    except subprocess.TimeoutExpired: r="timeout"
    os.remove(o+".decks"); dt=time.time()-t
    if r!=0 or dt>120: print("ODD",k,(i,h),"rc",r,f"{dt:.0f}s",flush=True)
    if r==0: os.remove(o+".err")
ks=[int(x) for x in sys.argv[2:]] or range(2000)
with ThreadPoolExecutor(16) as e: list(e.map(run,ks))
print("done",len([f for f in os.listdir(O) if f.endswith(".json")]),flush=True)
