"""Plays jobs.json's matches in order, one at a time on 6 workers. Rerun to resume; a finished match is kept."""
import json, os, subprocess, sys, time
D = os.path.expanduser("~/magiclp-e57-2026-12-27"); S = os.path.expanduser("~/magiclp-soup-2026-12-26")
A = os.path.expanduser("~/MagicLP-e55/kits/f4a706780-898338479/target/release/examples/mlp_actor.exe")
j = json.load(open(D + "/jobs.json")); bad = 0
for i, m in enumerate(j["matches"]):
    o = f"{D}/out/{m['part']}.{m['a']}.vs.{m['b']}@{m['set']}"
    if os.path.exists(o + ".json"): continue
    r = subprocess.run([A, "eval", "--pack", f"{S}/packs/sim_{m['set']}.json.gz", "--decks", f"{S}/pods/{m['set']}.json", "--a", f"mlp:{D}/nets/{m['a']}@{m['set']}.bin",
        "--b", f"mlp:{D}/nets/{m['b']}@{m['set']}.bin", "--knowledge", "format-pool-v1", "--workers", "6", "--pairs", str(m["pairs"]), "--limit", str(m["pairs"]),
        "--seed", str(j["seed"]), "--out", o], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode or not os.path.exists(o + ".json"): bad += 1; print("FAIL", m, r.stderr[-300:], flush=True)
    if i % 40 == 0: print(time.strftime("%H:%M"), i, "of", len(j["matches"]), flush=True)
print("done, failed:", bad)
sys.exit(bool(bad))
