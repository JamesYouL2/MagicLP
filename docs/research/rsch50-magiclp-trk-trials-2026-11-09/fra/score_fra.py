"""Score the FRA MagicLP tier table against 17Lands human results, beside the
prior and the Deep columns of the four FRA tables the app shipped, using
RSCH-48's exact human set (PremierDraft IWD, >= 500 games each side) and its
helpers. Paired bootstrap (2,000 resamples) of MagicLP minus each source.
usage: python .scratch/mlp-fra/score_fra.py <magiclp tiers.json> [out.json] [grade policy if the table names none]"""
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ml.replay_baseline.sim_vs_human import rates, spearman  # noqa: E402

TABLES = ["fra-tiers-slate-v4-2026-09-20-e149-c1", "fra-tiers-slate-v5b-2026-10-04-e149",
          "fra-tiers-slate-v5b-2026-10-18-e176", "fra-tiers-slate-v5b-2026-10-24-e184"]
prior = json.loads((ROOT / "docs/research/day0-attributes-2026-10-30/day0-FRA.json").read_text(encoding="utf-8"))["cards"]
prior = {n: (v["score"] if isinstance(v, dict) else v) for n, v in prior.items()}
H = json.loads((ROOT / "docs/research/rsch37-fra-human-pod-2026-10-21/human-FRA-PremierDraft.json").read_text(encoding="utf-8"))["cards"]
human = {n: rates(r)[1] for n, r in H.items() if min(r["games_in_hand"], r["games_unseen"]) >= 500 and rates(r)}

mlp_tab = json.load(open(sys.argv[1], encoding="utf-8"))
grade = mlp_tab.get("graded_by") or (sys.argv[3] if len(sys.argv) > 3 else "deep-format-v18")
mlp = {c["printed_name"].split(" // ")[0]: c["evaluator_effect_pp"][grade] for c in mlp_tab["cards"]
       if not c.get("land_slot") and c["evaluator_effect_pp"].get(grade) is not None}

deeps = {}
for ver in TABLES:
    art = json.load(gzip.open(ROOT / f"etl/tiers/sim-tiers_FRA_PremierDraft_{ver}.json.gz", "rt", encoding="utf-8"))
    dpol = [e["policy_id"] for e in art["panel"] if e["label"] == "Deliberate"][0]
    deeps[ver] = {c["printed_name"].split(" // ")[0]: e["effect_pp"] for c in art["cards"]
                  for e in c.get("evaluators", []) if e["policy_id"] == dpol and e.get("effect_pp") is not None}

names = sorted(set(mlp) & set(prior) & set(human) & set.intersection(*(set(d) for d in deeps.values())))
h = [human[n] for n in names]
src = {"MagicLP": [mlp[n] for n in names], "prior": [prior[n] for n in names],
       **{f"Deep {v[-4:]}": [deeps[v][n] for n in names] for v in TABLES}}
rnd = random.Random(7)
boots = [[rnd.randrange(len(names)) for _ in names] for _ in range(2000)]


def diff(a, b):
    d = sorted(spearman([a[i] for i in s], [h[i] for i in s]) - spearman([b[i] for i in s], [h[i] for i in s]) for s in boots)
    return [round(d[50], 3), round(d[1949], 3)]


report = {"cards": len(names), "graded_by": grade,
          "rho_vs_human": {k: round(spearman(v, h), 3) for k, v in src.items()},
          "magiclp_minus_95": {k: diff(src["MagicLP"], v) for k, v in src.items() if k != "MagicLP"},
          "magiclp_vs": {k: round(spearman(src["MagicLP"], v), 3) for k, v in src.items() if k != "MagicLP"}}
print(json.dumps(report, indent=1))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
