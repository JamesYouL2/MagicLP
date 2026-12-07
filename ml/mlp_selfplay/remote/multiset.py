"""E38 driver: does training on several sets make the feature-only card embedding generalise to a held-out set?

E37 found that MagicLP-6's card rows, rebuilt from card features, recover at most 17% of the value of card
knowledge on sets it never saw. MagicLP-6 only ever trained on FRA. Here three arms continue MagicLP-6 with a
feature-only embedding (no per-card delta, train_multi.py), from the same start and with the same games per
update, E36's recipe and Deep v67 as the gauntlet:

    fra        FRA only (the control: as much training, one set)
    multi      FRA, HOB and FDN, equal game shares
    multi-ops  the same, with one more column per DeckLogic operation name of those three packs

TRK is never played in training. Every mark (plan's mark_updates updates) each arm's SWA (its last four
snapshots) is tracked: on TRK against MagicLP-6's zero-shot feature net (E37's `feat`), on FRA against
MagicLP-6, both on the tracking seed. After the last mark, the verdict matches of plans/e38.json run on its
fresh seeds and its rule is applied. Rerun to resume.

    python multiset.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
import train_multi  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e38.json"
ACTOR = "target/release/examples/mlp_actor.exe"
POD = "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
DECKS = {  # (training decks, evaluation decks); paths under the DeckLogic checkout except FRA's
    "FRA": ("e11/decks/pool-all.json", "e11/decks/heldout-64.json"),
    "HOB": ("docs/research/bot88-representative-benchmark-2026-09-01/population/hob-generated-v1.decks.json",
            "docs/research/bot94-hob-official-population-2026-09-06/population/hob-heldout-v1.decks.json"),
    "FDN": ("src-tauri/sim/cards/FDN/trophy.json", "src-tauri/sim/cards/FDN/trophy.json"),
    "TRK": (None, "bots/research/bot192/decks/trk-recipe-pod-v431.json"),
}
ARMS = {"fra": (["FRA"], "v1"), "multi": (["FRA", "HOB", "FDN"], "v1"), "multi-ops": (["FRA", "HOB", "FDN"], "ops")}
RECIPE = ["--lam", "0.9", "--lr-max", "0.0001", "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0",
          "--ref-refresh", "25"]
SEED, LATE = 31, 4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def verdict_matches(plan: dict) -> list[dict]:
    trk, fra = plan["fresh"]
    rows = []
    for a, b in (("multi", "fra"), ("multi-ops", "fra"), ("multi-ops", "multi")):
        rows.append({"set": "TRK", "a": a, "b": b, "pairs": 2000, "seed": trk})
    for arm in ARMS:
        rows += [{"set": "TRK", "a": arm, "b": f"{arm}:blank", "pairs": 2000, "seed": trk},
                 {"set": "TRK", "a": arm, "b": f"{arm}:shuffle", "pairs": 2000, "seed": trk},
                 {"set": "TRK", "a": arm, "b": "zeroshot", "pairs": 2000, "seed": trk},
                 {"set": "FRA", "a": arm, "b": f"{arm}:blank", "pairs": 2000, "seed": fra},
                 {"set": "FRA", "a": arm, "b": "magiclp6", "pairs": 2000, "seed": fra}]
    for arm in ARMS:
        rows.append({"set": "TRK", "a": arm, "b": plan["deep"], "pairs": 1000, "seed": trk})
    rows.append({"set": "TRK", "a": "zeroshot", "b": plan["deep"], "pairs": 1000, "seed": trk})
    return rows


def rule(rep: dict) -> dict:
    def get(s, a, b):
        return rep.get(f"{s}:{a}:{b}")
    out: dict = {"arms": {}}
    for arm in ARMS:
        fb, ft, fs = get("FRA", arm, f"{arm}:blank"), get("TRK", arm, f"{arm}:blank"), get("TRK", arm, f"{arm}:shuffle")
        if not (fb and ft and fs):
            continue
        v, v_se, g = fb["score"] - 0.5, fb["paired_se"], ft["score"] - 0.5
        r = g / v if v > 0 else float("nan")
        r_se = math.sqrt(ft["paired_se"] ** 2 + (r * v_se) ** 2) / v if v > 0 else float("nan")
        out["arms"][arm] = {"value_fra": v, "ratio": r, "ratio_se": r_se,
                            "beats_shuffle": fs["score"] - 0.5 > 2 * fs["paired_se"]}
    calls = {}
    for arm in ("multi", "multi-ops"):
        h = get("TRK", arm, "fra")
        if h is None or arm not in out["arms"]:
            continue
        helps = h["score"] - 0.5 > 2 * h["paired_se"]
        x = out["arms"][arm]
        works = helps and x["ratio"] >= 0.5 and x["beats_shuffle"]
        calls[arm] = "works" if works else "helps, not enough" if helps else "no"
        x["helps"] = helps
    out["calls"] = calls
    if len(calls) == 2:
        order = ["works", "helps, not enough", "no"]
        out["call"] = min(calls.values(), key=order.index)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--decklogic", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="tiny budget: 2 updates a mark, 2 marks, 4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    actor = kit / ACTOR
    packs = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in DECKS}
    train_decks = {s: (runs / d[0] if s == "FRA" else dl / d[0]) for s, d in DECKS.items() if d[0]}
    eval_decks = {s: (runs / d[1] if s == "FRA" else dl / d[1]) for s, d in DECKS.items()}
    magiclp = runs / plan["incumbent"]["path"]
    if digest(magiclp) != plan["incumbent"]["sha256"]:
        raise SystemExit(f"{magiclp} is not the plan's incumbent")
    marks, mark_updates, every = plan["marks"], plan["mark_updates"], plan["snapshot_every"]
    track_pairs, games = plan["track_pairs"], plan["games"]
    scale = 1.0
    if args.smoke:
        marks, mark_updates, every, track_pairs, games, scale = 2, 2, 1, 4, 12, 0.002
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("nets", "evals"):
        (out / sub).mkdir(exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": json.loads((kit / "manifest.json").read_text()),
              "input_sha256": {s: digest(p) for s, p in [*packs.items(), *[(f"train-{k}", v) for k, v in train_decks.items()],
                                                         *[(f"eval-{k}", v) for k, v in eval_decks.items()]]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE.parent / "train_multi.py",
                                                            HERE.parent / "card_features.py", HERE.parent / "learn.py",
                                                            HERE.parent / "train.py", HERE.parent / "transfer.py"]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"marks": {}, "reports": {}, "failed": {}}

    import torch  # noqa: E402

    def init_checkpoint() -> Path:
        path = out / "init.pt"
        if not path.exists():
            subprocess.run([str(actor), "encoder", "--pack", str(packs["FRA"]), "--decks", str(train_decks["FRA"]),
                            "--workers", "1", "--out", str(out / "encoder")], check=True, stdout=subprocess.DEVNULL)
            enc = json.loads((out / "encoder.json").read_text())["encoder"]
            header, tensors = average.read_weights(magiclp)
            shape = {n: a.shape for n, a in tensors}
            blocks, heads = int.from_bytes(header[9:13], "little"), int.from_bytes(header[13:17], "little")
            sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
                     "head": shape["v1.weight"][0],
                     "depth": 2 + sum(n.startswith("tr") and n.endswith(".weight") and int(n[2:-7]) > 2 for n in shape),
                     "attn": blocks, "heads": heads or 4}
            torch.save({"net": {n: torch.from_numpy(a.copy()) for n, a in tensors}, "sizes": sizes, "encoder": enc}, path)
        return path

    # E37's zero-shot net on TRK, and its blank, are this experiment's TRK reference.
    zs = out / "nets" / "zeroshot"
    if not (zs / "report.json").exists():
        subprocess.run([sys.executable, str(HERE.parent / "transfer.py"), "--net", str(magiclp), "--source", str(packs["FRA"]),
                        "--target", str(packs["TRK"]), "--out", str(zs)], check=True, stdout=subprocess.DEVNULL)

    def train_arm(arm: str, iters: int) -> list[dict]:
        sets, features = ARMS[arm]
        work = out / arm / "train"
        work.mkdir(parents=True, exist_ok=True)
        metrics = work / "metrics.jsonl"
        rows = [json.loads(x) for x in metrics.read_text().splitlines()] if metrics.exists() else []
        if len(rows) < iters:
            cmd = [sys.executable, "-u", str(HERE.parent / "train_multi.py"), "--actor", str(actor), "--work", str(work),
                   "--init", str(init_checkpoint()), "--eval-decks", str(kit / POD), "--features", features,
                   "--iters", str(iters), "--games", str(games), "--seed", str(SEED), "--workers", str(args.workers),
                   "--threads", str(args.workers), "--snapshot-every", str(every),
                   "--gauntlet", f"{plan['deep']}@format-pool-v1", *RECIPE]
            for s in sets:
                cmd += ["--set", f"{s}={packs[s]}:{train_decks[s]}"]
            with (out / arm / "train.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            rows = [json.loads(x) for x in metrics.read_text().splitlines()]
        return rows

    def build_nets(arm: str, mark: int, iters: int) -> dict[str, dict[str, Path]]:
        """The SWA of the arm's last LATE snapshots, folded for FRA and TRK, with TRK's blank and shuffle and FRA's
        blank. Blank rows are the mean card row of the arm's training sets."""
        sets, features = ARMS[arm]
        folder = out / "nets" / f"{arm}-k{mark:02d}"
        done = folder / "nets.json"
        if done.exists():
            return {s: {k: Path(v) for k, v in d.items()} for s, d in json.loads(done.read_text()).items()}
        folder.mkdir(parents=True, exist_ok=True)
        pool = out / arm / "train" / "pool"
        snaps = [pool / f"snap-{iters - k * every:06d}" for k in range(LATE) if iters - k * every > 0]
        w = np.mean([np.load(f"{s}-w.npz")["w"] for s in snaps], axis=0)
        columns = list(np.load(f"{snaps[0]}-w.npz")["columns"])
        ops = [c[3:] for c in columns if c.startswith("op:")]
        tables = {}
        for s in {*sets, "FRA", "TRK"}:
            with gzip.open(packs[s]) as handle:
                tables[s] = train_multi.feature_table(json.load(handle), ops) @ w
        blank_row = np.concatenate([tables[s][1:] for s in sets]).mean(0)
        header, tensors = average.average([f"{s}-FRA.bin" for s in snaps])
        trunk = [(n, a) for n, a in tensors if n != "emb.weight"]
        rng = np.random.default_rng(37)
        with gzip.open(packs["TRK"]) as handle:
            trk_cards = len(json.load(handle)["cards"])

        def write(name: str, table: np.ndarray) -> Path:
            table = table.copy()
            path = folder / f"{name}.bin"
            average.write_weights(path, header, [("emb.weight", table.astype(np.float32)), *trunk])
            return path

        def blank(table: np.ndarray) -> np.ndarray:
            b = np.repeat(blank_row[None], table.shape[0], axis=0)
            b[0] = table[0]
            return b

        trk = tables["TRK"]
        order = np.arange(trk.shape[0])
        order[1:trk_cards + 1] = 1 + rng.permutation(trk_cards)
        order[trk_cards + 1:] = trk_cards + 1 + rng.permutation(trk.shape[0] - trk_cards - 1)
        nets = {"FRA": {"feat": write("FRA-feat", tables["FRA"]), "blank": write("FRA-blank", blank(tables["FRA"]))},
                "TRK": {"feat": write("TRK-feat", trk), "blank": write("TRK-blank", blank(trk)),
                        "shuffle": write("TRK-shuffle", trk[order])}}
        write_json(done, {s: {k: str(v) for k, v in d.items()} for s, d in nets.items()})
        return nets

    def match(m: dict, nets: dict, tag: str, pairs: int) -> dict:
        def side(who: str) -> str:
            if who == "magiclp6":
                return f"mlp:{magiclp}"
            if who == "zeroshot":
                return f"mlp:{zs / 'feat.bin'}"
            arm, _, kind = who.partition(":")
            if arm in nets:
                return f"mlp:{nets[arm][m['set']][kind or 'feat']}"
            return who
        name = f"{tag}-{m['set']}-{m['a']}-vs-{m['b']}-s{m['seed']}".replace(":", "_")
        report = out / "evals" / f"{name}.json"
        if not report.exists():
            print(json.dumps({"state": "match", "tag": tag, **m, "pairs": pairs}), flush=True)
            subprocess.run([str(actor), "eval", "--pack", str(packs[m["set"]]), "--decks", str(eval_decks[m["set"]]),
                            "--a", side(m["a"]), "--b", side(m["b"]), "--knowledge", "format-pool-v1",
                            "--workers", str(args.workers), "--pairs", str(pairs), "--limit", str(pairs),
                            "--seed", str(m["seed"]), "--out", str(report.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL)
        r = json.loads(report.read_text())
        t = r["totals"]
        if r["pairs"] != pairs or t.get("games") != 2 * pairs or any(t.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise SystemExit(f"Invalid report {report}")
        return {**m, "pairs": pairs, "score": r["score"], "paired_se": r["paired_se"]}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    nets: dict = {}
    for mark in range(1, marks + 1):
        iters = mark * mark_updates
        key = str(mark)
        for arm in ARMS:
            if arm in summary["failed"]:
                continue
            print(json.dumps({"state": "training", "mark": mark, "arm": arm}), flush=True)
            rows = train_arm(arm, iters)
            if len(rows) < iters or unhealthy(rows[-1]):
                summary["failed"][arm] = {"mark": mark, "updates": len(rows)}
                continue
            nets[arm] = build_nets(arm, mark, iters)
            steady = rows[-mark_updates:]
            summary["marks"].setdefault(key, {})[arm] = {
                "decisions": sum(r["recorded"] for r in rows),
                "update_s": sum(r["wall_s"] for r in steady) / len(steady),
                "alarms": sorted({a for r in steady for a in r["alarms"]}),
                "vs_random": steady[-1].get("tier2", {}).get("vs_random")}
        for arm in nets:
            for m in ({"set": "TRK", "a": arm, "b": "zeroshot", "seed": plan["track"][0]},
                      {"set": "FRA", "a": arm, "b": "magiclp6", "seed": plan["track"][0]}):
                got = match(m, nets, f"k{mark:02d}", track_pairs)
                summary["marks"][key][arm][f"{m['set']}_vs_{m['b']}"] = {"score": got["score"], "se": got["paired_se"]}
            save()
    for m in verdict_matches(plan):
        if m["a"] not in nets and m["a"] != "zeroshot":
            continue
        got = match(m, nets, "verdict", max(1, int(m["pairs"] * scale)) if args.smoke else m["pairs"])
        summary["reports"][f"{m['set']}:{m['a']}:{m['b']}"] = got
        summary["rule"] = rule(summary["reports"])
        save()
    print(json.dumps({"state": "done", "call": summary.get("rule", {}).get("call")}), flush=True)
    return 0


def write_result(out: Path, plan: dict, summary: dict) -> None:
    lines = [f"# E38: training on several sets, TRK held out ({plan['engine']}, {plan['deep']})", "",
             "Three arms continue MagicLP-6 with a feature-only card embedding (train_multi.py): fra (FRA only), multi "
             "(FRA, HOB, FDN) and multi-ops (the same plus one column per operation name). TRK is never trained on. "
             "zeroshot is E37's MagicLP-6 feature net on TRK. Nets at each mark are the SWA of the last four snapshots.", "",
             "## Tracking (seed {:,})".format(plan["track"][0]), "",
             "| mark | arm | decisions | s/update | TRK vs zeroshot | FRA vs magiclp6 | alarms |", "|---|---|---|---|---|---|---|"]
    for mark, arms in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm, x in arms.items():
            cell = lambda k: f"{x[k]['score']:.3f} ± {x[k]['se']:.3f}" if k in x else ""  # noqa: E731
            lines.append(f"| {mark} | {arm} | {x['decisions']:,} | {x['update_s']:.1f} | {cell('TRK_vs_zeroshot')} | "
                         f"{cell('FRA_vs_magiclp6')} | {', '.join(x['alarms'])} |")
    if summary["failed"]:
        lines += ["", f"Failed arms: {summary['failed']}"]
    lines += ["", "## Verdict matches (fresh seeds {:,} TRK, {:,} FRA)".format(*plan["fresh"]), "",
              "| set | a | b | pairs | score of a |", "|---|---|---|---|---|"]
    for k, r in summary["reports"].items():
        lines.append(f"| {r['set']} | {r['a']} | {r['b']} | {r['pairs']} | {r['score']:.3f} ± {r['paired_se']:.3f} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    rr = summary.get("rule", {})
    for arm, x in rr.get("arms", {}).items():
        lines.append(f"- {arm}: card value on FRA {x['value_fra']:+.3f}; r_TRK = {x['ratio']:.2f} ± {x['ratio_se']:.2f}; "
                     f"beats its shuffle {x['beats_shuffle']}" + (f"; beats fra on TRK {x['helps']}" if "helps" in x else "") + ".")
    for arm, c in rr.get("calls", {}).items():
        lines.append(f"- {arm}: {c}.")
    if "call" in rr:
        lines += ["", f"**Call: {rr['call']}.**"]
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
