"""E39 driver: what does a new set cost, and does MagicLP's trained body shorten it?

E37 and E38 ruled out one card encoder shared across sets: a bot for several formats has to be trained on each
format's own cards. This measures what that costs. Three arms train on HOB only with the ordinary loop
(train.py, embedding = W . features + per-card delta), from different starts:

    warm      MagicLP-7, HOB card rows from its feature map (E37's feat)
    blank     MagicLP-7, every HOB row set to its mean FRA card row (E37's blank): the body, no card start
    scratch   a fresh net of the same sizes

At mark 0 and after every mark (plan's mark_updates updates) each arm's start or SWA (last four snapshots) plays
Deep v67 on hob-heldout-v1 on the tracking seed. After the last mark, the verdict matches of plans/e39.json run on
its fresh seed and its rule is applied. Rerun to resume.

    python newset.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e39.json"
ACTOR = "target/release/examples/mlp_actor.exe"
KNOWLEDGE = "format-pool-v1"
DECKS = {  # (training, evaluation), under the DeckLogic checkout
    "HOB": ("docs/research/bot88-representative-benchmark-2026-09-01/population/hob-generated-v1.decks.json",
            "docs/research/bot94-hob-official-population-2026-09-06/population/hob-heldout-v1.decks.json"),
}
ARMS = ("warm", "blank", "scratch")
FINE = ["--lam", "0.9", "--lr-max", "0.0001", "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0", "--ref-refresh", "25"]
RECIPE = {"warm": FINE, "blank": FINE, "scratch": [x for x in FINE if x not in ("--lr-max", "0.0001")]}
SEED, SCRATCH_SEED, LATE = 31, 39, 4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def verdict_matches(plan: dict) -> list[dict]:
    seed = plan["fresh"][0]
    rows = [{"a": arm, "b": plan["deep"], "pairs": 2000, "seed": seed} for arm in ARMS]
    rows += [{"a": "warm", "b": "scratch", "pairs": 2000, "seed": seed},
             {"a": "warm", "b": "blank", "pairs": 2000, "seed": seed}]
    return rows


def rule(plan: dict, rep: dict, start: dict) -> dict:
    def get(a, b):
        return rep.get(f"{a}:{b}")
    out: dict = {}
    deep = get("warm", plan["deep"])
    if deep and "warm" in start:
        gain = deep["score"] - start["warm"]["score"]
        out["warm_vs_deep"], out["warm_gain"] = deep["score"], gain
        out["cost"] = "cheap" if deep["score"] >= plan["target"] else "partial" if gain > 0.10 else "costly"
    for key, other in (("body", "scratch"), ("start", "blank")):
        r = get("warm", other)
        if r:
            out[key] = r["score"] - 0.5 > 2 * r["paired_se"]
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
    name = plan["set"]
    pack = dl / f"etl/sim/sim_{name}.json.gz"
    fra_pack = dl / "etl/sim/sim_FRA.json.gz"
    train_decks, eval_decks = (dl / d for d in DECKS[name])
    magiclp = runs / plan["incumbent"]["path"]
    if digest(magiclp) != plan["incumbent"]["sha256"]:
        raise SystemExit(f"{magiclp} is not the plan's incumbent")
    marks, mark_updates, every = plan["marks"], plan["mark_updates"], plan["snapshot_every"]
    track_pairs, games, verdict_scale = plan["track_pairs"], plan["games"], None
    if args.smoke:
        marks, mark_updates, every, track_pairs, games, verdict_scale = 2, 2, 1, 4, 12, 4
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("nets", "evals", "init"):
        (out / sub).mkdir(exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": json.loads((kit / "manifest.json").read_text()),
              "recipe": RECIPE, "seeds": [SEED, SCRATCH_SEED],
              "input_sha256": {p.name: digest(p) for p in [pack, fra_pack, train_decks, eval_decks, magiclp]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_v21.py",
                                                            *sorted(HERE.parent.glob("*.py"))]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "start": {}, "marks": {}, "reports": {}, "failed": {}}

    import torch  # noqa: E402
    from net import MlpNet  # noqa: E402

    if not (out / "encoder.json").exists():
        subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(train_decks), "--workers", "1",
                        "--out", str(out / "encoder")], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((out / "encoder.json").read_text())
    if (report.get("engine"), report.get("deep")) != (plan["engine"], plan["deep"]):
        raise SystemExit(f"kit reports {report.get('engine')} / {report.get('deep')}, plan wants {plan['engine']} / {plan['deep']}")
    enc = report["encoder"]
    table = out / "cardfeat.npz"
    if not table.exists():
        subprocess.run([sys.executable, str(HERE.parent / "card_features.py"), "--pack", str(pack), "--out", str(table)],
                       check=True, stdout=subprocess.DEVNULL)
    # E37's feat and blank nets of MagicLP-7 for this set: the warm and blank starts.
    zs = out / "nets" / "zeroshot"
    if not (zs / "report.json").exists():
        subprocess.run([sys.executable, str(HERE.parent / "transfer.py"), "--net", str(magiclp), "--source", str(fra_pack),
                        "--target", str(pack), "--out", str(zs)], check=True, stdout=subprocess.DEVNULL)

    header, tensors = average.read_weights(magiclp)
    if int.from_bytes(header[9:13], "little"):
        raise SystemExit("the incumbent has attention blocks; this driver expects the plain net")
    shape = {n: a.shape for n, a in tensors}
    sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
             "head": shape["v1.weight"][0], "depth": sum(n.startswith("tr") and n.endswith(".weight") for n in shape),
             "attn": 0, "heads": 4}

    def start_net(arm: str) -> Path:
        """The arm's starting weight file: E37's feat or blank of MagicLP-7, or a fresh net."""
        if arm in ("warm", "blank"):
            return zs / f"{'feat' if arm == 'warm' else 'blank'}.bin"
        path = out / "nets" / "scratch-start.bin"
        if not path.exists():
            from net import save_weights  # noqa: E402
            torch.manual_seed(SCRATCH_SEED)
            save_weights(MlpNet(enc, **sizes), str(path))
        return path

    def init_checkpoint(arm: str) -> Path:
        path = out / "init" / f"{arm}.pt"
        if not path.exists():
            _, weights = average.read_weights(start_net(arm))
            net = MlpNet(enc, **sizes)
            net.load_state_dict({n: torch.from_numpy(a.copy()) for n, a in weights})
            torch.save({"net": net.state_dict(), "sizes": sizes, "encoder": enc}, path)
        return path

    def train_arm(arm: str, iters: int) -> list[dict]:
        work = out / arm / "train"
        work.mkdir(parents=True, exist_ok=True)
        metrics = work / "metrics.jsonl"
        rows = [json.loads(x) for x in metrics.read_text().splitlines()] if metrics.exists() else []
        if len(rows) < iters and not (rows and unhealthy(rows[-1])):
            cmd = [sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack),
                   "--decks", str(train_decks), "--eval-decks", str(eval_decks), "--work", str(work),
                   "--init", str(init_checkpoint(arm)), "--card-features", str(table), "--delta-decay", "1.0",
                   "--iters", str(iters), "--games", str(games), "--workers", str(args.workers),
                   "--threads", str(args.workers), "--device", "cpu", "--seed", str(SEED),
                   "--snapshot-every", str(every), "--probe-pairs", "200", "--rate-vs", "",
                   "--gauntlet", f"{plan['deep']}@{KNOWLEDGE}", *RECIPE[arm]]
            with (out / arm / "train.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            rows = [json.loads(x) for x in metrics.read_text().splitlines()]
        return rows

    def swa(arm: str, mark: int, iters: int) -> Path:
        path = out / "nets" / f"{arm}-k{mark:02d}.bin"
        if not path.exists():
            pool = out / arm / "train" / "pool"
            snaps = [pool / f"snap-{iters - k * every:06d}.bin" for k in range(LATE) if iters - k * every > 0]
            head, avg = average.average(snaps)
            average.write_weights(path, head, avg)
        return path

    def match(m: dict, nets: dict, tag: str, pairs: int) -> dict:
        def side(who: str) -> str:
            return f"mlp:{nets[who]}" if who in nets else who
        stem = f"{tag}-{m['a']}-vs-{m['b']}-s{m['seed']}"
        rep = out / "evals" / f"{stem}.json"
        if not rep.exists():
            print(json.dumps({"state": "match", "tag": tag, **m, "pairs": pairs}), flush=True)
            subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(eval_decks),
                            "--a", side(m["a"]), "--b", side(m["b"]), "--knowledge", KNOWLEDGE,
                            "--workers", str(args.workers), "--pairs", str(pairs), "--limit", str(pairs),
                            "--seed", str(m["seed"]), "--out", str(rep.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL)
        r = json.loads(rep.read_text())
        t = r["totals"]
        if r["pairs"] != pairs or t.get("games") != 2 * pairs or any(t.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise SystemExit(f"Invalid report {rep}")
        return {**m, "pairs": pairs, "score": r["score"], "paired_se": r["paired_se"]}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    track = plan["track"][0]
    for arm in ARMS:
        if arm not in summary["start"]:
            got = match({"a": arm, "b": plan["deep"], "seed": track}, {arm: start_net(arm)}, "k00", track_pairs)
            summary["start"][arm] = {"score": got["score"], "se": got["paired_se"]}
            save()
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
                nets.pop(arm, None)
                save()
                continue
            nets[arm] = swa(arm, mark, iters)
            steady = rows[-mark_updates:]
            row = summary["marks"].setdefault(key, {}).setdefault(arm, {})
            row.update({"decisions": sum(r["recorded"] for r in rows),
                        "update_s": sum(r["wall_s"] for r in steady) / len(steady),
                        "hours": sum(r["wall_s"] for r in rows) / 3600,
                        "alarms": sorted({a for r in steady for a in r["alarms"]}),
                        "vs_random": steady[-1].get("tier2", {}).get("vs_random")})
            if "deep" not in row:
                got = match({"a": arm, "b": plan["deep"], "seed": track}, nets, f"k{mark:02d}", track_pairs)
                row["deep"] = {"score": got["score"], "se": got["paired_se"]}
            save()
    for m in verdict_matches(plan):
        if m["a"] not in nets or (m["b"] in ARMS and m["b"] not in nets):
            continue
        got = match(m, nets, "verdict", verdict_scale or m["pairs"])
        summary["reports"][f"{m['a']}:{m['b']}"] = got
        summary["rule"] = rule(plan, summary["reports"], summary["start"])
        save()
    print(json.dumps({"state": "done", "rule": summary.get("rule")}), flush=True)
    return 0


def write_result(out: Path, plan: dict, summary: dict) -> None:
    deep = "Deep v" + plan["deep"].rsplit("-v", 1)[1]
    cell = lambda x: f"{x['score']:.3f} ± {x['se']:.3f}" if x else ""  # noqa: E731
    lines = [f"# E39: what a new set costs ({plan['set']}, {plan['engine']}, {deep})", "",
             f"Three arms train on {plan['set']} only with train.py: warm (MagicLP-7 with feature card rows), blank "
             "(MagicLP-7 with every card row its mean FRA card row) and scratch (a fresh net). Each is scored against "
             f"{deep} on hob-heldout-v1. Nets at each mark are the SWA of the last four snapshots. For reference, "
             f"MagicLP-7 scores 0.672 ± 0.006 against {deep} on FRA (E36).", "",
             f"## Tracking against {deep} (seed {plan['track'][0]:,}, {plan['track_pairs']:,} pairs)", "",
             "| mark | arm | updates | box hours | decisions | s/update | vs Deep | vs random | alarms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, x in summary["start"].items():
        lines.append(f"| 0 | {arm} | 0 | 0 | 0 | | {cell(x)} | | |")
    for mark, arms in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm, x in arms.items():
            vr = x.get("vs_random")
            lines.append(f"| {mark} | {arm} | {int(mark) * plan['mark_updates']} | {x['hours']:.1f} | {x['decisions']:,} | "
                         f"{x['update_s']:.1f} | {cell(x.get('deep'))} | {'' if vr is None else f'{vr:.3f}'} | "
                         f"{', '.join(x['alarms'])} |")
    if summary["failed"]:
        lines += ["", f"Failed arms: {summary['failed']}"]
    lines += ["", f"## Verdict matches (fresh seed {plan['fresh'][0]:,}, mark-{plan['marks']} SWAs)", "",
              "| a | b | pairs | score of a |", "|---|---|---|---|"]
    for r in summary["reports"].values():
        lines.append(f"| {r['a']} | {r['b']} | {r['pairs']} | {r['score']:.3f} ± {r['paired_se']:.3f} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    rr = summary.get("rule", {})
    if "cost" in rr:
        lines.append(f"- Cost: warm scores {rr['warm_vs_deep']:.3f} against {deep}, {rr['warm_gain']:+.3f} on its start: "
                     f"**{rr['cost']}**.")
    if "body" in rr:
        lines.append(f"- Body (warm beats scratch): **{rr['body']}**.")
    if "start" in rr:
        lines.append(f"- Start (warm beats blank): **{rr['start']}**.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
