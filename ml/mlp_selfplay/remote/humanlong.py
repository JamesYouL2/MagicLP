"""E43 driver: does the human-pool HOB arm keep climbing? E42's arm, continued for twelve more marks.

E42 trained E39's warm arm on 2,719 human HOB trophy decks for 6 marks of 250 updates and reached 0.460 against
Deep v67 on hob-heldout-v1, 0.07 above the same arm trained on the generated decks. MagicLP-7 scores 0.672 on FRA.
E40 had guessed that what HOB lacks is FRA's long climb; this is that run, now that the decks are fixed:

    human     E42's arm (checkpoint, optimizer, snapshot pool and metrics copied from its run), same recipe, same
              training decks, marks 7 to 18

The first run of this driver copies E42's training state into --out; marks 0-6 in its tables are E42's. After each
new mark the SWA of the last four snapshots plays Deep v67 on E42's tracking seed. After the last mark the verdict
matches of plans/e43.json run on its fresh seed, with E42's mark-6 SWA as the reference, and its rule is applied.
Rerun to resume.

    python humanlong.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e43.json"
ACTOR = "target/release/examples/mlp_actor.exe"
KNOWLEDGE = "format-pool-v1"
EVAL_DECKS = {  # under the DeckLogic checkout; the training decks are the plan's train_decks, under --runs
    "HOB": "docs/research/bot94-hob-official-population-2026-09-06/population/hob-heldout-v1.decks.json",
}
ARMS = ("human",)
REF = "mark6"  # E42's mark-6 SWA: this arm, twelve marks earlier
FINE = ["--lam", "0.9", "--lr-max", "0.0001", "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0", "--ref-refresh", "25"]
RECIPE = {"human": FINE}
SEED, LATE = 31, 4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def verdict_matches(plan: dict) -> list[dict]:
    seed = plan["fresh"][0]
    return [{"a": "human", "b": plan["deep"], "pairs": 2000, "seed": seed},
            {"a": REF, "b": plan["deep"], "pairs": 2000, "seed": seed},
            {"a": "human", "b": REF, "pairs": 2000, "seed": seed}]


def rule(plan: dict, rep: dict) -> dict:
    out: dict = {}
    deep, ref, head = (rep.get(k) for k in (f"human:{plan['deep']}", f"{REF}:{plan['deep']}", f"human:{REF}"))
    if deep:
        out["human_vs_deep"] = deep["score"]
        out["cost"] = ("cheap" if deep["score"] >= plan["target"] else
                       "partial" if deep["score"] > plan["partial"] else "costly")
    if ref:
        out["ref_vs_deep"] = ref["score"]
    if head:
        out["human_vs_ref"] = head["score"]
        out["climb"] = head["score"] - 0.5 > 2 * head["paired_se"]
    return out


def seed_from(src: Path, out: Path, marks: int) -> None:
    """Copy a finished run's training state, mark nets and tracking evals into out; its marks become ours."""
    prior = json.loads((src / "summary.json").read_text())
    if prior["failed"] or sorted(prior["marks"], key=int) != [str(k) for k in range(1, marks + 1)]:
        raise SystemExit(f"{src} is not a finished {marks}-mark run")
    for sub in ("init", "nets"):
        shutil.copytree(src / sub, out / sub, dirs_exist_ok=True)
    for arm in ARMS:
        shutil.copytree(src / arm, out / arm, dirs_exist_ok=True)
        # train.py keeps its snapshot pool as absolute paths: point them at the copy.
        state_path = out / arm / "train" / "state.json"
        state = json.loads(state_path.read_text())
        state["pool"] = [str(out / arm / "train" / "pool" / Path(p).name) for p in state["pool"]]
        state_path.write_text(json.dumps(state))
    for path in sorted((src / "evals").glob("k[0-9][0-9]-*.json")):
        shutil.copy2(path, out / "evals" / path.name)
    for name in ("encoder.json", "cardfeat.npz"):
        shutil.copy2(src / name, out / name)
    write_json(out / "summary.json", {"start": prior["start"], "marks": prior["marks"], "reports": {}, "failed": {}})
    (out / "seeded").write_text(str(src) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--decklogic", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="tiny budget: 2 new marks of 2 updates, 4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    actor = kit / ACTOR
    name = plan["set"]
    pack = dl / f"etl/sim/sim_{name}.json.gz"
    fra_pack = dl / "etl/sim/sim_FRA.json.gz"
    train_decks, eval_decks = runs / plan["train_decks"]["path"], dl / EVAL_DECKS[name]
    ref_net = runs / plan["reference"]["path"]
    for path, want in ((train_decks, plan["train_decks"]["sha256"]), (ref_net, plan["reference"]["sha256"])):
        if digest(path) != want:
            raise SystemExit(f"{path} is not the plan's file")
    magiclp = runs / plan["incumbent"]["path"]
    if digest(magiclp) != plan["incumbent"]["sha256"]:
        raise SystemExit(f"{magiclp} is not the plan's incumbent")
    base, base_marks = runs / plan["extends"]["run"], plan["extends"]["marks"]
    marks, mark_updates, every = plan["marks"], plan["mark_updates"], plan["snapshot_every"]
    track_pairs, games, verdict_scale, step, late = plan["track_pairs"], plan["games"], None, mark_updates, LATE
    if args.smoke:
        marks, step, every, late, track_pairs, games, verdict_scale = base_marks + 2, 2, 1, 2, 4, 12, 4

    def updates(mark: int) -> int:
        return min(mark, base_marks) * mark_updates + max(mark - base_marks, 0) * step
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("nets", "evals", "init"):
        (out / sub).mkdir(exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": json.loads((kit / "manifest.json").read_text()),
              "recipe": RECIPE, "seeds": [SEED],
              "input_sha256": {p.name: digest(p) for p in [pack, fra_pack, train_decks, eval_decks, magiclp]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_v21.py",
                                                            *sorted(HERE.parent.glob("*.py"))]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    if not (out / "seeded").exists():
        seed_from(base, out, base_marks)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text())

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
    # E37's feat net of MagicLP-7 for this set: the start, as E39's warm arm had.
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
        return zs / "feat.bin"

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
        return rows[:iters]

    def swa(arm: str, mark: int, iters: int) -> Path:
        path = out / "nets" / f"{arm}-k{mark:02d}.bin"
        if not path.exists():
            pool = out / arm / "train" / "pool"
            snaps = [pool / f"snap-{iters - k * every:06d}.bin" for k in range(late) if iters - k * every > 0]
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
        write_result(out, plan, summary, updates)

    track = plan["track"][0]
    nets: dict = {REF: ref_net}
    for mark in range(base_marks + 1, marks + 1):
        iters = updates(mark)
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
            steady = rows[-step:]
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
        if m["a"] not in nets or (m["b"] in (*ARMS, REF) and m["b"] not in nets):
            continue
        got = match(m, nets, "verdict", verdict_scale or m["pairs"])
        summary["reports"][f"{m['a']}:{m['b']}"] = got
        summary["rule"] = rule(plan, summary["reports"])
        save()
    print(json.dumps({"state": "done", "rule": summary.get("rule")}), flush=True)
    return 0


def write_result(out: Path, plan: dict, summary: dict, updates) -> None:
    deep = "Deep v" + plan["deep"].rsplit("-v", 1)[1]
    cell = lambda x: f"{x['score']:.3f} ± {x['se']:.3f}" if x else ""  # noqa: E731
    base = plan["extends"]
    lines = [f"# E43: the long run on human decks ({plan['set']}, {plan['engine']}, {deep})", "",
             f"One arm, human: E42's arm (MagicLP-7 with feature card rows, E36's recipe, train.py, "
             f"{plan['train_decks']['decks']:,} human trophy decks) continued from its mark {base['marks']} to mark "
             f"{plan['marks']}. Marks 0-{base['marks']} are E42's. It is scored against {deep} on hob-heldout-v1; nets "
             f"at each mark are the SWA of the last four snapshots. For reference, MagicLP-7 scores 0.672 ± 0.006 "
             f"against {deep} on FRA (E36).", "",
             f"## Tracking against {deep} (seed {plan['track'][0]:,}, {plan['track_pairs']:,} pairs)", "",
             "| mark | arm | updates | box hours | decisions | s/update | vs Deep | vs random | alarms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, x in summary["start"].items():
        lines.append(f"| 0 | {arm} | 0 | 0 | 0 | | {cell(x)} | | |")
    for mark, arms in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm, x in arms.items():
            vr = x.get("vs_random")
            lines.append(f"| {mark} | {arm} | {updates(int(mark))} | {x['hours']:.1f} | {x['decisions']:,} | "
                         f"{x['update_s']:.1f} | {cell(x.get('deep'))} | {'' if vr is None else f'{vr:.3f}'} | "
                         f"{', '.join(x['alarms'])} |")
    if summary["failed"]:
        lines += ["", f"Failed arms: {summary['failed']}"]
    lines += ["", f"## Verdict matches (fresh seed {plan['fresh'][0]:,}; human is the mark-{plan['marks']} SWA, "
              f"mark6 is E42's)", "", "| a | b | pairs | score of a |", "|---|---|---|---|"]
    for r in summary["reports"].values():
        lines.append(f"| {r['a']} | {r['b']} | {r['pairs']} | {r['score']:.3f} ± {r['paired_se']:.3f} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    rr = summary.get("rule", {})
    if "cost" in rr:
        lines.append(f"- Cost: human scores {rr['human_vs_deep']:.3f} against {deep}: **{rr['cost']}**.")
    if "climb" in rr:
        lines.append(f"- Climb (human beats E42's mark-6 net head to head, {rr['human_vs_ref']:.3f}): **{rr['climb']}**.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
