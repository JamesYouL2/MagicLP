"""E40 driver: is a clone of Deep a cheaper start on a new set than fine-tuning MagicLP-7?

E39 fine-tuned MagicLP-7 on HOB and reached 0.400 against Deep v67 in 1,500 updates (partial), still climbing,
with E36's lr cap of 1e-4. Its scratch arm (pure PPO from a blank net) collapsed, but no MagicLP was ever built
that way: MagicLP-1 started from a clone of Deep plus one DAgger round. This runs that recipe on HOB, from a fresh
net and from MagicLP-7's weights, against E39's warm arm continued:

    cont         E39's warm run resumed at update 1,500 (a copy of its work directory), lr cap 3e-4
    clone        a fresh net cloned from Deep v67's own HOB games (bc.py), one DAgger round, then PPO
    clone-warm   the same, with both imitation rounds starting from MagicLP-7 (E37's feat net, as E39 warm)

The two clone arms share round 0's teacher games; each arm's DAgger round has its own net play while Deep labels,
and trains again from its start on all games so far (E11). PPO for all three: train.py at lr cap 3e-4 with E36's
other settings, HOB only, plan's marks x mark_updates. Tracking and verdict as in E39 (newset.py). Rerun to resume.

    python clonenew.py --kit KIT --decklogic CHECKOUT --runs RUNS --e39 E39_OUT --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from newset import ACTOR, DECKS, KNOWLEDGE, LATE, SEED, digest, write_json  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e40.json"
ARMS = ("cont", "clone", "clone-warm")
CLONES = ("clone", "clone-warm")
RECIPE = ["--lam", "0.9", "--lr-max", "0.0003", "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0",
          "--ref-refresh", "25"]
IMIT_SEED = 40  # round 0's teacher deals and the clone's torch seed
DAGGER_SEED = {"clone": 41, "clone-warm": 42}


def verdict_matches(plan: dict) -> list[dict]:
    seed = plan["fresh"][0]
    rows = [{"a": arm, "b": plan["deep"], "pairs": 2000, "seed": seed} for arm in ARMS]
    rows += [{"a": "clone", "b": "cont", "pairs": 2000, "seed": seed},
             {"a": "clone-warm", "b": "cont", "pairs": 2000, "seed": seed},
             {"a": "clone-warm", "b": "clone", "pairs": 2000, "seed": seed}]
    return rows


def rule(plan: dict, rep: dict) -> dict:
    out: dict = {}
    deep = {arm: rep[f"{arm}:{plan['deep']}"]["score"] for arm in ARMS if f"{arm}:{plan['deep']}" in rep}
    if len(deep) == len(ARMS):
        best = max(deep, key=deep.get)
        out["best"], out["best_vs_deep"] = best, deep[best]
        out["cost"] = "cheap" if deep[best] >= plan["target"] else "partial" if deep[best] > plan["e39_warm"] + 0.10 else "costly"

    def wins(a: str, b: str):
        r = rep.get(f"{a}:{b}")
        return None if r is None else (r["score"] - 0.5 > 2 * r["paired_se"], 0.5 - r["score"] > 2 * r["paired_se"])
    for key, (a, b) in {"clone_route": ("clone", "cont"), "clone_warm_route": ("clone-warm", "cont"),
                        "body": ("clone-warm", "clone")}.items():
        w = wins(a, b)
        if w is not None:
            out[key] = "yes" if w[0] else "no, worse" if w[1] else "no"
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--decklogic", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--e39", required=True, help="E39's output directory (warm's run, its start and card table)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="tiny budget: few games, 1 epoch, 2 updates a mark, 2 marks")
    args = parser.parse_args()
    kit, dl, runs, e39, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.e39, args.out))
    plan = json.loads(PLAN.read_text())
    actor = kit / ACTOR
    name = plan["set"]
    pack = dl / f"etl/sim/sim_{name}.json.gz"
    train_decks, eval_decks = (dl / d for d in DECKS[name])
    magiclp = runs / plan["incumbent"]["path"]
    if digest(magiclp) != plan["incumbent"]["sha256"]:
        raise SystemExit(f"{magiclp} is not the plan's incumbent")
    src = plan["e39"]
    table, warm_init, warm_run = e39 / "cardfeat.npz", e39 / "init" / "warm.pt", e39 / "warm" / "train"
    for path, key in ((table, "cardfeat_sha256"), (warm_init, "warm_init_sha256"), (warm_run / "ckpt.pt", "warm_ckpt_sha256"),
                      (e39 / "nets" / f"warm-k{src['marks']:02d}.bin", "warm_k06_sha256")):
        if digest(path) != src[key]:
            raise SystemExit(f"{path} is not the plan's E39 file")
    marks, mark_updates, every = plan["marks"], plan["mark_updates"], plan["snapshot_every"]
    track_pairs, games, verdict_scale = plan["track_pairs"], plan["games"], None
    imit = dict(plan["imitation"])
    base = src["updates"]
    if args.smoke:
        marks, mark_updates, every, track_pairs, games, verdict_scale = 2, 2, 1, 4, 12, 4
        imit.update({"teacher_games": 24, "dagger_games": 24, "per_shard": 8, "epochs": 1})
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("nets", "evals", "init"):
        (out / sub).mkdir(exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": json.loads((kit / "manifest.json").read_text()),
              "recipe": RECIPE, "imitation": imit, "seeds": [SEED, IMIT_SEED, DAGGER_SEED],
              "input_sha256": {p.name: digest(p) for p in [pack, train_decks, eval_decks, magiclp, table, warm_init]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "newset.py",
                                                            HERE / "train_v21.py", *sorted(HERE.parent.glob("*.py"))]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "imitation": {}, "start": {}, "marks": {}, "reports": {}, "failed": {}}

    if not (out / "encoder.json").exists():
        subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(train_decks), "--workers", "1",
                        "--out", str(out / "encoder")], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((out / "encoder.json").read_text())
    if (report.get("engine"), report.get("deep")) != (plan["engine"], plan["deep"]):
        raise SystemExit(f"kit reports {report.get('engine')} / {report.get('deep')}, plan wants {plan['engine']} / {plan['deep']}")
    shutil.copyfile(warm_init, out / "init" / "warm.pt")  # cont's KL anchor slot, and clone-warm's imitation start

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    def bc(arm: str, stage: str) -> Path:
        """One imitation round for a clone arm; returns its bc.pt. Shards and epochs resume inside bc.py."""
        work = out / arm / stage
        done = work / "bc.jsonl"
        if not (done.exists() and len(done.read_text().splitlines()) >= imit["epochs"]):
            work.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", str(HERE.parent / "bc.py"), "--actor", str(actor), "--pack", str(pack),
                   "--decks", str(train_decks), "--work", str(work), "--teacher", plan["deep"], "--knowledge", KNOWLEDGE,
                   "--per-shard", str(imit["per_shard"]), "--epochs", str(imit["epochs"]), "--lr", str(imit["lr"]),
                   "--workers", str(args.workers), "--threads", str(args.workers),
                   "--card-features", str(table), "--delta-decay", "1.0"]
            if stage == "bc0":
                cmd += ["--data", str(out / "imitation" / "data"), "--games", str(imit["teacher_games"]),
                        "--seed", str(IMIT_SEED)]
            else:
                student = out / arm / "bc0" / f"bc-ep{imit['epochs']}.bin"
                cmd += ["--games", str(imit["dagger_games"]), "--seed", str(DAGGER_SEED[arm]), "--student", str(student),
                        "--beta", "0", "--extra-data", str(out / "imitation" / "data")]
            if arm == "clone-warm":
                cmd += ["--init", str(out / "init" / "warm.pt")]
            print(json.dumps({"state": "imitation", "arm": arm, "stage": stage}), flush=True)
            t0 = time.time()
            with (out / arm / f"{stage}.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            # Wall time of the call that finished the round (a resumed round undercounts; its log has every call).
            write_json(work / "wall.json", {"wall_s": time.time() - t0})
        rows = [json.loads(x) for x in done.read_text().splitlines()]
        wall = work / "wall.json"
        summary["imitation"].setdefault(arm, {})[stage] = {
            **{k: rows[-1][k] for k in ("ce", "acc", "brier", "uniform_acc")},
            **(json.loads(wall.read_text()) if wall.exists() else {})}
        return work / "bc.pt"

    def start_weights(arm: str) -> Path:
        if arm == "cont":
            return e39 / "nets" / f"warm-k{src['marks']:02d}.bin"
        return out / arm / "bc1" / f"bc-ep{imit['epochs']}.bin"

    def prepare_cont() -> None:
        """Copy E39 warm's run once; the copy's pool and init point at the copy."""
        work = out / "cont" / "train"
        if work.exists():
            return
        tmp = out / "cont" / "train.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(warm_run, tmp)
        state = json.loads((tmp / "state.json").read_text())
        if state["iteration"] != base:
            raise SystemExit(f"E39 warm stopped at {state['iteration']}, the plan says {base}")
        state["pool"] = [str(work / "pool" / Path(p).name) for p in state["pool"]]
        state["init"], state["card_features"] = str(out / "init" / "warm.pt"), str(table)
        write_json(tmp / "state.json", state)
        tmp.rename(work)

    def train_arm(arm: str, iters: int) -> list[dict]:
        work = out / arm / "train"
        work.mkdir(parents=True, exist_ok=True)
        metrics = work / "metrics.jsonl"
        rows = [json.loads(x) for x in metrics.read_text().splitlines()] if metrics.exists() else []
        if len(rows) < iters and not (rows and unhealthy(rows[-1])):
            init = out / "init" / "warm.pt" if arm == "cont" else out / arm / "bc1" / "bc.pt"
            cmd = [sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack),
                   "--decks", str(train_decks), "--eval-decks", str(eval_decks), "--work", str(work),
                   "--init", str(init), "--card-features", str(table), "--delta-decay", "1.0",
                   "--iters", str(iters), "--games", str(games), "--workers", str(args.workers),
                   "--threads", str(args.workers), "--device", "cpu", "--seed", str(SEED),
                   "--snapshot-every", str(every), "--probe-pairs", "200", "--rate-vs", "",
                   "--gauntlet", f"{plan['deep']}@{KNOWLEDGE}", *RECIPE]
            with (out / arm / "train.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            rows = [json.loads(x) for x in metrics.read_text().splitlines()]
        return rows

    def swa(arm: str, mark: int, iters: int) -> Path:
        path = out / "nets" / f"{arm}-k{mark:02d}.bin"
        if not path.exists():
            pool = out / arm / "train" / "pool"
            first = base if arm == "cont" else 0  # only the arm's own snapshots, not E39's
            snaps = [pool / f"snap-{iters - k * every:06d}.bin" for k in range(LATE) if iters - k * every > first]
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

    track = plan["track"][0]
    for arm in CLONES:
        for stage in ("bc0", "bc1"):
            bc(arm, stage)
            save()
            if stage == "bc0" and "bc0_deep" not in summary["imitation"][arm]:
                got = match({"a": f"{arm}-bc0", "b": plan["deep"], "seed": track},
                            {f"{arm}-bc0": out / arm / "bc0" / f"bc-ep{imit['epochs']}.bin"}, "k00", track_pairs)
                summary["imitation"][arm]["bc0_deep"] = {"score": got["score"], "se": got["paired_se"]}
                save()
    prepare_cont()
    for arm in ARMS:
        if arm not in summary["start"]:
            got = match({"a": arm, "b": plan["deep"], "seed": track}, {arm: start_weights(arm)}, "k00", track_pairs)
            summary["start"][arm] = {"score": got["score"], "se": got["paired_se"]}
            save()
    nets: dict = {}
    for mark in range(1, marks + 1):
        key = str(mark)
        for arm in ARMS:
            if arm in summary["failed"]:
                continue
            iters = (base if arm == "cont" else 0) + mark * mark_updates
            print(json.dumps({"state": "training", "mark": mark, "arm": arm}), flush=True)
            rows = train_arm(arm, iters)
            if len(rows) < iters or unhealthy(rows[-1]):
                summary["failed"][arm] = {"mark": mark, "updates": len(rows)}
                nets.pop(arm, None)
                save()
                continue
            nets[arm] = swa(arm, mark, iters)
            steady, own = rows[-mark_updates:], rows[(base if arm == "cont" else 0):]
            row = summary["marks"].setdefault(key, {}).setdefault(arm, {})
            row.update({"updates": iters, "decisions": sum(r["recorded"] for r in own),
                        "update_s": sum(r["wall_s"] for r in steady) / len(steady),
                        "hours": sum(r["wall_s"] for r in own) / 3600,
                        "entropy": sum(r["entropy"] for r in steady) / len(steady),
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
        summary["rule"] = rule(plan, summary["reports"])
        save()
    print(json.dumps({"state": "done", "rule": summary.get("rule")}), flush=True)
    return 0


def write_result(out: Path, plan: dict, summary: dict) -> None:
    deep = "Deep v" + plan["deep"].rsplit("-v", 1)[1]
    cell = lambda x: f"{x['score']:.3f} ± {x['se']:.3f}" if x else ""  # noqa: E731
    lines = [f"# E40: a clone of Deep as the start on a new set ({plan['set']}, {plan['engine']}, {deep})", "",
             "Three arms train on HOB only: cont (E39's warm run resumed at update 1,500 with lr cap 3e-4), clone (a "
             f"fresh net cloned from {deep}'s HOB games plus one DAgger round, then PPO) and clone-warm (the same "
             f"imitation starting from MagicLP-7). Each is scored against {deep} on hob-heldout-v1; nets at each mark "
             "are the SWA of the last four snapshots. Reference: E39 warm 0.400 ± 0.006 against "
             f"{deep} at update 1,500; MagicLP-7 0.672 ± 0.006 on FRA (E36).", "",
             "## Imitation", "", "| arm | round | holdout acc | uniform acc | holdout CE | value Brier | box hours |",
             "|---|---|---|---|---|---|---|"]
    for arm, stages in summary["imitation"].items():
        for stage in ("bc0", "bc1"):
            x = stages.get(stage)
            if x:
                hours = f"{x['wall_s'] / 3600:.1f}" if "wall_s" in x else ""
                lines.append(f"| {arm} | {stage} | {x['acc']:.3f} | {x['uniform_acc']:.3f} | {x['ce']:.3f} | "
                             f"{x['brier']:.3f} | {hours} |")
    for arm, stages in summary["imitation"].items():
        if "bc0_deep" in stages:
            lines.append(f"\n{arm} after round 0 (no DAgger): {cell(stages['bc0_deep'])} against {deep}.")
    lines += ["", f"## Tracking against {deep} (seed {plan['track'][0]:,}, {plan['track_pairs']:,} pairs)", "",
              "| mark | arm | updates | PPO box hours | decisions | s/update | entropy | vs Deep | vs random | alarms |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, x in summary["start"].items():
        lines.append(f"| 0 | {arm} | {plan['e39']['updates'] if arm == 'cont' else 0} | 0 | 0 | | | {cell(x)} | | |")
    for mark, arms in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm, x in arms.items():
            vr = x.get("vs_random")
            lines.append(f"| {mark} | {arm} | {x['updates']} | {x['hours']:.1f} | {x['decisions']:,} | {x['update_s']:.1f} | "
                         f"{x['entropy']:.3f} | {cell(x.get('deep'))} | {'' if vr is None else f'{vr:.3f}'} | "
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
        lines.append(f"- Cost: the best arm, {rr['best']}, scores {rr['best_vs_deep']:.3f} against {deep}: **{rr['cost']}**.")
    for key, text in (("clone_route", "Clone route (clone beats cont)"), ("clone_warm_route", "Clone-warm route (clone-warm beats cont)"),
                      ("body", "Body on top of a clone (clone-warm beats clone)")):
        if key in rr:
            lines.append(f"- {text}: **{rr[key]}**.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
