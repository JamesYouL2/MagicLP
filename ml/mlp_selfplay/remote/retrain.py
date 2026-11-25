"""Engine cycle: MagicLP on a new simulator pin. Baseline, retrain, verdict, from one plan file.

A plan (plans/eNN.json, written by engine_cycle.py plan) names the engine and the seated Deep the kit must
report, the incumbent MagicLP and its sha256, the Deep it was last measured against, the number of marks,
and fresh verdict seeds from the ledger (seeds.py). The driver is the same for every cycle; only the plan
changes, and its sha256 is frozen in the manifest with the code's.

1. Baseline, description only, on the tracking seeds (770M/780M): the incumbent against the new Deep and
   the old one, and the new Deep against the old, all on the new engine.
2. Retrain. Both seeds (31, 47) start from the incumbent with E21's recipe (GAE lambda 0.9, lr cap 1e-4,
   reference refresh every 25 updates, adaptive KL target 0.01) on pool-all, with the new Deep as the
   gauntlet, for a fixed budget of marks (no plateau stop; an unhealthy update ends the run early). Mark k
   ends at update mark_updates * k; L_k is the soup of both seeds' SWAs (each the last four snapshots).
   The card-feature table is rebuilt from the new pack (train.py refits the incumbent's embedding to it
   exactly, so the start is the same function).
   Tracking every mark on heldout-64: L_k against the incumbent (both tracking seeds, track_pairs deals each),
   which picks the best mark (the later on a tie); as description, L_k against the new Deep (770M, pairs)
   and against L_{k-4} (both seeds, pairs) from mark 5 on.
3. Verdict, once, on the plan's fresh seeds: the best soup against the incumbent, verdict_pairs deals per
   seed, by E13's rule (above 0.5 by more than two pooled standard errors and above 0.5 on both seeds). A
   win makes it the candidate to replace the incumbent. Beside it, as description, the soup against the new
   Deep on the same seeds.

    python retrain.py --plan PLAN --kit KIT --runs RUNS --root OUT [--workers 12]

KIT is a kit.py folder built from the plan's simulator commit; RUNS holds e11/decks and the incumbent at the
plan's path. Rerun to resume: finished updates, soups and reports are reused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from train_long import LATE, LOOKBACK, RECIPE, SEEDS  # noqa: E402
from train_v21 import cell, digest, metrics, pooled, unhealthy, write_json  # noqa: E402

ACTOR = "target/release/examples/mlp_actor.exe"
PACK = "etl/sim/sim_FRA.json.gz"
POD = "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
KNOWLEDGE = "format-pool-v1"
DEFAULTS = {"pairs": 1000, "track_pairs": 4000, "verdict_pairs": 4000, "mark_updates": 250,
            "snapshot_every": 25, "games": 100}
REQUIRED = ("name", "simulator", "engine", "deep", "old_deep", "incumbent", "marks", "track", "fresh")


def load_plan(path: Path) -> dict:
    """The plan with defaults filled in; refuses a plan this driver cannot run as written."""
    plan = {**DEFAULTS, **json.loads(Path(path).read_text())}
    missing = [k for k in REQUIRED if k not in plan]
    if missing:
        raise ValueError(f"plan lacks {missing}")
    if plan.get("driver", "retrain") != "retrain":
        raise ValueError(f"plan is for {plan['driver']}, not retrain")
    if set(plan["incumbent"]) < {"name", "path", "sha256"}:
        raise ValueError("plan's incumbent needs name, path and sha256")
    if len(plan["track"]) != 2 or len(plan["fresh"]) != 2 or set(plan["track"]) & set(plan["fresh"]):
        raise ValueError("plan needs two tracking and two fresh seeds, disjoint")
    if plan["deep"] == plan["old_deep"]:
        raise ValueError("plan's deep and old_deep are the same player")
    if plan["marks"] < 1 or plan["mark_updates"] % plan["snapshot_every"] or plan["mark_updates"] < LATE * plan["snapshot_every"]:
        raise ValueError("a mark must hold the last LATE snapshots")
    if plan["incumbent"]["name"].startswith("L") and plan["incumbent"]["name"][1:].isdigit():
        raise ValueError("the incumbent's name must not look like a soup (L_k)")
    return plan


def soup(mark: int) -> str:
    return f"L{mark:02d}"


def best_mark(scores: dict[int, float]) -> int | None:
    return max(scores, key=lambda k: (scores[k], k)) if scores else None


def baseline_plan(plan: dict) -> list[dict]:
    inc, deep, old = plan["incumbent"]["name"], plan["deep"], plan["old_deep"]
    return ([{"a": inc, "b": b, "seed": s, "pairs": plan["pairs"]} for b in (deep, old) for s in plan["track"]]
            + [{"a": deep, "b": old, "seed": plan["track"][0], "pairs": plan["pairs"]}])


def track_plan(plan: dict, mark: int) -> list[dict]:
    me, inc = soup(mark), plan["incumbent"]["name"]
    out = [{"a": me, "b": inc, "seed": s, "pairs": plan["track_pairs"]} for s in plan["track"]]
    out.append({"a": me, "b": plan["deep"], "seed": plan["track"][0], "pairs": plan["pairs"]})
    if mark > LOOKBACK:
        out += [{"a": me, "b": soup(mark - LOOKBACK), "seed": s, "pairs": plan["pairs"], "lookback": True}
                for s in plan["track"]]
    return out


def verdict_plan(plan: dict, mark: int) -> list[dict]:
    me = soup(mark)
    return ([{"a": me, "b": plan["incumbent"]["name"], "seed": s, "pairs": plan["verdict_pairs"]} for s in plan["fresh"]]
            + [{"a": me, "b": plan["deep"], "seed": s, "pairs": plan["pairs"]} for s in plan["fresh"]])


def name(t: dict) -> str:
    return f"{t['seed']}-{t['a']}-vs-{t['b']}-{t['pairs']}"


def short(player: str) -> str:
    """deep-format-v26 -> Deep v26."""
    return "Deep v" + player.rsplit("-v", 1)[1] if player.startswith("deep-format-v") else player


def write_result(plan: dict, root: Path, summary: dict) -> None:
    inc, deep, old = plan["incumbent"]["name"], plan["deep"], plan["old_deep"]
    first, last = plan["track"]
    lines = [f"# {plan['name']}: MagicLP on {plan['engine']}, retrained against {short(deep)}", "",
             f"Simulator {plan['simulator'][:9]} ({plan['engine']}); seated Deep {deep}. The incumbent is {inc} "
             f"(`{plan['incumbent']['path']}`, sha256 {plan['incumbent']['sha256'][:12]}…).", ""]
    base = summary.get("baseline")
    if base:
        lines += [f"## Baseline on the new engine, seeds {first:,} / {last:,}", "",
                  f"- {inc} against {short(deep)}: {cell(base['inc_deep'])}.",
                  f"- {inc} against {short(old)}: {cell(base['inc_old'])}.",
                  f"- {short(deep)} against {short(old)}: {cell(base['deep_old'])} (seed {first:,} only).", ""]
    lines += [f"## Retraining from {inc}", "",
              f"L_k is the soup of both seeds' SWAs at mark k ({plan['mark_updates']} updates per mark). Tracking "
              f"against {inc} on both seeds ({plan['track_pairs']:,} deals each); {short(deep)} on {first:,} only "
              f"({plan['pairs']:,} deals).", "",
              f"| mark | decisions/seed | vs {inc} | vs {short(deep)} | vs 4 marks back | adv std | expl. var | s/update |",
              "|---|---|---|---|---|---|---|---|"]
    for mark, row in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        s = row.get("speed", {})
        lines.append(f"| {mark} | {row['decisions']:,} | {cell(row.get('incumbent'))} | {cell(row.get('deep'))} | "
                     f"{cell(row.get('lookback'))} | {s.get('adv_std', float('nan')):.3f} | "
                     f"{s.get('explained_var', float('nan')):.3f} | {s.get('update_s', float('nan')):.1f} |")
    stopped = summary.get("stopped")
    if stopped:
        lines += ["", f"Stopped after mark {stopped['mark']}: {stopped['reason']}. Best mark: {stopped['best']}."]
    if summary.get("failed"):
        lines += ["", "Unhealthy run: " + json.dumps(summary["failed"])]
    verdict = summary.get("verdict")
    if verdict:
        head = verdict["incumbent"]
        a, b = plan["fresh"]
        lines += ["", f"## Verdict, fresh seeds {a:,} / {b:,}", "",
                  f"- L_{stopped['best']} against {inc}: {cell(head)} ({plan['verdict_pairs']:,} deals per seed; seeds "
                  f"{' / '.join(f'{x:.3f}' for x in head['seeds'])}): {'wins' if head['wins'] else 'no win'}.",
                  f"- Same seeds, description only: against {short(deep)} {cell(verdict['deep'])}."]
    lines += ["", f"Heldout-64, mirrored deals. Fixed budget of {plan['marks']} marks. The verdict rule: above 0.5 by "
              "more than 2 pooled standard errors and above 0.5 on both seeds.", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--kit", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    plan_path = Path(args.plan).resolve()
    plan = load_plan(plan_path)
    kit, runs, root = Path(args.kit).resolve(), Path(args.runs).resolve(), Path(args.root).resolve()
    actor, pack, pod = kit / ACTOR, kit / PACK, kit / POD
    decks, heldout = runs / "e11/decks/pool-all.json", runs / "e11/decks/heldout-64.json"
    inc = plan["incumbent"]["name"]
    incumbent = runs / plan["incumbent"]["path"]
    mu, every = plan["mark_updates"], plan["snapshot_every"]

    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise RuntimeError(f"kit is simulator {kit_manifest['simulator'][:9]}, plan wants {plan['simulator'][:9]}")
    if digest(incumbent) != plan["incumbent"]["sha256"]:
        raise RuntimeError(f"{incumbent} is not the plan's incumbent")
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "encoder.json").exists():
        subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(decks), "--workers", "1",
                        "--out", str(root / "encoder")], check=True)
    report = json.loads((root / "encoder.json").read_text())
    if (report.get("engine"), report.get("deep")) != (plan["engine"], plan["deep"]):
        raise RuntimeError(f"kit reports {report.get('engine')} / {report.get('deep')}, plan wants {plan['engine']} / {plan['deep']}")

    frozen = {"plan": plan, "plan_sha256": digest(plan_path), "kit": kit_manifest, "recipe": RECIPE,
              "seeds": list(SEEDS), "late": LATE, "lookback": LOOKBACK, "workers": args.workers,
              "input_sha256": {p.name: digest(p) for p in [decks, heldout, pod, pack, incumbent]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_long.py",
                                                            HERE / "train_v21.py", *sorted(HERE.parent.glob("*.py"))]}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen plan, inputs or source changed; use a new root")
    write_json(manifest, frozen)
    for sub in ("nets", "evals", "init"):
        (root / sub).mkdir(exist_ok=True)

    import torch  # noqa: E402
    import average  # noqa: E402
    from net import MlpNet  # noqa: E402

    table = root / "cardfeat.npz"
    if not table.exists():
        tmp = root / "cardfeat.tmp.npz"
        subprocess.run([sys.executable, str(HERE.parent / "card_features.py"), "--pack", str(pack), "--out", str(tmp)], check=True)
        tmp.replace(table)

    def init_checkpoint() -> Path:
        """The incumbent as train.py's --init checkpoint, shared by both seeds."""
        out = root / "init" / f"{inc}.pt"
        if out.exists():
            return out
        enc = report["encoder"]
        header, tensors = average.read_weights(incumbent)
        if int.from_bytes(header[9:13], "little"):
            raise RuntimeError("the incumbent has attention blocks; this driver expects the plain net")
        shape = {n: a.shape for n, a in tensors}
        sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
                 "head": shape["v1.weight"][0], "depth": sum(n.startswith("tr") and n.endswith(".weight") for n in shape),
                 "attn": 0, "heads": 4}
        net = MlpNet(enc, **sizes)
        net.load_state_dict({n: torch.from_numpy(a) for n, a in tensors})
        tmp = out.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "sizes": sizes, "encoder": enc}, tmp)
        tmp.replace(out)
        return out

    def play(a: str, b: str, seed: int, pairs: int, out: Path) -> dict:
        path = Path(str(out) + ".json")
        if not path.exists():
            subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(heldout), "--a", a, "--b", b,
                            "--knowledge", KNOWLEDGE, "--workers", str(args.workers), "--pairs", str(pairs),
                            "--limit", str(pairs), "--seed", str(seed), "--out", str(out)], check=True)
        got = json.loads(path.read_text())
        totals = got["totals"]
        if got["pairs"] != pairs or totals.get("games") != 2 * pairs or any(totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise RuntimeError(f"Invalid report {path}")
        return got

    def train(run: Path, seed: int, iters: int) -> list[dict]:
        work = run / "train"
        done = metrics(work)
        if len(done) < iters and not (done and unhealthy(done[-1])):
            run.mkdir(parents=True, exist_ok=True)
            with (run / "train.log").open("ab") as log:
                subprocess.run([sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack),
                                "--decks", str(decks), "--eval-decks", str(pod), "--work", str(work), "--init", str(init_checkpoint()),
                                "--card-features", str(table), "--delta-decay", "1.0", "--iters", str(iters),
                                "--games", str(plan["games"]), "--workers", str(args.workers), "--threads", str(args.workers),
                                "--device", "cpu", "--seed", str(seed), "--snapshot-every", str(every),
                                "--probe-pairs", "200", "--rate-pairs", "200", "--eta", "0.1", "--kl-target", "0.01",
                                "--kl-stop", "0", "--ref-refresh", "25", "--gauntlet", f"{plan['deep']}@{KNOWLEDGE}", *RECIPE],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        return metrics(work)

    def speed(rows: list[dict]) -> dict:
        n = len(rows)
        return {"update_s": sum(r["wall_s"] for r in rows) / n, "act_s": sum(r["act_s"] for r in rows) / n,
                "learn_s": sum(r["learn_s"] for r in rows) / n,
                "decisions_per_s": sum(r["recorded"] for r in rows) / sum(r["wall_s"] for r in rows),
                "adv_std": sum(r.get("adv_std", float("nan")) for r in rows) / n,
                "explained_var": sum(r.get("explained_variance", float("nan")) for r in rows) / n}

    def averaged(parts: list[Path], out: Path) -> Path:
        if not out.exists():
            header, tensors = average.average(parts)
            average.write_weights(out, header, tensors)
            write_json(Path(str(out) + ".json"), {"inputs": [{"path": str(p), "sha256": digest(p)} for p in parts],
                                                  "output_sha256": digest(out)})
        return out

    summary: dict = {"marks": {}, "failed": {}, "reports": {}, "scores": {}}
    nets = {inc: incumbent}

    def save() -> None:
        write_json(root / "summary.json", summary)
        write_result(plan, root, summary)

    def evaluate(task: dict) -> dict:
        def side(who: str) -> str:
            return f"mlp:{nets[who]}" if who in nets else who
        got = play(side(task["a"]), side(task["b"]), task["seed"], task["pairs"], root / "evals" / name(task))
        row = {**task, "score": got["score"], "paired_se": got["paired_se"]}
        summary["reports"][name(task)] = row
        return row

    print(json.dumps({"state": "baseline"}), flush=True)
    rows = [evaluate(t) for t in baseline_plan(plan)]
    summary["baseline"] = {"inc_deep": pooled([r for r in rows if r["a"] == inc and r["b"] == plan["deep"]]),
                           "inc_old": pooled([r for r in rows if r["a"] == inc and r["b"] == plan["old_deep"]]),
                           "deep_old": pooled([r for r in rows if r["a"] == plan["deep"]])}
    save()

    scores = summary["scores"]
    for mark in range(1, plan["marks"] + 1):
        iters, swas, decisions = mark * mu, [], 0
        for seed in SEEDS:
            run = root / f"seed-{seed}"
            print(json.dumps({"state": "training", "mark": mark, "seed": seed}), flush=True)
            rows = train(run, seed, iters)
            if len(rows) < iters or unhealthy(rows[iters - 1]):
                last = rows[min(len(rows), iters) - 1] if rows else {}
                summary["failed"] = {"seed": seed, "mark": mark, "updates": min(len(rows), iters), "alarms": last.get("alarms")}
                break
            snaps = [run / "train/pool" / f"snap-{iters - k * every:06d}.bin" for k in range(LATE)]
            swas.append(averaged(snaps, root / "nets" / f"s{seed}-k{mark:02d}.bin"))
            decisions = max(decisions, sum(r["recorded"] for r in rows[:iters]))
            last_speed = speed(rows[iters - mu:iters])
        if summary["failed"]:
            summary["stopped"] = {"mark": mark - 1, "reason": "unhealthy update", "best": best_mark(scores)}
            break
        nets[soup(mark)] = averaged(swas, root / "nets" / f"{soup(mark)}.bin")
        print(json.dumps({"state": "evaluating", "mark": mark}), flush=True)
        rows = [evaluate(t) for t in track_plan(plan, mark)]
        head = pooled([r for r in rows if r["b"] == inc])
        summary["marks"][str(mark)] = {"decisions": decisions, "speed": last_speed, "incumbent": head,
                                       "deep": pooled([r for r in rows if r["b"] == plan["deep"]]),
                                       "lookback": pooled([r for r in rows if r.get("lookback")]) if mark > LOOKBACK else None}
        scores[mark] = head["score"]
        if mark == plan["marks"]:
            summary["stopped"] = {"mark": mark, "reason": "budget", "best": best_mark(scores)}
        save()

    best = summary.get("stopped", {}).get("best")
    if best:
        print(json.dumps({"state": "verdict", "best": best}), flush=True)
        rows = [evaluate(t) for t in verdict_plan(plan, best)]
        summary["verdict"] = {"incumbent": pooled([r for r in rows if r["b"] == inc]),
                              "deep": pooled([r for r in rows if r["b"] == plan["deep"]])}
        summary["best_net"] = {"path": str(nets[soup(best)]), "sha256": digest(nets[soup(best)])}
    save()
    print(json.dumps({"state": "done"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
