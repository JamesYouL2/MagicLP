"""E22: E21's two runs trained on for a fixed budget, CPU only.

E21 (train_long.py) trained MagicLP-3 on with the lambda 0.9 recipe and stopped at mark 12 (about 32M recorded
decisions per seed) by its plateau rule: none of marks 5-12 beat mark 4's tracking score by 0.01. The curve had
not flattened, though: 0.512 at mark 4, 0.520 at mark 12, about +0.001 per mark, and L_12 beat MagicLP-3
0.515 +- 0.005 on fresh seeds, so it is the MagicLP-4 candidate. This experiment asks whether more of the same
training beats L_12.

The runs continue, not restart: each seed's E21 work folder (update 3,000, with its optimizer, reference net,
KL state and snapshot pool) is copied under the new root and train.py resumes it with the same flags. Marks
keep E21's numbering: mark k ends at update 250 k, and L_k is the soup of both seeds' SWAs (each the last four
25-update snapshots). E22 trains marks FIRST_MARK..LAST_MARK (16 marks, about 42M more decisions per seed)
with no plateau stop; only an unhealthy update (skipped, invalid, KL spike) ends it early.

Tracking, every mark, on heldout-64, as in E21, so the curve continues E21's table:
- L_k against MagicLP-3 on seeds 770M/780M, TRACK_PAIRS mirrored deals each. This picks the best mark.
- Description: L_k against deep-format-v21 (770M, PAIRS deals) and against L_{k-4} (770M/780M, PAIRS each;
  marks 13-16 look back to E21's L_09..L_12).

Verdict, read once after the last mark, on seeds 990M/1000M, which no experiment has used: the best E22 mark's
soup (highest tracking score, the later mark on a tie) against E21's L_12, VERDICT_PAIRS deals per seed, by
E13's rule (above 0.5 by more than two pooled standard errors and above 0.5 on both seeds). If it wins, it
replaces L_12 as the MagicLP-4 candidate. Beside it, as description, the same soup against MagicLP-3 and
deep-format-v21 on those seeds.

    python train_more.py --kit KIT --runs RUNS --source E21_ROOT --root OUT [--workers 12]

KIT is a kit.py folder; RUNS holds e11 (decks, card table) and magiclp/magiclp-{2,3}.bin; E21_ROOT is E21's
finished root. Rerun to resume: finished updates, soups and reports are reused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from train_long import DEEP, LATE, LOOKBACK, MARK_UPDATES, PAIRS, RECIPE, SEEDS, SNAPSHOT_EVERY, TRACK, TRACK_PAIRS  # noqa: E402
from train_v21 import cell, digest, metrics, pooled, unhealthy, write_json  # noqa: E402

E21_LAST = 12
FIRST_MARK, LAST_MARK = E21_LAST + 1, E21_LAST + 16
VERDICT_PAIRS = 2000
FRESH = (990_000_000, 1_000_000_000)
START, INCUMBENT = "magiclp3", "L12"


def soup(mark: int) -> str:
    return f"L{mark:02d}"


def best_mark(scores: dict[int, float]) -> int | None:
    """The E22 mark with the best tracking score; the later mark on a tie. None before the first mark."""
    return max(scores, key=lambda k: (scores[k], k)) if scores else None


def track_plan(mark: int) -> list[dict]:
    """A mark's tracking reports as {a, b, seed, pairs}; nets by name (L_k, magiclp3) or the Deep label."""
    me = soup(mark)
    out = [{"a": me, "b": START, "seed": s, "pairs": TRACK_PAIRS} for s in TRACK]
    out.append({"a": me, "b": DEEP, "seed": TRACK[0], "pairs": PAIRS})
    out += [{"a": me, "b": soup(mark - LOOKBACK), "seed": s, "pairs": PAIRS, "lookback": True} for s in TRACK]
    return out


def verdict_plan(mark: int) -> list[dict]:
    me = soup(mark)
    return ([{"a": me, "b": INCUMBENT, "seed": s, "pairs": VERDICT_PAIRS} for s in FRESH]
            + [{"a": me, "b": b, "seed": s, "pairs": PAIRS} for b in (START, DEEP) for s in FRESH])


def name(t: dict) -> str:
    return f"{t['seed']}-{t['a']}-vs-{t['b']}-{t['pairs']}"


def write_result(root: Path, summary: dict) -> None:
    lines = ["# E22: E21's lambda 0.9 runs trained on for a fixed budget, CPU only", "",
             f"Marks continue E21's numbering (E21 stopped at mark {E21_LAST}; its L_12 scored "
             f"{summary['e21_l12']} against MagicLP-3 here). L_k is the soup of both seeds' SWAs at mark k. Tracking "
             f"seeds 770M/780M ({TRACK_PAIRS:,} deals each against MagicLP-3; Deep on 770M only, {PAIRS:,} deals).", "",
             "| mark | decisions/seed | vs MagicLP-3 | vs Deep v21 | vs 4 marks back | adv std | expl. var | s/update |",
             "|---|---|---|---|---|---|---|---|"]
    for mark, row in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        s = row.get("speed", {})
        lines.append(f"| {mark} | {row['decisions']:,} | {cell(row.get('start'))} | {cell(row.get(DEEP))} | "
                     f"{cell(row.get('lookback'))} | {s.get('adv_std', float('nan')):.3f} | "
                     f"{s.get('explained_var', float('nan')):.3f} | {s.get('update_s', float('nan')):.1f} |")
    stopped = summary.get("stopped")
    if stopped:
        lines += ["", f"Stopped after mark {stopped['mark']}: {stopped['reason']}. Best mark: {stopped['best']}."]
    if summary.get("failed"):
        lines += ["", "Unhealthy run: " + json.dumps(summary["failed"])]
    verdict = summary.get("verdict")
    if verdict:
        head = verdict[INCUMBENT]
        lines += ["", f"## Verdict, fresh seeds {FRESH[0]:,} / {FRESH[1]:,}", "",
                  f"- L_{stopped['best']} against E21's L_12: {cell(head)} ({VERDICT_PAIRS:,} deals per seed; seeds "
                  f"{' / '.join(f'{x:.3f}' for x in head['seeds'])}): {'wins' if head['wins'] else 'no win'}.",
                  "", "Same seeds, description only:", "",
                  f"- against MagicLP-3: {cell(verdict[START])}.", f"- against Deep v21: {cell(verdict[DEEP])}."]
    lines += ["", f"Heldout-64, mirrored deals. Fixed budget: marks {FIRST_MARK}-{LAST_MARK}, no plateau stop. The verdict "
              "rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--source", required=True, help="E21's finished root")
    parser.add_argument("--root", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    kit, runs = Path(args.kit).resolve(), Path(args.runs).resolve()
    source, root = Path(args.source).resolve(), Path(args.root).resolve()
    actor = kit / "target/release/examples/mlp_actor.exe"
    pack = kit / "etl/sim/sim_FRA.json.gz"
    pod = kit / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    decks, heldout = runs / "e11/decks/pool-all.json", runs / "e11/decks/heldout-64.json"
    table = runs / "e11/cardfeat.npz"
    init = source / "init/magiclp3.pt"  # train.py needs --init for the KL anchor; a resume takes the run's own state

    e21 = json.loads((source / "summary.json").read_text())
    if e21.get("stopped", {}).get("mark") != E21_LAST or e21["best_net"]["path"] != str(source / "nets" / f"{INCUMBENT}.bin"):
        raise RuntimeError("E21 did not end where this driver expects")
    fixed = {START: runs / "magiclp/magiclp-3.bin", INCUMBENT: source / "nets" / f"{INCUMBENT}.bin"}
    fixed.update({soup(k): source / "nets" / f"{soup(k)}.bin" for k in range(FIRST_MARK - LOOKBACK, FIRST_MARK)})
    if digest(fixed[INCUMBENT]) != e21["best_net"]["sha256"]:
        raise RuntimeError("E21's L_12 changed")

    frozen = {"kit": json.loads((kit / "manifest.json").read_text()), "recipe": RECIPE, "seeds": list(SEEDS),
              "mark_updates": MARK_UPDATES, "snapshot_every": SNAPSHOT_EVERY, "late": LATE,
              "marks": [FIRST_MARK, LAST_MARK], "lookback": LOOKBACK, "pairs": PAIRS, "track_pairs": TRACK_PAIRS,
              "verdict_pairs": VERDICT_PAIRS, "track": list(TRACK), "fresh": list(FRESH), "gauntlet": DEEP,
              "workers": args.workers, "source": str(source),
              "input_sha256": {p.name: digest(p) for p in [decks, heldout, table, pod, init, *fixed.values()]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_long.py",
                                                            HERE / "train_v21.py", *sorted(HERE.parent.glob("*.py"))]}}
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen configuration, inputs or source changed; use a new root")
    write_json(manifest, frozen)
    (root / "nets").mkdir(exist_ok=True)
    (root / "evals").mkdir(exist_ok=True)

    import average  # noqa: E402

    def adopt(seed: int) -> Path:
        """The seed's E21 run, copied once (a half-finished copy is redone) and checked to stand at E21's end."""
        run = root / f"seed-{seed}"
        if not run.exists():
            tmp = root / f"seed-{seed}.copying"
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(source / f"seed-{seed}", tmp)
            done = metrics(tmp / "train")
            if len(done) != E21_LAST * MARK_UPDATES or json.loads((tmp / "train/state.json").read_text())["iteration"] != len(done):
                raise RuntimeError(f"E21 seed {seed} does not stand at update {E21_LAST * MARK_UPDATES}")
            tmp.rename(run)
        return run

    def play(a: str, b: str, seed: int, pairs: int, out: Path) -> dict:
        path = Path(str(out) + ".json")
        if not path.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(heldout), "--a", a, "--b", b,
                            "--knowledge", "format-pool-v1", "--workers", str(args.workers), "--pairs", str(pairs),
                            "--limit", str(pairs), "--seed", str(seed), "--out", str(out)], check=True)
        report = json.loads(path.read_text())
        totals = report["totals"]
        if report["pairs"] != pairs or totals.get("games") != 2 * pairs or any(totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise RuntimeError(f"Invalid report {path}")
        return report

    def train(run: Path, seed: int, iters: int) -> list[dict]:
        work = run / "train"
        done = metrics(work)
        if len(done) < iters and not (done and unhealthy(done[-1])):
            with (run / "train.log").open("ab") as log:
                subprocess.run([sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack),
                                "--decks", str(decks), "--eval-decks", str(pod), "--work", str(work), "--init", str(init),
                                "--card-features", str(table), "--delta-decay", "1.0", "--iters", str(iters), "--games", "100",
                                "--workers", str(args.workers), "--threads", str(args.workers), "--device", "cpu", "--seed", str(seed),
                                "--snapshot-every", str(SNAPSHOT_EVERY), "--probe-pairs", "200", "--rate-pairs", "200",
                                "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0",
                                "--ref-refresh", "25", "--gauntlet", f"{DEEP}@format-pool-v1", *RECIPE],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        return metrics(work)

    def speed(rows: list[dict]) -> dict:
        return {"update_s": sum(r["wall_s"] for r in rows) / len(rows), "act_s": sum(r["act_s"] for r in rows) / len(rows),
                "learn_s": sum(r["learn_s"] for r in rows) / len(rows),
                "decisions_per_s": sum(r["recorded"] for r in rows) / sum(r["wall_s"] for r in rows),
                "adv_std": sum(r.get("adv_std", float("nan")) for r in rows) / len(rows),
                "explained_var": sum(r.get("explained_variance", float("nan")) for r in rows) / len(rows)}

    summary: dict = {"marks": {}, "failed": {}, "reports": {}, "scores": {},
                     "e21_l12": cell(e21["marks"][str(E21_LAST)]["start"])}
    nets = dict(fixed)

    def save() -> None:
        write_json(root / "summary.json", summary)
        write_result(root, summary)

    def averaged(parts: list[Path], out: Path) -> Path:
        if not out.exists():
            header, tensors = average.average(parts)
            average.write_weights(out, header, tensors)
            write_json(Path(str(out) + ".json"), {"inputs": [{"path": str(p), "sha256": digest(p)} for p in parts],
                                                  "output_sha256": digest(out)})
        return out

    def evaluate(task: dict) -> dict:
        def side(who: str) -> str:
            return f"mlp:{nets[who]}" if who in nets else who
        report = play(side(task["a"]), side(task["b"]), task["seed"], task["pairs"], root / "evals" / name(task))
        row = {**task, "score": report["score"], "paired_se": report["paired_se"]}
        summary["reports"][name(task)] = row
        return row

    runs_by_seed = {seed: adopt(seed) for seed in SEEDS}
    scores = summary["scores"]
    for mark in range(FIRST_MARK, LAST_MARK + 1):
        iters, swas, decisions = mark * MARK_UPDATES, [], 0
        for seed in SEEDS:
            run = runs_by_seed[seed]
            print(json.dumps({"state": "training", "mark": mark, "seed": seed}), flush=True)
            rows = train(run, seed, iters)
            if len(rows) < iters or unhealthy(rows[-1]):
                summary["failed"] = {"seed": seed, "mark": mark, "updates": len(rows), "alarms": rows[-1].get("alarms") if rows else None}
                break
            snaps = [run / "train/pool" / f"snap-{iters - k * SNAPSHOT_EVERY:06d}.bin" for k in range(LATE)]
            swas.append(averaged(snaps, root / "nets" / f"s{seed}-k{mark:02d}.bin"))
            decisions = max(decisions, sum(r["recorded"] for r in rows[:iters]))
            last_speed = speed(rows[iters - MARK_UPDATES:iters])
        if summary["failed"]:
            summary["stopped"] = {"mark": mark - 1, "reason": "unhealthy update", "best": best_mark(scores)}
            break
        nets[soup(mark)] = averaged(swas, root / "nets" / f"{soup(mark)}.bin")
        print(json.dumps({"state": "evaluating", "mark": mark}), flush=True)
        rows = [evaluate(t) for t in track_plan(mark)]
        start = pooled([r for r in rows if r["b"] == START])
        summary["marks"][str(mark)] = {"decisions": decisions, "speed": last_speed, "start": start,
                                       DEEP: pooled([r for r in rows if r["b"] == DEEP]),
                                       "lookback": pooled([r for r in rows if r.get("lookback")])}
        scores[mark] = start["score"]
        if mark == LAST_MARK:
            summary["stopped"] = {"mark": mark, "reason": "budget", "best": best_mark(scores)}
        save()

    best = summary.get("stopped", {}).get("best")
    if best:
        print(json.dumps({"state": "verdict", "best": best}), flush=True)
        rows = [evaluate(t) for t in verdict_plan(best)]
        summary["verdict"] = {b: pooled([r for r in rows if r["b"] == b]) for b in (INCUMBENT, START, DEEP)}
        summary["best_net"] = {"path": str(nets[soup(best)]), "sha256": digest(nets[soup(best)])}
    save()
    print(json.dumps({"state": "done"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
