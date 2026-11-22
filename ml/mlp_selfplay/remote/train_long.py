"""E21: the E19/E20 recipe (GAE lambda 0.9, cap 1e-4) trained from MagicLP-3 until a long plateau, CPU only.

MagicLP-3 is E19's `lam90` mark-6 soup (`magiclp-3.bin`, promoted 2026-11-21 after it scored 0.536 +- 0.006
against MagicLP-2 on E20's unused seeds 950M/960M). Since E13, more training has been the one change that
pays steadily (about +0.01 per 10M decisions per seed), and E20 left the lambda 0.9 runs still rising. This
experiment asks how far that goes.

One arm, seeds 31 and 47, each a single continuous run from MagicLP-3 with a new optimizer and E13's lrdown
recipe (reference refresh every 25 updates, pool-all decks, adaptive KL target 0.01, deep-format-v21 as the
gauntlet bot), as E17-E20. A mark is MARK_UPDATES updates (about 2.5M recorded decisions per seed). At mark k
the read net L_k is the soup of the two seeds' SWAs (each the last four 25-update snapshots).

Tracking, every mark, on heldout-64:
- L_k against MagicLP-3 on seeds 770M/780M, TRACK_PAIRS mirrored deals each (pooled standard error about
  0.003). This score drives the stopping rule and picks the best mark.
- Description: L_k against deep-format-v21 (770M, PAIRS deals) and, from mark 4, against L_{k-4}
  (770M/780M, PAIRS each), which does not saturate the way a score against a fixed net can.

Stopping rule, fixed before launch: from mark PLATEAU_MIN on, stop once none of the last PLATEAU_PATIENCE
marks (20M decisions per seed) beats the best earlier tracking score by PLATEAU_GAIN. L_0 is MagicLP-3
itself, scored 0.5. MAX_MARKS (100M decisions per seed) is the ceiling. A run that ends an update skipped,
invalid or with a KL spike also stops the experiment.

Verdict, read once after the stop, on seeds 970M/980M, which no experiment has used: the best mark's soup
(highest tracking score, the later mark on a tie) against MagicLP-3, PAIRS deals per seed, by E13's rule
(above 0.5 by more than two pooled standard errors and above 0.5 on both seeds). If it wins, it is the
candidate for MagicLP-4. Beside it, as description, the same soup against MagicLP-2 and deep-format-v21 on
those seeds.

    python train_long.py --kit KIT --runs RUNS --root OUT [--workers 12]

KIT is a kit.py folder; RUNS holds e11 (decks, card table) and magiclp/magiclp-{2,3}.bin. Rerun to resume:
finished updates, soups and reports are reused.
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

from train_v21 import cell, digest, metrics, pooled, unhealthy, write_json  # noqa: E402

DEEP = "deep-format-v21"
RECIPE = ["--lam", "0.9", "--lr-max", "0.0001"]
SEEDS = (31, 47)
MARK_UPDATES = 250
SNAPSHOT_EVERY = 25
LATE = 4
MAX_MARKS = 40
PLATEAU_MIN = 8
PLATEAU_PATIENCE = 8
PLATEAU_GAIN = 0.01
LOOKBACK = 4
PAIRS = 1000
TRACK_PAIRS = 4000
TRACK = (770_000_000, 780_000_000)
FRESH = (970_000_000, 980_000_000)
START, PREVIOUS = "magiclp3", "magiclp2"


def plateaued(scores: list[float]) -> bool:
    """scores[k] is L_k's tracking score (scores[0] = 0.5, MagicLP-3 itself). True from mark PLATEAU_MIN on
    once none of the last PLATEAU_PATIENCE marks beats the best earlier mark by PLATEAU_GAIN."""
    if len(scores) - 1 < PLATEAU_MIN:
        return False
    return max(scores[-PLATEAU_PATIENCE:]) < max(scores[:-PLATEAU_PATIENCE]) + PLATEAU_GAIN


def best_mark(scores: list[float]) -> int | None:
    """The trained mark with the best tracking score; the later mark on a tie. None before mark 1."""
    if len(scores) < 2:
        return None
    return max(range(1, len(scores)), key=lambda k: (scores[k], k))


def soup(mark: int) -> str:
    return f"L{mark:02d}"


def track_plan(mark: int) -> list[dict]:
    """A mark's tracking reports as {a, b, seed, pairs}; nets by name (L_k, magiclp3) or the Deep label."""
    me = soup(mark)
    out = [{"a": me, "b": START, "seed": s, "pairs": TRACK_PAIRS} for s in TRACK]
    out.append({"a": me, "b": DEEP, "seed": TRACK[0], "pairs": PAIRS})
    if mark >= LOOKBACK:
        back = START if mark == LOOKBACK else soup(mark - LOOKBACK)
        out += [{"a": me, "b": back, "seed": s, "pairs": PAIRS, "lookback": True} for s in TRACK]
    return out


def verdict_plan(mark: int) -> list[dict]:
    me = soup(mark)
    return [{"a": me, "b": b, "seed": s, "pairs": PAIRS} for b in (START, PREVIOUS, DEEP) for s in FRESH]


def name(t: dict) -> str:
    return f"{t['seed']}-{t['a']}-vs-{t['b']}-{t['pairs']}"


def write_result(root: Path, summary: dict) -> None:
    lines = ["# E21: lambda 0.9 from MagicLP-3 until a long plateau, CPU only", "",
             "L_k is the soup of both seeds' SWAs at mark k. Tracking seeds 770M/780M "
             f"({TRACK_PAIRS:,} deals each against MagicLP-3; Deep on 770M only, {PAIRS:,} deals).", "",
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
        head = verdict[START]
        lines += ["", f"## Verdict, fresh seeds {FRESH[0]:,} / {FRESH[1]:,}", "",
                  f"- L_{stopped['best']} against MagicLP-3: {cell(head)} (seeds "
                  f"{' / '.join(f'{x:.3f}' for x in head['seeds'])}): {'wins' if head['wins'] else 'no win'}.",
                  "", "Same seeds, description only:", "",
                  f"- against MagicLP-2: {cell(verdict[PREVIOUS])}.", f"- against Deep v21: {cell(verdict[DEEP])}."]
    lines += ["", f"Heldout-64, mirrored deals. Stop: from mark {PLATEAU_MIN}, none of the last {PLATEAU_PATIENCE} marks "
              f"beats the best earlier one by {PLATEAU_GAIN}; ceiling mark {MAX_MARKS}. The verdict rule: above 0.5 by more "
              "than 2 pooled standard errors and above 0.5 on both seeds.", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    kit, runs, root = Path(args.kit).resolve(), Path(args.runs).resolve(), Path(args.root).resolve()
    actor = kit / "target/release/examples/mlp_actor.exe"
    pack = kit / "etl/sim/sim_FRA.json.gz"
    pod = kit / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    decks, heldout = runs / "e11/decks/pool-all.json", runs / "e11/decks/heldout-64.json"
    table = runs / "e11/cardfeat.npz"
    fixed = {START: runs / "magiclp/magiclp-3.bin", PREVIOUS: runs / "magiclp/magiclp-2.bin"}
    (root / "init").mkdir(parents=True, exist_ok=True)

    import torch  # noqa: E402
    import average  # noqa: E402
    from net import MlpNet  # noqa: E402

    def init_checkpoint() -> Path:
        """MagicLP-3 as train.py's --init checkpoint, shared by both seeds."""
        out = root / "init" / "magiclp3.pt"
        if out.exists():
            return out
        if not (root / "encoder.json").exists():
            subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(decks), "--workers", "1",
                            "--out", str(root / "encoder")], check=True)
        enc = json.loads((root / "encoder.json").read_text())["encoder"]
        header, tensors = average.read_weights(fixed[START])
        if int.from_bytes(header[9:13], "little"):
            raise RuntimeError("MagicLP-3 has attention blocks; this driver expects the plain net")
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
        work.mkdir(parents=True, exist_ok=True)
        done = metrics(work)
        if len(done) < iters and not (done and unhealthy(done[-1])):
            with (run / "train.log").open("ab") as log:
                subprocess.run([sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack),
                                "--decks", str(decks), "--eval-decks", str(pod), "--work", str(work), "--init", str(init_checkpoint()),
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

    frozen = {"kit": json.loads((kit / "manifest.json").read_text()), "recipe": RECIPE, "seeds": list(SEEDS),
              "mark_updates": MARK_UPDATES, "snapshot_every": SNAPSHOT_EVERY, "late": LATE, "max_marks": MAX_MARKS,
              "plateau": {"min": PLATEAU_MIN, "patience": PLATEAU_PATIENCE, "gain": PLATEAU_GAIN}, "lookback": LOOKBACK,
              "pairs": PAIRS, "track_pairs": TRACK_PAIRS, "track": list(TRACK), "fresh": list(FRESH), "gauntlet": DEEP,
              "workers": args.workers,
              "input_sha256": {p.name: digest(p) for p in [decks, heldout, table, pod, *fixed.values()]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_v21.py",
                                                            *sorted(HERE.parent.glob("*.py"))]}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen configuration, inputs or source changed; use a new root")
    write_json(manifest, frozen)
    (root / "nets").mkdir(exist_ok=True)
    (root / "evals").mkdir(exist_ok=True)
    summary: dict = {"marks": {}, "failed": {}, "reports": {}, "scores": [0.5]}
    nets = {k: v for k, v in fixed.items()}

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

    scores = summary["scores"]
    for mark in range(1, MAX_MARKS + 1):
        iters, swas, decisions = mark * MARK_UPDATES, [], 0
        for seed in SEEDS:
            run = root / f"seed-{seed}"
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
        main_rows = [r for r in rows if r["b"] == START and not r.get("lookback")]
        back = [r for r in rows if r.get("lookback")]
        start = pooled(main_rows)
        summary["marks"][str(mark)] = {"decisions": decisions, "speed": last_speed, "start": start,
                                       DEEP: pooled([r for r in rows if r["b"] == DEEP]),
                                       "lookback": pooled(back) if back else None}
        scores.append(start["score"])
        if plateaued(scores):
            summary["stopped"] = {"mark": mark, "reason": "plateau", "best": best_mark(scores)}
        elif mark == MAX_MARKS:
            summary["stopped"] = {"mark": mark, "reason": "ceiling", "best": best_mark(scores)}
        save()
        if summary.get("stopped"):
            break

    best = summary.get("stopped", {}).get("best")
    if best:
        print(json.dumps({"state": "verdict", "best": best}), flush=True)
        rows = [evaluate(t) for t in verdict_plan(best)]
        summary["verdict"] = {b: pooled([r for r in rows if r["b"] == b]) for b in (START, PREVIOUS, DEEP)}
        summary["best_net"] = {"path": str(nets[soup(best)]), "sha256": digest(nets[soup(best)])}
    save()
    print(json.dumps({"state": "done"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
