"""E16: does training against deep-format-v21 win back what v21 took? CPU only, new engine.

E15 put MagicLP (E14's lrdown2 soup, widened to mlp-enc-v3) at 0.702 against deep-format-v21
and 0.726 against v20. Every run so far trained with v20 as its one gauntlet bot. E16 trains
two arms from MagicLP on sim-engine-v213, each with seeds 31 and 47 and E14's lrdown2 recipe
(cap 3e-5, reference refresh every 25 updates, pool-all decks):

- `v21`: the gauntlet bot is deep-format-v21.
- `control`: the gauntlet bot stays deep-format-v20.

Unlike E13/E14 these runs do not resume a run directory. The old checkpoints are mlp-enc-v2,
so each run starts from the widened MagicLP weights with a new optimizer, an empty snapshot
pool and new gauntlet standings. The control carries that restart too, which is why the
verdict is `v21` against `control`, not against MagicLP.

A mark is MARK_UPDATES updates (about 2.5M recorded decisions). At each mark an arm's net is
the soup of its two seeds' SWAs (the last four 25-update snapshots). Tracking reports on
heldout-64, seeds 770M/780M: each soup against MagicLP (both seeds) and against v21 and v20
(770M), and `v21` against `control` (both seeds).

The verdict is read once, at the last mark, on seeds 870M/880M, which have picked nothing.
Fixed before launch, E13's rule (above 0.5 by more than two pooled standard errors and above
0.5 on both seeds):

- Training against v21 pays if `v21`'s soup beats `control`'s soup.
- Beside it, as description: both soups against v21, v20 and MagicLP on the same seeds.

    python train_v21.py --kit KIT --runs RUNS --root OUT [--marks 4] [--workers 12]
    python train_v21.py ... --pilot 10    # time 10 updates of v21/seed 31 in OUT/pilot, then stop

KIT is a kit.py folder; RUNS holds e11 (decks, card table) and magiclp/magiclp-2.bin. A run
that ends an update skipped, invalid or with a KL spike stops its arm. Rerun to resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

V20, V21 = "deep-format-v20", "deep-format-v21"
ARMS = {"v21": V21, "control": V20}
TREATMENT, CONTROL = "v21", "control"
SEEDS = (31, 47)
MARK_UPDATES = 250
SNAPSHOT_EVERY = 25
LATE = 4
PAIRS = 1000
TRACK = (770_000_000, 780_000_000)
FRESH = (870_000_000, 880_000_000)
WIN_SE = 2.0


def plan(mark: int, last: bool) -> list[dict]:
    """A mark's reports as {a, b, seed}: soups by arm name, `magiclp`, or a bot label."""
    out = []
    for seeds, deep_seeds in ((TRACK, TRACK[:1]), *([(FRESH, FRESH)] if last else [])):
        for arm in ARMS:
            out += [{"a": arm, "b": "magiclp", "seed": s} for s in seeds]
            out += [{"a": arm, "b": deep, "seed": s} for deep in (V21, V20) for s in deep_seeds]
        out += [{"a": TREATMENT, "b": CONTROL, "seed": s} for s in seeds]
    return [{**t, "mark": mark} for t in out]


def name(t: dict) -> str:
    return f"m{t['mark']:02d}-{t['seed']}-{t['a']}-vs-{t['b']}"


def pooled(rows: list[dict]) -> dict:
    score = sum(r["score"] for r in rows) / len(rows)
    se = math.sqrt(sum(r["paired_se"] ** 2 for r in rows)) / len(rows)
    return {"score": score, "se": se, "seeds": [r["score"] for r in rows],
            "wins": score - WIN_SE * se > 0.5 and all(r["score"] > 0.5 for r in rows)}


def unhealthy(row: dict) -> bool:
    return bool(row.get("skipped") or row.get("invalid") or "kl_spike" in row.get("alarms", []))


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def metrics(train_dir: Path) -> list[dict]:
    path = train_dir / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def cell(got: dict | None) -> str:
    return f"{got['score']:.3f} ± {got['se']:.3f}" if got else ""


def write_result(root: Path, summary: dict) -> None:
    lines = ["# E16: training against deep-format-v21, from MagicLP, CPU only", "",
             "Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).", "",
             "| mark | decisions/seed | arm | vs MagicLP | vs v21 | vs v20 | v21 arm vs control |", "|---|---|---|---|---|---|---|"]
    for mark, row in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm in ARMS:
            got = row["track"].get(arm)
            if got:
                lines.append(f"| {mark} | {row['decisions'].get(arm, 0):,} | {arm} | {cell(got['magiclp'])} | {cell(got[V21])} | "
                             f"{cell(got[V20])} | {cell(row['track'].get('head')) if arm == TREATMENT else ''} |")
    verdict = summary.get("verdict")
    if verdict:
        head = verdict["head"]
        lines += ["", f"## Verdict, fresh seeds {FRESH[0]:,} / {FRESH[1]:,}", "",
                  f"- `v21` against `control`: {cell(head)} (seeds {' / '.join(f'{s:.3f}' for s in head['seeds'])}): "
                  f"{'training against v21 pays' if head['wins'] else 'no win'}.", "", "Same seeds, description only:", ""]
        lines += [f"- {arm}: vs MagicLP {cell(verdict[arm]['magiclp'])}, vs v21 {cell(verdict[arm][V21])}, "
                  f"vs v20 {cell(verdict[arm][V20])}." for arm in ARMS]
    if summary.get("failed"):
        lines += ["", "Stopped arms: " + json.dumps(summary["failed"])]
    speed = summary.get("speed")
    if speed:
        lines += ["", f"Speed: {speed['update_s']:.1f} s per update (actor {speed['act_s']:.1f} s, learner {speed['learn_s']:.1f} s), "
                  f"{speed['decisions_per_s']:,.0f} recorded decisions per second."]
    lines += ["", f"Heldout-64, {PAIRS:,} mirrored deals per report. The rule: above 0.5 by more than {WIN_SE:g} pooled "
              "standard errors and above 0.5 on both seeds.", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--marks", type=int, default=4)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()
    kit, runs, root = Path(args.kit).resolve(), Path(args.runs).resolve(), Path(args.root).resolve()
    actor = kit / "target/release/examples/mlp_actor.exe"
    pack = kit / "etl/sim/sim_FRA.json.gz"
    pod = kit / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    decks, heldout = runs / "e11/decks/pool-all.json", runs / "e11/decks/heldout-64.json"
    table, magiclp = runs / "e11/cardfeat.npz", runs / "magiclp/magiclp-2.bin"
    root.mkdir(parents=True, exist_ok=True)

    import torch  # noqa: E402
    import average  # noqa: E402

    def init_checkpoint() -> Path:
        """MagicLP's weights as the checkpoint train.py's --init reads: net, sizes, encoder."""
        out = root / "init.pt"
        if out.exists():
            return out
        subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(decks), "--workers", "1",
                        "--out", str(root / "encoder")], check=True)
        enc = json.loads((root / "encoder.json").read_text())["encoder"]
        header, tensors = average.read_weights(magiclp)
        blocks, heads = (int.from_bytes(header[9:13], "little"), int.from_bytes(header[13:17], "little"))
        shape = {n: a.shape for n, a in tensors}
        sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
                 "head": shape["v1.weight"][0], "depth": 2 + sum(n.startswith("tr") and n.endswith(".weight") and int(n[2:-7]) > 2
                                                                 for n in shape), "attn": blocks, "heads": heads or 4}
        torch.save({"net": {n: torch.from_numpy(a) for n, a in tensors}, "sizes": sizes, "encoder": enc}, out)
        return out

    def train(run: Path, seed: int, gauntlet: str, iters: int) -> list[dict]:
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
                                "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0", "--lr-max", "0.00003",
                                "--ref-refresh", "25", "--gauntlet", f"{gauntlet}@format-pool-v1"],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        return metrics(work)

    if args.pilot:
        started = time.time()
        rows = train(root / "pilot", SEEDS[0], V21, args.pilot)
        steady = rows[1:] or rows
        print(json.dumps({"updates": len(rows), "wall_s": time.time() - started,
                          "update_s": sum(r["wall_s"] for r in steady) / len(steady),
                          "act_s": sum(r["act_s"] for r in steady) / len(steady),
                          "learn_s": sum(r["learn_s"] for r in steady) / len(steady),
                          "recorded": sum(r["recorded"] for r in steady) / len(steady),
                          "kl": [round(r["kl"], 5) for r in rows], "alarms": [r["alarms"] for r in rows]}))
        return 0

    frozen = {"kit": json.loads((kit / "manifest.json").read_text()), "arms": ARMS, "seeds": list(SEEDS), "marks": args.marks,
              "mark_updates": MARK_UPDATES, "pairs": PAIRS, "track": list(TRACK), "fresh": list(FRESH), "win_se": WIN_SE,
              "workers": args.workers, "input_sha256": {p.name: digest(p) for p in [decks, heldout, table, magiclp, pod]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), *sorted(HERE.parent.glob("*.py"))]}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen configuration, inputs or source changed; use a new root")
    write_json(manifest, frozen)
    (root / "nets").mkdir(exist_ok=True)
    (root / "evals").mkdir(exist_ok=True)
    summary: dict = {"marks": {}, "failed": {}, "reports": {}}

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

    def evaluate(task: dict, nets: dict) -> dict:
        def side(who: str) -> str:
            return f"mlp:{nets[who]}" if who in nets else who
        out = root / "evals" / name(task)
        path = Path(str(out) + ".json")
        if not path.exists():
            subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(heldout), "--a", side(task["a"]),
                            "--b", side(task["b"]), "--knowledge", "format-pool-v1", "--workers", str(args.workers),
                            "--pairs", str(PAIRS), "--limit", str(PAIRS), "--seed", str(task["seed"]), "--out", str(out)], check=True)
        report = json.loads(path.read_text())
        totals = report["totals"]
        if report["pairs"] != PAIRS or totals.get("games") != 2 * PAIRS or any(totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise RuntimeError(f"Invalid report {path}")
        row = {**task, "score": report["score"], "paired_se": report["paired_se"]}
        summary["reports"][name(task)] = row
        return row

    for mark in range(1, args.marks + 1):
        iters, nets, decisions = mark * MARK_UPDATES, {"magiclp": magiclp}, {}
        for arm, bot in ARMS.items():
            if arm in summary["failed"]:
                continue
            swas = []
            for seed in SEEDS:
                run = root / arm / f"seed-{seed}"
                print(json.dumps({"state": "training", "mark": mark, "arm": arm, "seed": seed}), flush=True)
                rows = train(run, seed, bot, iters)
                if len(rows) < iters or unhealthy(rows[-1]):
                    summary["failed"][arm] = {"seed": seed, "mark": mark, "updates": len(rows), "alarms": rows[-1].get("alarms") if rows else None}
                    break
                snaps = [run / "train/pool" / f"snap-{iters - k * SNAPSHOT_EVERY:06d}.bin" for k in range(LATE)]
                swas.append(averaged(snaps, root / "nets" / f"{arm}-s{seed}-k{mark:02d}.bin"))
                decisions[arm] = sum(r["recorded"] for r in rows)
                steady = rows[-MARK_UPDATES:]
                summary["speed"] = {"update_s": sum(r["wall_s"] for r in steady) / len(steady),
                                    "act_s": sum(r["act_s"] for r in steady) / len(steady),
                                    "learn_s": sum(r["learn_s"] for r in steady) / len(steady),
                                    "decisions_per_s": sum(r["recorded"] for r in steady) / sum(r["wall_s"] for r in steady)}
            if len(swas) == len(SEEDS):
                nets[arm] = averaged(swas, root / "nets" / f"{arm}-k{mark:02d}.bin")
            save()
        last = mark == args.marks
        print(json.dumps({"state": "evaluating", "mark": mark}), flush=True)
        rows = [evaluate(t, nets) for t in plan(mark, last) if t["a"] in nets and (t["b"] in nets or t["b"] in (V20, V21))]

        def read(a: str, b: str, seeds: tuple) -> dict | None:
            got = [r for r in rows if r["a"] == a and r["b"] == b and r["seed"] in seeds]
            return pooled(got) if got else None

        def table_for(seeds: tuple, deep_seeds: tuple) -> dict:
            out = {arm: {"magiclp": read(arm, "magiclp", seeds), V21: read(arm, V21, deep_seeds), V20: read(arm, V20, deep_seeds)}
                   for arm in ARMS if arm in nets}
            out["head"] = read(TREATMENT, CONTROL, seeds)
            return out

        summary["marks"][str(mark)] = {"decisions": decisions, "track": table_for(TRACK, TRACK[:1])}
        if last and TREATMENT in nets and CONTROL in nets:
            summary["verdict"] = table_for(FRESH, FRESH)
        save()
    print(json.dumps({"state": "done"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
