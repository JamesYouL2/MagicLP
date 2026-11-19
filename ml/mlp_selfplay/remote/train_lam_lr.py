"""E20: lower GAE lambda again (0.8, 0.7, 0.6), and a higher learning-rate cap at 0.9, from MagicLP, CPU only.

E19 (`docs/research/magiclp-e19-2026-11-17`): lambda 0.9 beat 0.98 on fresh seeds (0.515 +- 0.005)
and 0.95 fell just short (0.509). The order followed the noise probe's advantage signal-to-noise
ratios and had not turned at 0.9. Advantages are normalised per minibatch, so a lower lambda cleans
the gradient's direction without shrinking the step. E13 cut the cap from 3e-3 to 1e-4 when the
advantage was noisier, so a cleaner advantage may afford bigger steps. Six arms from MagicLP as it is:

- `control`: lambda 0.9, cap 1e-4. These are E19's `lam90` runs (same kit, recipe and seeds; reused, see below).
- `lam80`, `lam70`, `lam60`: lambda 0.8, 0.7 and 0.6, cap 1e-4.
- `lr2`, `lr4`: lambda 0.9, cap 2e-4 and 4e-4.

Each arm trains seeds 31 and 47 with a new optimizer, E13's lrdown recipe (reference refresh every 25
updates, pool-all decks, adaptive KL target 0.01) and deep-format-v21 as the gauntlet bot, as E17-E19.
A mark is MARK_UPDATES updates (about 2.5M recorded decisions); six marks are about 15M. At each mark
an arm's net is the soup of its two seeds' SWAs (the last four 25-update snapshots). Tracking reports
on heldout-64, seeds 770M/780M: each soup against MagicLP (both seeds) and deep-format-v21 (770M), and
each treatment against `control` (both seeds).

The verdict is read once, at the last mark, on seeds 950M/960M, which no experiment has used. Fixed
before launch, E13's rule (above 0.5 by more than two pooled standard errors and above 0.5 on both
seeds), for each treatment separately:

- A treatment pays if its soup beats `control`'s soup. Five treatments are judged, so expect a
  false win now and then. The arm carried forward is the winner with the highest fresh-seed
  score against `control`. With no winner, lambda 0.9 at cap 1e-4 stays the recipe.
- Beside it, as description: every soup against MagicLP and deep-format-v21.

`control` is E19's `lam90`: the training code (`ml/mlp_selfplay/*.py`) is unchanged since E19's
driver commit and the kit is the same, so E19's `lam90/` runs are copied in as `control/` before
launch (`--reuse-control E19_ROOT`). Its updates are then complete and are not retrained. E19
reported a reused run's final decision count at every mark; this driver counts only each mark's
updates.

    python train_lam_lr.py --kit KIT --runs RUNS --root OUT [--marks 6] [--workers 12] [--reuse-control E19_ROOT]

KIT is a kit.py folder; RUNS holds e11 (decks, card table) and magiclp/magiclp-2.bin. A run that
ends an update skipped, invalid or with a KL spike stops its arm. Rerun to resume.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from train_v21 import cell, digest, metrics, pooled, unhealthy, write_json  # noqa: E402

DEEP = "deep-format-v21"
LR = ["--lr-max", "0.0001"]
ARMS = {"control": ["--lam", "0.9", *LR],
        "lam80": ["--lam", "0.8", *LR], "lam70": ["--lam", "0.7", *LR], "lam60": ["--lam", "0.6", *LR],
        "lr2": ["--lam", "0.9", "--lr-max", "0.0002"], "lr4": ["--lam", "0.9", "--lr-max", "0.0004"]}
CONTROL, TREATMENTS = "control", ("lam80", "lam70", "lam60", "lr2", "lr4")
REUSED = "lam90"  # E19's arm that becomes this experiment's control
SEEDS = (31, 47)
MARK_UPDATES = 250
SNAPSHOT_EVERY = 25
LATE = 4
PAIRS = 1000
TRACK = (770_000_000, 780_000_000)
FRESH = (950_000_000, 960_000_000)


def plan(mark: int, last: bool) -> list[dict]:
    """A mark's reports as {a, b, seed}: soups by arm name, `magiclp`, or the Deep label."""
    out = []
    for seeds, deep_seeds in ((TRACK, TRACK[:1]), *([(FRESH, FRESH)] if last else [])):
        for arm in ARMS:
            out += [{"a": arm, "b": "magiclp", "seed": s} for s in seeds]
            out += [{"a": arm, "b": DEEP, "seed": s} for s in deep_seeds]
        out += [{"a": arm, "b": CONTROL, "seed": s} for arm in TREATMENTS for s in seeds]
    return [{**t, "mark": mark} for t in out]


def name(t: dict) -> str:
    return f"m{t['mark']:02d}-{t['seed']}-{t['a']}-vs-{t['b']}"


def write_result(root: Path, summary: dict) -> None:
    lines = ["# E20: GAE lambda 0.9 (control), 0.8, 0.7, 0.6, and caps 2e-4 and 4e-4 at 0.9, from MagicLP, CPU only", "",
             "Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).", "",
             "| mark | decisions/seed | arm | vs MagicLP | vs Deep v21 | vs control |", "|---|---|---|---|---|---|"]
    for mark, row in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm in ARMS:
            got = row["track"].get(arm)
            if got:
                lines.append(f"| {mark} | {row['decisions'].get(arm, 0):,} | {arm} | {cell(got['magiclp'])} | {cell(got[DEEP])} | "
                             f"{cell(got.get(CONTROL))} |")
    verdict = summary.get("verdict")
    if verdict:
        lines += ["", f"## Verdict, fresh seeds {FRESH[0]:,} / {FRESH[1]:,}", ""]
        for arm in TREATMENTS:
            head = verdict.get(arm, {}).get(CONTROL)
            if head:
                lines.append(f"- `{arm}` against `{CONTROL}`: {cell(head)} (seeds {' / '.join(f'{s:.3f}' for s in head['seeds'])}): "
                             f"{'wins' if head['wins'] else 'no win'}.")
        lines += ["", "Same seeds, description only:", ""]
        lines += [f"- {arm}: vs MagicLP {cell(verdict[arm]['magiclp'])}, vs Deep v21 {cell(verdict[arm][DEEP])}."
                  for arm in ARMS if arm in verdict]
    if summary.get("failed"):
        lines += ["", "Stopped arms: " + json.dumps(summary["failed"])]
    if summary.get("speed"):
        lines += ["", "Speed, last mark trained:", ""]
        lines += [f"- {arm}: {s['update_s']:.1f} s per update (actor {s['act_s']:.1f} s, learner {s['learn_s']:.1f} s), "
                  f"{s['decisions_per_s']:,.0f} recorded decisions per second, advantage std {s['adv_std']:.3f}, "
                  f"explained variance {s['explained_var']:.3f}." for arm, s in summary["speed"].items()]
    lines += ["", f"Heldout-64, {PAIRS:,} mirrored deals per report. The rule: above 0.5 by more than 2 pooled "
              "standard errors and above 0.5 on both seeds.", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--marks", type=int, default=6)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--reuse-control", default="")
    args = parser.parse_args()
    kit, runs, root = Path(args.kit).resolve(), Path(args.runs).resolve(), Path(args.root).resolve()
    actor = kit / "target/release/examples/mlp_actor.exe"
    pack = kit / "etl/sim/sim_FRA.json.gz"
    pod = kit / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    decks, heldout = runs / "e11/decks/pool-all.json", runs / "e11/decks/heldout-64.json"
    table, magiclp = runs / "e11/cardfeat.npz", runs / "magiclp/magiclp-2.bin"
    (root / "init").mkdir(parents=True, exist_ok=True)

    import torch  # noqa: E402
    import average  # noqa: E402
    from net import MlpNet  # noqa: E402

    def init_checkpoint() -> Path:
        """MagicLP as train.py's --init checkpoint, shared by every arm."""
        out = root / "init" / "magiclp.pt"
        if out.exists():
            return out
        if not (root / "encoder.json").exists():
            subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(decks), "--workers", "1",
                            "--out", str(root / "encoder")], check=True)
        enc = json.loads((root / "encoder.json").read_text())["encoder"]
        header, tensors = average.read_weights(magiclp)
        if int.from_bytes(header[9:13], "little"):
            raise RuntimeError("MagicLP has attention blocks; this driver expects the plain net")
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

    def train(run: Path, arm: str, seed: int, iters: int) -> list[dict]:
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
                                "--ref-refresh", "25", "--gauntlet", f"{DEEP}@format-pool-v1", *ARMS[arm]],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        return metrics(work)

    def speed(rows: list[dict]) -> dict:
        return {"update_s": sum(r["wall_s"] for r in rows) / len(rows), "act_s": sum(r["act_s"] for r in rows) / len(rows),
                "learn_s": sum(r["learn_s"] for r in rows) / len(rows),
                "decisions_per_s": sum(r["recorded"] for r in rows) / sum(r["wall_s"] for r in rows),
                "adv_std": sum(r.get("adv_std", float("nan")) for r in rows) / len(rows),
                "explained_var": sum(r.get("explained_variance", float("nan")) for r in rows) / len(rows)}

    if args.reuse_control and not (root / CONTROL).exists():
        subprocess.run(["cp", "-a", str(Path(args.reuse_control) / REUSED), str(root / CONTROL)], check=True)

    frozen = {"kit": json.loads((kit / "manifest.json").read_text()), "arms": ARMS, "seeds": list(SEEDS),
              "marks": args.marks, "mark_updates": MARK_UPDATES, "pairs": PAIRS, "track": list(TRACK), "fresh": list(FRESH),
              "reused_arm": REUSED, "gauntlet": DEEP, "workers": args.workers, "reuse_control": args.reuse_control,
              "input_sha256": {p.name: digest(p) for p in [decks, heldout, table, magiclp, pod]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_v21.py",
                                                            *sorted(HERE.parent.glob("*.py"))]}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen configuration, inputs or source changed; use a new root")
    write_json(manifest, frozen)
    (root / "nets").mkdir(exist_ok=True)
    (root / "evals").mkdir(exist_ok=True)
    summary: dict = {"marks": {}, "failed": {}, "reports": {}, "speed": {}}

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
        report = play(side(task["a"]), side(task["b"]), task["seed"], PAIRS, root / "evals" / name(task))
        row = {**task, "score": report["score"], "paired_se": report["paired_se"]}
        summary["reports"][name(task)] = row
        return row

    for mark in range(1, args.marks + 1):
        iters, nets, decisions = mark * MARK_UPDATES, {"magiclp": magiclp}, {}
        for arm in ARMS:
            if arm in summary["failed"]:
                continue
            swas = []
            for seed in SEEDS:
                run = root / arm / f"seed-{seed}"
                print(json.dumps({"state": "training", "mark": mark, "arm": arm, "seed": seed}), flush=True)
                rows = train(run, arm, seed, iters)
                if len(rows) < iters or unhealthy(rows[-1]):
                    summary["failed"][arm] = {"seed": seed, "mark": mark, "updates": len(rows), "alarms": rows[-1].get("alarms") if rows else None}
                    break
                snaps = [run / "train/pool" / f"snap-{iters - k * SNAPSHOT_EVERY:06d}.bin" for k in range(LATE)]
                swas.append(averaged(snaps, root / "nets" / f"{arm}-s{seed}-k{mark:02d}.bin"))
                decisions[arm] = sum(r["recorded"] for r in rows[:iters])
                summary["speed"][arm] = speed(rows[iters - MARK_UPDATES:iters])
            if len(swas) == len(SEEDS):
                nets[arm] = averaged(swas, root / "nets" / f"{arm}-k{mark:02d}.bin")
            save()
        last = mark == args.marks
        print(json.dumps({"state": "evaluating", "mark": mark}), flush=True)
        rows = [evaluate(t, nets) for t in plan(mark, last) if t["a"] in nets and (t["b"] in nets or t["b"] == DEEP)]

        def read(a: str, b: str, seeds: tuple) -> dict | None:
            got = [r for r in rows if r["a"] == a and r["b"] == b and r["seed"] in seeds]
            return pooled(got) if got else None

        def table_for(seeds: tuple, deep_seeds: tuple) -> dict:
            out = {arm: {"magiclp": read(arm, "magiclp", seeds), DEEP: read(arm, DEEP, deep_seeds)} for arm in ARMS if arm in nets}
            for arm in TREATMENTS:
                if arm in out:
                    out[arm][CONTROL] = read(arm, CONTROL, seeds)
            return out

        summary["marks"][str(mark)] = {"decisions": decisions, "track": table_for(TRACK, TRACK[:1])}
        if last:
            summary["verdict"] = table_for(FRESH, FRESH)
        save()
    print(json.dumps({"state": "done"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
