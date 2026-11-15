"""E17: does a larger network pay? PPO from MagicLP grown wider or deeper, CPU only.

E13, E14 and E16 varied the step size, the batch size, the logit-gap penalty and the
gauntlet bot on MagicLP's network (emb 64, obj 128, trunk 512, head 256, two trunk layers).
Each was worth 0.02 or less. E17 varies the network. `grow.py` turns MagicLP into a larger
net that plays identically at the start, so every arm begins at MagicLP's strength:

- `control`: MagicLP's own sizes.
- `wide`: obj 256, trunk 1024, head 512 (twice as wide; the card embedding stays 64).
- `deep`: a third trunk layer, same widths.

Each arm trains seeds 31 and 47 from one shared starting net with a new optimizer, E13's
lrdown recipe (learning-rate cap 1e-4, reference refresh every 25 updates, pool-all decks)
and deep-format-v21 as the gauntlet bot. The cap is 1e-4, not E14's 3e-5: at 3e-5 E16's
runs moved 0.00018 KL per update, too little for new units to learn in this budget.

A mark is MARK_UPDATES updates (about 2.5M recorded decisions). At each mark an arm's net is
the soup of its two seeds' SWAs (the last four 25-update snapshots). Tracking reports on
heldout-64, seeds 770M/780M: each soup against MagicLP (both seeds) and deep-format-v21
(770M), and each treatment against `control` (both seeds).

The verdict is read once, at the last mark, on seeds 890M/900M, which have picked nothing.
Fixed before launch, E13's rule (above 0.5 by more than two pooled standard errors and above
0.5 on both seeds):

- Width pays if `wide`'s soup beats `control`'s soup. This is the question E17 was run for.
- Depth pays if `deep`'s soup beats `control`'s soup. Second comparison, same rule.
- Beside them, as description: every soup against MagicLP and deep-format-v21.

    python train_wide.py --kit KIT --runs RUNS --root OUT [--marks 4] [--workers 12]
    python train_wide.py ... --pilot 10 --arm wide   # check the grown net, time 10 updates, stop

KIT is a kit.py folder; RUNS holds e11 (decks, card table) and magiclp/magiclp-2.bin. A run
that ends an update skipped, invalid or with a KL spike stops its arm. Rerun to resume.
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
ARMS = {"control": {}, "deep": {"depth": 3}, "wide": {"obj": 256, "trunk": 1024, "head": 512}}
CONTROL = "control"
TREATMENTS = ("wide", "deep")
SEEDS = (31, 47)
GROW_SEED = 17
MARK_UPDATES = 250
SNAPSHOT_EVERY = 25
LATE = 4
PAIRS = 1000
TRACK = (770_000_000, 780_000_000)
FRESH = (890_000_000, 900_000_000)
LR_MAX = "0.0001"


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
    lines = ["# E17: a wider and a deeper network, from MagicLP, CPU only", "",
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
                lines.append(f"- `{arm}` against `control`: {cell(head)} (seeds {' / '.join(f'{s:.3f}' for s in head['seeds'])}): "
                             f"{'wins' if head['wins'] else 'no win'}.")
        lines += ["", "Same seeds, description only:", ""]
        lines += [f"- {arm}: vs MagicLP {cell(verdict[arm]['magiclp'])}, vs Deep v21 {cell(verdict[arm][DEEP])}."
                  for arm in ARMS if arm in verdict]
    if summary.get("failed"):
        lines += ["", "Stopped arms: " + json.dumps(summary["failed"])]
    if summary.get("speed"):
        lines += ["", "Speed, last mark trained:", ""]
        lines += [f"- {arm}: {s['update_s']:.1f} s per update (actor {s['act_s']:.1f} s, learner {s['learn_s']:.1f} s), "
                  f"{s['decisions_per_s']:,.0f} recorded decisions per second." for arm, s in summary["speed"].items()]
    lines += ["", f"Heldout-64, {PAIRS:,} mirrored deals per report. The rule: above 0.5 by more than 2 pooled "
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
    parser.add_argument("--arm", default="wide", choices=sorted(ARMS), help="the arm --pilot times")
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
    import grow  # noqa: E402
    from net import MlpNet, save_weights  # noqa: E402

    def init_checkpoint(arm: str) -> Path:
        """MagicLP grown to the arm's sizes, as train.py's --init checkpoint and as a weight file."""
        out = root / "init" / f"{arm}.pt"
        if out.exists():
            return out
        if not (root / "encoder.json").exists():
            subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(decks), "--workers", "1",
                            "--out", str(root / "encoder")], check=True)
        enc = json.loads((root / "encoder.json").read_text())["encoder"]
        header, tensors = average.read_weights(magiclp)
        if int.from_bytes(header[9:13], "little"):
            raise RuntimeError("MagicLP has attention blocks; grow.py does not handle them")
        shape = {n: a.shape for n, a in tensors}
        old = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
               "head": shape["v1.weight"][0], "depth": sum(n.startswith("tr") and n.endswith(".weight") for n in shape),
               "attn": 0, "heads": 4}
        new = {**old, **ARMS[arm]}
        state = grow.grow({n: torch.from_numpy(a) for n, a in tensors}, enc, old, new, GROW_SEED)
        net = MlpNet(enc, **new)
        net.load_state_dict(state)
        save_weights(net, str(root / "init" / f"{arm}.bin"))
        tmp = out.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "sizes": new, "encoder": enc}, tmp)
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
                                "--decks", str(decks), "--eval-decks", str(pod), "--work", str(work), "--init", str(init_checkpoint(arm)),
                                "--card-features", str(table), "--delta-decay", "1.0", "--iters", str(iters), "--games", "100",
                                "--workers", str(args.workers), "--threads", str(args.workers), "--device", "cpu", "--seed", str(seed),
                                "--snapshot-every", str(SNAPSHOT_EVERY), "--probe-pairs", "200", "--rate-pairs", "200",
                                "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0", "--lr-max", LR_MAX,
                                "--ref-refresh", "25", "--gauntlet", f"{DEEP}@format-pool-v1"],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        return metrics(work)

    def speed(rows: list[dict]) -> dict:
        return {"update_s": sum(r["wall_s"] for r in rows) / len(rows), "act_s": sum(r["act_s"] for r in rows) / len(rows),
                "learn_s": sum(r["learn_s"] for r in rows) / len(rows),
                "decisions_per_s": sum(r["recorded"] for r in rows) / sum(r["wall_s"] for r in rows)}

    if args.pilot:
        started = time.time()
        init_checkpoint(args.arm)
        same = play(f"mlp:{root / 'init' / (args.arm + '.bin')}", f"mlp:{magiclp}", TRACK[0], 200,
                    root / "pilot" / f"{args.arm}-grown-vs-magiclp")
        rows = train(root / "pilot" / args.arm, args.arm, SEEDS[0], args.pilot)
        steady = rows[1:] or rows
        print(json.dumps({"arm": args.arm, "grown_vs_magiclp": {"score": same["score"], "paired_se": same["paired_se"]},
                          "updates": len(rows), "wall_s": time.time() - started, **speed(steady),
                          "recorded": sum(r["recorded"] for r in steady) / len(steady),
                          "kl": [round(r["kl"], 5) for r in rows], "alarms": [r["alarms"] for r in rows]}))
        return 0

    frozen = {"kit": json.loads((kit / "manifest.json").read_text()), "arms": ARMS, "seeds": list(SEEDS), "grow_seed": GROW_SEED,
              "marks": args.marks, "mark_updates": MARK_UPDATES, "pairs": PAIRS, "track": list(TRACK), "fresh": list(FRESH),
              "lr_max": LR_MAX, "gauntlet": DEEP, "workers": args.workers,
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
                decisions[arm] = sum(r["recorded"] for r in rows)
                summary["speed"][arm] = speed(rows[-MARK_UPDATES:])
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
