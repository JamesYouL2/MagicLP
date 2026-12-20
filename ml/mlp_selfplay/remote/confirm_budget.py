"""E48 driver: does E47's shorter recipe hold on sets outside E44's training, and with other training seeds?

docs/GENERALIZATION-PLAN.md, section 2. E47 found on TRK that 1,000 updates from E44's six-set net come within two
points of the full recipe, 1,500 updates from MagicLP-7. TRK was development data and each net was one training run.
Here both recipes train on each of the plan's sets with each of its training seeds (a cell):

    six   E44's last-mark SWA, folded for the set (W . its card features), then short_updates updates
    m7    MagicLP-7 with the set's card rows from its FRA-fitted feature map, then full_updates updates

Same decks, deals, recipe and opponents as E45 (train.py). In every cell the six net plays the m7 net, and both play
the plan's Deeps. The rule needs every cell to pass. Rerun to resume.

    python confirm_budget.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from race import ACTOR, KNOWLEDGE, LATE, RECIPE, digest, write_json  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e48.json"
ARMS = ("six", "m7")


def cells(plan: dict) -> list[tuple[str, int]]:
    """Both sets on the first seed, then both on the second, so a stopped run still covers each set once."""
    return [(s, seed) for seed in plan["seeds"] for s in plan["sets"]]


def updates(plan: dict, arm: str) -> int:
    return plan["short_updates"] if arm == "six" else plan["full_updates"]


def deck_pairs(plan: dict, name: str) -> int:
    n = plan["sets"][name]["eval_decks"]["decks"]
    return n * (n - 1) // 2


def matches(plan: dict) -> list[dict]:
    """One cell's verdict matches, the rule's first."""
    return [{"a": "six", "b": "m7", "deals": plan["h2h_deals"]},
            *({"a": arm, "b": deep, "deals": plan["deep_deals"]} for deep in plan["deeps"] for arm in ARMS)]


def qualifies(plan: dict, r: dict) -> bool:
    return r["score"] - 2 * r["paired_se"] > plan["margin"]


def rule(plan: dict, reports: dict) -> dict:
    """Each finished cell's test and, once every cell is in, the call."""
    out: dict = {"cells": {}}
    for name, seed in cells(plan):
        r = reports.get(f"{name}:{seed}:six:m7")
        if r is not None:
            out["cells"][f"{name}:{seed}"] = qualifies(plan, r)
    if len(out["cells"]) == len(cells(plan)):
        out["confirmed"] = all(out["cells"].values())
    return out


def fold(snaps: list[Path], table: np.ndarray, home: str, path: Path) -> Path:
    """The SWA of a six-set run's snapshots with `table`'s cards: sixset.py's build_nets for one set."""
    w = np.mean([np.load(f"{s}-w.npz")["w"] for s in snaps], axis=0)
    header, tensors = average.average([f"{s}-{home}.bin" for s in snaps])
    average.write_weights(path, header, [("emb.weight", (table @ w).astype(np.float32)),
                                         *((n, a) for n, a in tensors if n != "emb.weight")])
    return path


def write_result(out: Path, plan: dict, summary: dict) -> None:
    short, full = plan["short_updates"], plan["full_updates"]
    lines = [f"# {plan['name']}: {short:,} updates from the six-set net against {full:,} from MagicLP-7, on new sets "
             f"({plan['engine']})", "",
             f"`six` starts from E44's six-set net and trains {short:,} updates; `m7` starts from MagicLP-7 and trains "
             f"{full:,}. Both train on one set's human trophy decks. Nets are the SWA of the last {LATE} snapshots.", "",
             "| set | training seed | a | b | pairs | score of a | capped games |", "|---|---|---|---|---|---|---|"]
    for r in summary["reports"].values():
        lines.append(f"| {r['set']} | {r['train_seed']} | {r['a']} | {r['b']} | {r['pairs']:,} | "
                     f"{r['score']:.4f} ± {r['paired_se']:.4f} | {r['capped']} |")
    for r in summary["timed_out"]:
        lines.append(f"| {r['set']} | {r['train_seed']} | {r['a']} | {r['b']} | {r['pairs']:,} | timed out, not scored | |")
    lines += ["", "| set | training seed | arm | updates | box hours | decisions | updates with an invalid action | "
              "self-play calls killed as hung |", "|---|---|---|---|---|---|---|---|"]
    for x in summary["training"].values():
        lines.append(f"| {x['set']} | {x['train_seed']} | {x['arm']} | {x['updates']:,} | {x['hours']:.1f} | "
                     f"{x['decisions']:,} | {x['invalid_updates']} | {x['hung_calls']} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    for cell, ok in summary.get("rule", {}).get("cells", {}).items():
        lines.append(f"- {cell.replace(':', ', training seed ')}: passes **{ok}**.")
    if "confirmed" in summary.get("rule", {}):
        lines.append(f"- Shorter recipe confirmed: **{summary['rule']['confirmed']}**.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="2 and 3 updates, 8-pair matches, one seed")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    every = plan["snapshot_every"]
    if args.smoke:
        plan = {**plan, "short_updates": 2, "full_updates": 3, "seeds": plan["seeds"][:1], "games": 12}
        every = 1
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    pack = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in ("FRA", *plan["sets"])}
    decks = {(s, k): runs / plan["decks_dir"] / x[k]["file"] for s, x in plan["sets"].items()
             for k in ("train_decks", "eval_decks")}
    magiclp = runs / plan["incumbent"]["path"]
    for path, want in [(magiclp, plan["incumbent"]["sha256"]),
                       *((p, plan["sets"][s][k]["sha256"]) for (s, k), p in decks.items())]:
        if digest(path) != want:
            raise SystemExit(f"{path} is not the plan's file")
    six = plan["six"]
    snaps = [runs / six["pool"] / f"snap-{i:06d}" for i in six["snapshots"]]
    for sub in ("nets", "evals", "init"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    import torch  # noqa: E402
    import train_multi  # noqa: E402
    from net import MlpNet  # noqa: E402

    def table_of(path: Path) -> np.ndarray:
        with gzip.open(path) as handle:
            return train_multi.feature_table(json.load(handle), [])

    # The folding must give back E44's own net for the set E44 folded, from the pack E44 used.
    check = fold(snaps, table_of(runs / six["check"]["pack"]), six["home"], out / "init" / "fold-check.bin")
    if digest(check) != digest(runs / six["check"]["net"]):
        raise SystemExit(f"folding the six-set net does not reproduce {six['check']['net']}")

    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE,
              "input_sha256": {str(p.name): digest(p) for p in [*pack.values(), *decks.values(), magiclp, check,
                               *(Path(f"{s}{e}") for s in snaps for e in ("-w.npz", f"-{six['home']}.bin"))]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "race.py",
                                HERE / "train_v21.py", *sorted(HERE.parent.glob("*.py"))]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"training": {}, "reports": {}, "timed_out": []}

    def save() -> None:
        summary["rule"] = rule(plan, summary["reports"])
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    _, base = average.read_weights(magiclp)
    shape = {n: a.shape for n, a in base}
    sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
             "head": shape["v1.weight"][0], "depth": sum(n.startswith("tr") and n.endswith(".weight") for n in shape),
             "attn": 0, "heads": 4}

    def inputs(name: str) -> tuple[Path, dict[str, Path]]:
        """The set's card-feature table and each arm's starting checkpoint."""
        features = out / "init" / f"{name}-cardfeat.npz"
        if not features.exists():
            subprocess.run([sys.executable, str(HERE.parent / "card_features.py"), "--pack", str(pack[name]), "--out",
                            str(features)], check=True, stdout=subprocess.DEVNULL)
        start = {"six": out / "init" / f"{name}-six.bin", "m7": out / "init" / f"{name}-m7" / "feat.bin"}
        if not start["six"].exists():
            fold(snaps, table_of(pack[name]), six["home"], start["six"])
        if not start["m7"].exists():
            subprocess.run([sys.executable, str(HERE.parent / "transfer.py"), "--net", str(magiclp), "--source",
                            str(pack["FRA"]), "--target", str(pack[name]), "--out", str(start["m7"].parent)],
                           check=True, stdout=subprocess.DEVNULL)
        encoder = out / "init" / f"{name}-encoder"
        if not encoder.with_suffix(".json").exists():
            subprocess.run([str(actor), "encoder", "--pack", str(pack[name]), "--decks", str(decks[name, "train_decks"]),
                            "--workers", "1", "--out", str(encoder)], check=True, stdout=subprocess.DEVNULL)
        report = json.loads(encoder.with_suffix(".json").read_text())
        if report["engine"] != plan["engine"]:
            raise SystemExit(f"the kit reports {report['engine']}, the plan wants {plan['engine']}")
        ckpt = {}
        for arm in ARMS:
            ckpt[arm] = out / "init" / f"{name}-{arm}.pt"
            if not ckpt[arm].exists():
                net = MlpNet(report["encoder"], **sizes)
                net.load_state_dict({n: torch.from_numpy(a.copy()) for n, a in average.read_weights(start[arm])[1]})
                torch.save({"net": net.state_dict(), "sizes": sizes, "encoder": report["encoder"]}, ckpt[arm])
        return features, ckpt

    def train(name: str, seed: int, arm: str) -> Path:
        n = updates(plan, arm)
        net = out / "nets" / f"{name}-s{seed}-{arm}.bin"
        work = out / f"{name}-s{seed}-{arm}"
        metrics = work / "metrics.jsonl"
        read = lambda: [json.loads(x) for x in metrics.read_text().splitlines()] if metrics.exists() else []  # noqa: E731
        if len(read()) < n:
            features, ckpt = inputs(name)
            work.mkdir(exist_ok=True)
            print(json.dumps({"state": "training", "set": name, "seed": seed, "arm": arm, "updates": n}), flush=True)
            cmd = [sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack[name]),
                   "--decks", str(decks[name, "train_decks"]), "--eval-decks", str(decks[name, "eval_decks"]),
                   "--work", str(work), "--init", str(ckpt[arm]), "--card-features", str(features), "--delta-decay", "1.0",
                   "--iters", str(n), "--games", str(plan["games"]), "--workers", str(args.workers),
                   "--threads", str(args.workers), "--device", "cpu", "--seed", str(seed), "--snapshot-every", str(every),
                   "--probe-pairs", "200", "--rate-vs", "", "--gauntlet", f"{plan['partner']}@{KNOWLEDGE}",
                   "--actor-timeout", str(plan["actor_timeout_s"]), *RECIPE]
            with (out / f"{work.name}.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        rows = read()[:n]
        if len(rows) < n or unhealthy({**rows[-1], "invalid": 0}):
            raise SystemExit(f"{work.name}: training stopped at update {len(rows)} of {n}")
        summary["training"][work.name] = {
            "set": name, "train_seed": seed, "arm": arm, "updates": n, "hours": sum(r["wall_s"] for r in rows) / 3600,
            "decisions": sum(r["recorded"] for r in rows), "invalid_updates": sum(bool(r["invalid"]) for r in rows),
            "hung_calls": sum(r.get("hung", 0) for r in rows)}
        if not net.exists():
            head, avg = average.average([work / "pool" / f"snap-{n - k * every:06d}.bin" for k in range(LATE) if n > k * every])
            average.write_weights(net, head, avg)
        save()
        return net

    def match(m: dict, name: str, seed: int, nets: dict[str, Path]) -> None:
        row = {**m, "set": name, "train_seed": seed, "deal_seed": plan["fresh"][plan["seeds"].index(seed)],
               "pairs": 8 if args.smoke else deck_pairs(plan, name) * m["deals"]}
        report = out / "evals" / f"{name}-s{seed}-{m['a']}-vs-{m['b']}.json"
        if not report.exists():
            print(json.dumps({"state": "match", **row}), flush=True)
            side = [f"mlp:{nets[x]}" if x in nets else x for x in (m["a"], m["b"])]
            try:
                subprocess.run([str(actor), "eval", "--pack", str(pack[name]), "--decks", str(decks[name, "eval_decks"]),
                                "--a", side[0], "--b", side[1], "--knowledge", KNOWLEDGE, "--workers", str(args.workers),
                                "--pairs", str(m["deals"]), "--limit", str(row["pairs"]), "--seed", str(row["deal_seed"]),
                                "--out", str(report.with_suffix(""))], check=True, stdout=subprocess.DEVNULL,
                               timeout=plan["eval_timeout_s"])
            except subprocess.TimeoutExpired:
                if m["b"] == "m7":  # the rule reads it: leave the cell incomplete for a person to resolve
                    raise
                print(json.dumps({"state": "timed out", **row}), flush=True)
                if row not in summary["timed_out"]:
                    summary["timed_out"].append(row)
                return save()
        r = json.loads(report.read_text())
        t = r["totals"]
        if r["pairs"] != row["pairs"] or t["games"] != 2 * row["pairs"] or any(t.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise SystemExit(f"Invalid report {report}")
        summary["timed_out"] = [x for x in summary["timed_out"] if x != row]
        summary["reports"][f"{name}:{seed}:{m['a']}:{m['b']}"] = {**row, "score": r["score"], "paired_se": r["paired_se"],
                                                                  "capped": t.get("capped", 0)}
        save()

    for name, seed in cells(plan):
        nets = {arm: train(name, seed, arm) for arm in ARMS}
        for m in matches(plan):
            match(m, name, seed, nets)
    print(json.dumps({"state": "done", "rule": summary["rule"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
