"""Arms: training runs from one incumbent on one kit, each with its own size and opponents, from one plan file.

retrain.py asks one question per engine cycle (does the recipe still improve the incumbent?). This driver
asks the others, on the same kit and incumbent, with the plan saying what differs between arms:

- `sizes`: grow the incumbent to these layer sizes first (`grow.py`: the grown net plays as the incumbent
  did, so every arm starts level). Omitted, the arm starts from the incumbent itself.
- `partners`: the fixed opponents train.py seats through `--gauntlet`, each weighted by how hard it still is
  (prioritized fictitious self-play): `deep` (the plan's Deep), `incumbent` (the incumbent net, frozen,
  playing its top move as in every report), or a frozen net `{"name", "path", "sha256"}` with a path under
  the runs folder. A partner net with `"search": "K:W:H:Z:G"` plays with decision-time search (the actor's
  `msearch:` seat, in training games and in reports alike). Default `["deep"]`, the retrain recipe's.
- `gauntlet_frac`, `gauntlet_floor`: train.py's share of games for the partners while all are hard, and a
  beaten partner's weight. An exploiter is `partners ["incumbent"]` with both at 1: every training game is
  against the frozen incumbent.
- `teach` (E33): search inside the loop, `{"spec": "K:W:H:Z:G", "frac": F, "coef": C, "tau": T}`. A recorded
  learner seat teaches with chance F: it runs msearch where the gate lets it but plays its own sampled move,
  and learn.py adds C x KL(search target || pi) on those decisions (train.py's `--teach`, `--search-coef`).

Every arm otherwise trains as retrain.py does: seeds 31 and 47, E21's recipe (GAE lambda 0.9, lr cap 1e-4,
reference refresh every 25 updates, adaptive KL target 0.01), pool-all decks, the card-feature table rebuilt
from the kit's pack, a fixed budget of marks with no plateau stop, and an arm that ends an update skipped,
invalid or with a KL spike stops there. Mark k ends at update mark_updates * k; an arm's net at mark k is the
soup of both seeds' SWAs (each the last LATE snapshots), named by the arm.

Reports, all on heldout-64 with mirrored deals. Players are arm names, `incumbent` and `deep`.

- `compare` pairs [a, b] (a an arm) decide: tracked every mark on both tracking seeds (track_pairs deals each),
  and decided once, at the last mark, on the plan's fresh seeds (verdict_pairs each) by E13's rule (above 0.5
  by more than two pooled standard errors and above 0.5 on both seeds). The last mark, not the best, so no
  mark is picked by the seeds that decide.
- The second player of a pair may also be a partner net, by name.
- `describe` pairs are description only: every mark on both tracking seeds (the first only when `deep`
  plays), `pairs` deals each, and at the last mark on both fresh seeds.
- A grown arm's starting net also plays the incumbent once (first tracking seed, 200 deals): it should be
  0.500, since both compute the same function.

    python train_arms.py --plan PLAN --kit KIT --runs RUNS --root OUT [--workers 12]

KIT is a kit.py folder from the plan's simulator commit; RUNS holds e11/decks, the incumbent and any partner
nets at the plan's paths. Rerun to resume: finished updates, soups and reports are reused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from retrain import ACTOR, DEFAULTS, KNOWLEDGE, PACK, POD, short  # noqa: E402
from train_long import LATE, RECIPE, SEEDS  # noqa: E402
from train_v21 import cell, digest, metrics, pooled, unhealthy, write_json  # noqa: E402

DRIVER = "train_arms"
REQUIRED = ("name", "driver", "title", "simulator", "engine", "deep", "incumbent", "marks", "track", "fresh",
            "arms", "compare")
RESERVED = ("incumbent", "deep")
GROWABLE = ("emb", "obj", "trunk", "head", "depth")
ARM_KEYS = {"sizes", "partners", "gauntlet_frac", "gauntlet_floor", "teach"}
TEACH_KEYS = {"spec", "frac", "coef", "tau"}
GROW_SEED = 17  # E17's
START_PAIRS = 200
NAME = re.compile(r"[a-z][a-z0-9_]*")
SEARCH = re.compile(r"\d+:\d+:\d+:\d+:(0|1)(\.\d+)?")


def load_plan(path: Path) -> dict:
    """The plan with defaults filled in; refuses a plan this driver cannot run as written."""
    plan = {**DEFAULTS, "describe": [], "notes": [], **json.loads(Path(path).read_text())}
    missing = [k for k in REQUIRED if k not in plan]
    if missing:
        raise ValueError(f"plan lacks {missing}")
    if plan["driver"] != DRIVER:
        raise ValueError(f"plan is for {plan['driver']}, not {DRIVER}")
    if set(plan["incumbent"]) < {"name", "path", "sha256"}:
        raise ValueError("plan's incumbent needs name, path and sha256")
    if len(plan["track"]) != 2 or len(plan["fresh"]) != 2 or set(plan["track"]) & set(plan["fresh"]):
        raise ValueError("plan needs two tracking and two fresh seeds, disjoint")
    if plan["marks"] < 1 or plan["mark_updates"] % plan["snapshot_every"] or plan["mark_updates"] < LATE * plan["snapshot_every"]:
        raise ValueError("a mark must hold the last LATE snapshots")
    arms = plan["arms"]
    if not isinstance(arms, dict) or not arms:
        raise ValueError("plan needs at least one arm")
    nets = {}
    for arm, spec in arms.items():
        if not NAME.fullmatch(arm) or arm in RESERVED:
            raise ValueError(f"bad arm name {arm!r}")
        if set(spec) - ARM_KEYS:
            raise ValueError(f"arm {arm} has unknown keys {sorted(set(spec) - ARM_KEYS)}")
        sizes = spec.get("sizes", {})
        if set(sizes) - set(GROWABLE) or not all(isinstance(v, int) and v > 0 for v in sizes.values()):
            raise ValueError(f"arm {arm}: sizes are positive integers among {GROWABLE}")
        partners = spec.get("partners", ["deep"])
        if not partners:
            raise ValueError(f"arm {arm} has no partners")
        for p in partners:
            if isinstance(p, dict):
                if set(p) - {"search"} != {"name", "path", "sha256"} or not NAME.fullmatch(p["name"]) or p["name"] in RESERVED or p["name"] in arms:
                    raise ValueError(f"arm {arm}: a partner net needs a free name, a path and a sha256: {p}")
                if "search" in p and not (isinstance(p["search"], str) and SEARCH.fullmatch(p["search"])):
                    raise ValueError(f"arm {arm}: partner {p['name']}'s search is K:W:H:Z:G: {p['search']!r}")
                if nets.setdefault(p["name"], p) != p:
                    raise ValueError(f"partner name {p['name']} means two nets")
            elif p not in RESERVED:
                raise ValueError(f"arm {arm}: unknown partner {p!r}")
        names = [p["name"] if isinstance(p, dict) else p for p in partners]
        if len(set(names)) != len(names):
            raise ValueError(f"arm {arm} lists a partner twice")
        for key in ("gauntlet_frac", "gauntlet_floor"):
            if key in spec and not 0 < spec[key] <= 1:
                raise ValueError(f"arm {arm}: {key} must be in (0, 1]")
        if "teach" in spec:
            t = spec["teach"]
            if not isinstance(t, dict) or set(t) != TEACH_KEYS:
                raise ValueError(f"arm {arm}: teach needs exactly {sorted(TEACH_KEYS)}")
            if not (isinstance(t["spec"], str) and SEARCH.fullmatch(t["spec"])):
                raise ValueError(f"arm {arm}: teach spec is K:W:H:Z:G: {t['spec']!r}")
            if not 0 < t["frac"] <= 1 or not t["coef"] > 0 or not t["tau"] > 0:
                raise ValueError(f"arm {arm}: teach frac in (0, 1], coef and tau above 0")
    for kind in ("compare", "describe"):
        for pair in plan[kind]:
            if len(pair) != 2 or pair[0] not in arms or pair[1] not in {*arms, *RESERVED, *nets} or pair[0] == pair[1]:
                raise ValueError(f"{kind} pair {pair} must be [arm, arm, partner net or {' or '.join(RESERVED)}]")
    every = [tuple(p) for k in ("compare", "describe") for p in plan[k]]
    if len(set(every)) != len(every):
        raise ValueError("a pair is listed twice")
    if not plan["compare"]:
        raise ValueError("plan decides nothing: compare is empty")
    return plan


def partner_nets(plan: dict) -> dict[str, dict]:
    return {p["name"]: p for spec in plan["arms"].values() for p in spec.get("partners", []) if isinstance(p, dict)}


def seat(p: dict, path: Path) -> str:
    """The actor's player spec for a partner net at path: plain, or with its search."""
    return f"msearch:{p['search']}:{path}" if "search" in p else f"mlp:{path}"


def gauntlet(plan: dict, arm: str, runs: Path) -> list[str]:
    """train.py's gauntlet flags for an arm."""
    spec = plan["arms"][arm]
    out = []
    for p in spec.get("partners", ["deep"]):
        if p == "deep":
            out.append(f"{plan['deep']}@{KNOWLEDGE}")
        elif p == "incumbent":
            out.append(f"mlp:{runs / plan['incumbent']['path']}")
        else:
            out.append(seat(p, runs / p["path"]))
    flags = ["--gauntlet", ",".join(out)]
    for key in ("gauntlet_frac", "gauntlet_floor"):
        if key in spec:
            flags += [f"--{key.replace('_', '-')}", str(spec[key])]
    return flags


def teach(plan: dict, arm: str) -> list[str]:
    """train.py's search-in-the-loop flags for an arm (none without `teach`)."""
    t = plan["arms"][arm].get("teach")
    if not t:
        return []
    return ["--teach", t["spec"], "--teach-frac", str(t["frac"]), "--search-coef", str(t["coef"]),
            "--search-tau", str(t["tau"])]


def stage_tasks(plan: dict, mark: int, stage: str, alive: set[str]) -> list[dict]:
    """A mark's reports as {a, b, seed, pairs, kind, mark}: stage "track" every mark, "verdict" at the last."""
    seeds = plan["track"] if stage == "track" else plan["fresh"]
    out = []
    for kind in ("compare", "describe"):
        for a, b in plan[kind]:
            if a not in alive or (b in plan["arms"] and b not in alive):
                continue
            if kind == "compare":
                pairs = plan["track_pairs"] if stage == "track" else plan["verdict_pairs"]
                use = seeds
            else:
                pairs = plan["pairs"]
                use = seeds[:1] if stage == "track" and "deep" in (a, b) else seeds
            out += [{"a": a, "b": b, "seed": s, "pairs": pairs, "kind": kind, "mark": mark} for s in use]
    return out


def name(t: dict) -> str:
    return f"m{t['mark']:02d}-{t['seed']}-{t['a']}-vs-{t['b']}-{t['pairs']}"


def key(a: str, b: str) -> str:
    return f"{a}|{b}"


def label(plan: dict, who: str) -> str:
    """deep -> Deep vNN, incumbent -> its name; arms and partner nets by name."""
    return short(plan["deep"]) if who == "deep" else plan["incumbent"]["name"] if who == "incumbent" else who


def write_result(plan: dict, root: Path, summary: dict) -> None:
    inc, (first, second) = plan["incumbent"], plan["track"]
    lines = [f"# {plan['name']}: {plan['title']}", "",
             f"Simulator {plan['simulator'][:9]} ({plan['engine']}); seated Deep {plan['deep']}. Every arm starts from "
             f"{inc['name']} (`{inc['path']}`, sha256 {inc['sha256'][:12]}…). An arm's net at mark k is the soup of "
             f"both seeds' SWAs ({plan['mark_updates']} updates per mark). Tracking seeds {first:,} / {second:,}.", ""]
    for arm, spec in plan["arms"].items():
        partners = ", ".join(label(plan, p) if isinstance(p, str) else p["name"] + (f" (search {p['search']})" if "search" in p else "")
                             for p in spec.get("partners", ["deep"]))
        size = ", ".join(f"{k} {v}" for k, v in spec.get("sizes", {}).items()) or "the incumbent's sizes"
        frac = f"; gauntlet share {spec['gauntlet_frac']}" if "gauntlet_frac" in spec else ""
        t = spec.get("teach")
        taught = (f"; search in the loop {t['spec']} on {t['frac']} of learner seats, coef {t['coef']}, tau {t['tau']}"
                  if t else "")
        lines.append(f"- `{arm}`: {size}; partners {partners}{frac}{taught}.")
    if summary.get("start"):
        lines += ["", "Grown starting nets against the incumbent (should be 0.500): "
                  + ", ".join(f"{arm} {cell(got)}" for arm, got in summary["start"].items()) + "."]
    columns = list(dict.fromkeys(b for k in ("compare", "describe") for _, b in plan[k]))
    lines += ["", "| mark | arm | decisions/seed | " + " | ".join(f"vs {label(plan, b)}" for b in columns) + " | s/update |",
              "|---|---|---|" + "---|" * len(columns) + "---|"]
    for mark, row in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        for arm in plan["arms"]:
            if arm not in row["decisions"]:
                continue
            cells = [cell(row["track"].get(key(arm, b))) for b in columns]
            lines.append(f"| {mark} | {arm} | {row['decisions'][arm]:,} | " + " | ".join(cells)
                         + f" | {row['speed'][arm]['update_s']:.1f} |")
    if summary.get("failed"):
        lines += ["", "Stopped arms: " + json.dumps(summary["failed"])]
    verdict = summary.get("verdict")
    if verdict:
        a, b = plan["fresh"]
        lines += ["", f"## Verdict at mark {summary['verdict_mark']}, fresh seeds {a:,} / {b:,}", ""]
        for x, y in plan["compare"]:
            got = verdict.get(key(x, y))
            if got:
                lines.append(f"- `{x}` against {label(plan, y)}: {cell(got)} ({plan['verdict_pairs']:,} deals per seed; seeds "
                             f"{' / '.join(f'{s:.3f}' for s in got['seeds'])}): {'wins' if got['wins'] else 'no win'}.")
        described = [(x, y) for x, y in plan["describe"] if key(x, y) in verdict]
        if described:
            lines += ["", "Same seeds, description only:", ""]
            lines += [f"- `{x}` against {label(plan, y)}: {cell(verdict[key(x, y)])}." for x, y in described]
    lines += ["", f"Heldout-64, mirrored deals. Fixed budget of {plan['marks']} marks; the verdict is read at the last. "
              "The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.", ""]
    lines += [*plan["notes"], ""] if plan["notes"] else []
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
    incumbent = runs / plan["incumbent"]["path"]
    mu, every, arms = plan["mark_updates"], plan["snapshot_every"], plan["arms"]

    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise RuntimeError(f"kit is simulator {kit_manifest['simulator'][:9]}, plan wants {plan['simulator'][:9]}")
    for who, path, sha in [("incumbent", incumbent, plan["incumbent"]["sha256"]),
                           *[(n, runs / p["path"], p["sha256"]) for n, p in partner_nets(plan).items()]]:
        if digest(path) != sha:
            raise RuntimeError(f"{path} is not the plan's {who}")
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "encoder.json").exists():
        subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(decks), "--workers", "1",
                        "--out", str(root / "encoder")], check=True)
    report = json.loads((root / "encoder.json").read_text())
    if (report.get("engine"), report.get("deep")) != (plan["engine"], plan["deep"]):
        raise RuntimeError(f"kit reports {report.get('engine')} / {report.get('deep')}, plan wants {plan['engine']} / {plan['deep']}")

    inputs = [decks, heldout, pod, pack, incumbent, *[runs / p["path"] for p in partner_nets(plan).values()]]
    frozen = {"plan": plan, "plan_sha256": digest(plan_path), "kit": kit_manifest, "recipe": RECIPE,
              "seeds": list(SEEDS), "late": LATE, "grow_seed": GROW_SEED, "workers": args.workers,
              "input_sha256": {str(p.relative_to(runs) if p.is_relative_to(runs) else p.name): digest(p) for p in inputs},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "retrain.py", HERE / "train_long.py",
                                                            HERE / "train_v21.py", *sorted(HERE.parent.glob("*.py"))]}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen plan, inputs or source changed; use a new root")
    write_json(manifest, frozen)
    for sub in ("nets", "evals", "init"):
        (root / sub).mkdir(exist_ok=True)

    import torch  # noqa: E402
    import average  # noqa: E402
    import grow  # noqa: E402
    from net import MlpNet, save_weights  # noqa: E402

    table = root / "cardfeat.npz"
    if not table.exists():
        tmp = root / "cardfeat.tmp.npz"
        subprocess.run([sys.executable, str(HERE.parent / "card_features.py"), "--pack", str(pack), "--out", str(tmp)], check=True)
        tmp.replace(table)

    def init_checkpoint(arm: str) -> Path:
        """The incumbent, grown to the arm's sizes if it names any, as train.py's --init checkpoint (and a weight
        file beside it). Arms with the same sizes share one file, so their seeds start from the same state."""
        enc = report["encoder"]
        header, tensors = average.read_weights(incumbent)
        if int.from_bytes(header[9:13], "little"):
            raise RuntimeError("the incumbent has attention blocks; this driver expects the plain net")
        shape = {n: a.shape for n, a in tensors}
        old = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
               "head": shape["v1.weight"][0], "depth": sum(n.startswith("tr") and n.endswith(".weight") for n in shape),
               "attn": 0, "heads": 4}
        new = {**old, **arms[arm].get("sizes", {})}
        tag = "-".join(f"{k}{new[k]}" for k in GROWABLE)
        out = root / "init" / f"{tag}.pt"
        if out.exists():
            return out
        state = {n: torch.from_numpy(a) for n, a in tensors}
        if new != old:
            state = grow.grow(state, enc, old, new, GROW_SEED)
        net = MlpNet(enc, **new)
        net.load_state_dict(state)
        save_weights(net, str(out.with_suffix(".bin")))
        tmp = out.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "sizes": new, "encoder": enc}, tmp)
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

    def train(run: Path, arm: str, seed: int, iters: int) -> list[dict]:
        work = run / "train"
        done = metrics(work)
        if len(done) < iters and not (done and unhealthy(done[-1])):
            run.mkdir(parents=True, exist_ok=True)
            with (run / "train.log").open("ab") as log:
                subprocess.run([sys.executable, "-u", str(HERE.parent / "train.py"), "--actor", str(actor), "--pack", str(pack),
                                "--decks", str(decks), "--eval-decks", str(pod), "--work", str(work), "--init", str(init_checkpoint(arm)),
                                "--card-features", str(table), "--delta-decay", "1.0", "--iters", str(iters),
                                "--games", str(plan["games"]), "--workers", str(args.workers), "--threads", str(args.workers),
                                "--device", "cpu", "--seed", str(seed), "--snapshot-every", str(every),
                                "--probe-pairs", "200", "--rate-pairs", "200", "--eta", "0.1", "--kl-target", "0.01",
                                "--kl-stop", "0", "--ref-refresh", "25", *gauntlet(plan, arm, runs), *teach(plan, arm),
                                *RECIPE],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        return metrics(work)

    def speed(rows: list[dict]) -> dict:
        n = len(rows)
        return {"update_s": sum(r["wall_s"] for r in rows) / n, "act_s": sum(r["act_s"] for r in rows) / n,
                "learn_s": sum(r["learn_s"] for r in rows) / n,
                "decisions_per_s": sum(r["recorded"] for r in rows) / sum(r["wall_s"] for r in rows)}

    def averaged(parts: list[Path], out: Path) -> Path:
        if not out.exists():
            header, tensors = average.average(parts)
            average.write_weights(out, header, tensors)
            write_json(Path(str(out) + ".json"), {"inputs": [{"path": str(p), "sha256": digest(p)} for p in parts],
                                                  "output_sha256": digest(out)})
        return out

    summary: dict = {"marks": {}, "failed": {}, "reports": {}, "start": {}}
    nets: dict[str, Path] = {"incumbent": incumbent, **{n: runs / p["path"] for n, p in partner_nets(plan).items()}}

    def save() -> None:
        write_json(root / "summary.json", summary)
        write_result(plan, root, summary)

    def evaluate(task: dict) -> dict:
        def side(who: str) -> str:
            return seat(partner_nets(plan).get(who, {}), nets[who]) if who in nets else plan["deep"]
        got = play(side(task["a"]), side(task["b"]), task["seed"], task["pairs"], root / "evals" / name(task))
        row = {**task, "score": got["score"], "paired_se": got["paired_se"]}
        summary["reports"][name(task)] = row
        return row

    for arm in arms:
        if arms[arm].get("sizes"):
            start = init_checkpoint(arm).with_suffix(".bin")
            got = play(f"mlp:{start}", f"mlp:{incumbent}", plan["track"][0], START_PAIRS, root / "evals" / f"start-{arm}")
            summary["start"][arm] = {"score": got["score"], "se": got["paired_se"]}
    save()

    for mark in range(1, plan["marks"] + 1):
        iters, decisions, speeds = mark * mu, {}, {}
        for arm in arms:
            if arm in summary["failed"]:
                continue
            swas = []
            for seed in SEEDS:
                run = root / arm / f"seed-{seed}"
                print(json.dumps({"state": "training", "mark": mark, "arm": arm, "seed": seed}), flush=True)
                rows = train(run, arm, seed, iters)
                if len(rows) < iters or unhealthy(rows[iters - 1]):
                    last = rows[min(len(rows), iters) - 1] if rows else {}
                    summary["failed"][arm] = {"seed": seed, "mark": mark, "updates": min(len(rows), iters),
                                              "alarms": last.get("alarms")}
                    break
                snaps = [run / "train/pool" / f"snap-{iters - k * every:06d}.bin" for k in range(LATE)]
                swas.append(averaged(snaps, root / "nets" / f"{arm}-s{seed}-k{mark:02d}.bin"))
                decisions[arm] = max(decisions.get(arm, 0), sum(r["recorded"] for r in rows[:iters]))
                speeds[arm] = speed(rows[iters - mu:iters])
            if arm not in summary["failed"]:
                nets[arm] = averaged(swas, root / "nets" / f"{arm}-k{mark:02d}.bin")
            else:
                nets.pop(arm, None)
                decisions.pop(arm, None)
                speeds.pop(arm, None)
        alive = {a for a in arms if a not in summary["failed"]}
        if not alive:
            break
        print(json.dumps({"state": "evaluating", "mark": mark}), flush=True)
        rows = [evaluate(t) for t in stage_tasks(plan, mark, "track", alive)]
        summary["marks"][str(mark)] = {
            "decisions": decisions, "speed": speeds,
            "track": {key(a, b): pooled([r for r in rows if (r["a"], r["b"]) == (a, b)])
                      for a, b in dict.fromkeys((r["a"], r["b"]) for r in rows)}}
        save()

        if mark == plan["marks"]:
            print(json.dumps({"state": "verdict", "mark": mark}), flush=True)
            rows = [evaluate(t) for t in stage_tasks(plan, mark, "verdict", alive)]
            summary["verdict_mark"] = mark
            summary["verdict"] = {key(a, b): pooled([r for r in rows if (r["a"], r["b"]) == (a, b)])
                                  for a, b in dict.fromkeys((r["a"], r["b"]) for r in rows)}
            summary["nets"] = {a: {"path": str(nets[a]), "sha256": digest(nets[a])} for a in sorted(alive)}
            save()
    print(json.dumps({"state": "done"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
