"""E45 driver: into a new set from E44's six-set net or from MagicLP-7, with the same training. Which gets there first?

E44 trained one net on six sets with a feature-only card embedding and found its card knowledge only partly
reaches TRK, a set it never played. Zero-shot transfer is not the only use of such a net: it can also be the
start for ordinary training on the new set. This races two starts on TRK with train.py (embedding = W . features
+ per-card delta), the same decks, recipe, seed and budget:

    m7    MagicLP-7 with TRK card rows from its FRA-fitted feature map (E37's feat; E39's warm start)
    six   E44's last-mark SWA, folded for TRK (W . TRK features)

At mark 0 and after every mark (plan's mark_updates updates) each arm's start or SWA (last four snapshots) plays
Deep v67 on trk-heldout-64 on the tracking seed, and six plays m7. After the last mark, the verdict matches of
plans/e45.json run on its fresh seed and its rule is applied. Rerun to resume.

    python race.py --kit KIT --runs RUNS --decklogic CHECKOUT --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e45.json"
ACTOR = "target/release/examples/mlp_actor.exe"
KNOWLEDGE = "format-pool-v1"
ARMS = ("m7", "six")
RECIPE = ["--lam", "0.9", "--lr-max", "0.0001", "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0",
          "--ref-refresh", "25"]
LATE = 4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def verdict_matches(plan: dict) -> list[dict]:
    seed, last = plan["fresh"][0], plan["marks"]
    rows = [{"a": "six", "b": "m7", "mark": 1, "pairs": 2000, "seed": seed},
            {"a": "six", "b": "m7", "mark": last, "pairs": 2000, "seed": seed}]
    rows += [{"a": arm, "b": plan["deep"], "mark": last, "pairs": 2000, "seed": seed} for arm in ARMS]
    return rows


def beats(r: dict | None) -> bool | None:
    return None if r is None else r["score"] - 0.5 > 2 * r["paired_se"]


def rule(plan: dict, reports: dict) -> dict:
    out: dict = {}
    head, lasting = beats(reports.get("six:m7:k01")), beats(reports.get(f"six:m7:k{plan['marks']:02d}"))
    if head is not None:
        out["head_start"] = head
    if lasting is not None:
        out["lasting"] = lasting
    if head is not None and lasting is not None:
        out["verdict"] = "works" if lasting else "head start only" if head else "no"
    return out


def catch_up(plan: dict, summary: dict) -> int | None:
    """The first mark at which six's tracking score against Deep reaches m7's last-mark score (None: never)."""
    marks = summary["marks"]
    target = marks.get(str(plan["marks"]), {}).get("m7", {}).get("deep")
    if target is None:
        return None
    curve = [(0, summary["start"].get("six"))] + [(int(k), v.get("six", {}).get("deep")) for k, v in marks.items()]
    for mark, x in sorted(curve, key=lambda kv: kv[0]):
        if x is not None and x["score"] >= target["score"]:
            return mark
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--decklogic", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="tiny budget: 2 updates a mark, 2 marks, 4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    actor = kit / ACTOR
    name = plan["set"]
    pack = dl / f"etl/sim/sim_{name}.json.gz"
    fra_pack = dl / "etl/sim/sim_FRA.json.gz"
    decks_dir = runs / plan["decks_dir"]
    train_decks, eval_decks = decks_dir / plan["train_decks"]["file"], decks_dir / plan["eval_decks"]["file"]
    for key, path in (("train_decks", train_decks), ("eval_decks", eval_decks)):
        if digest(path) != plan[key]["sha256"]:
            raise SystemExit(f"{path} is not the plan's {key}")
    magiclp = runs / plan["incumbent"]["path"]
    if digest(magiclp) != plan["incumbent"]["sha256"]:
        raise SystemExit(f"{magiclp} is not the plan's incumbent")
    six_net = runs / plan["six"]["path"]
    if args.smoke and not six_net.exists():  # before E44 ends: its latest mark stands in
        six_net = sorted(six_net.parent.parent.glob(f"six-k*/{six_net.name}"))[-1]
    if not args.smoke:
        log = (runs / plan["six"]["done_log"]).read_text()
        if '"state": "done"' not in log or not six_net.exists():
            raise SystemExit(f"E44 has not finished: no done line in {plan['six']['done_log']} or no {six_net}")
    marks, mark_updates, every = plan["marks"], plan["mark_updates"], plan["snapshot_every"]
    track_pairs, games, verdict_scale = plan["track_pairs"], plan["games"], None
    if args.smoke:
        marks, mark_updates, every, track_pairs, games, verdict_scale = 2, 2, 1, 4, 12, 4
        plan = {**plan, "marks": marks}
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("nets", "evals", "init"):
        (out / sub).mkdir(exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": json.loads((kit / "manifest.json").read_text()),
              "recipe": RECIPE, "seed": plan["seed"],
              "input_sha256": {p.name if p != six_net else "e44-six-TRK-feat.bin": digest(p)
                               for p in [pack, fra_pack, train_decks, eval_decks, magiclp, six_net]},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE / "train_v21.py",
                                                            *sorted(HERE.parent.glob("*.py"))]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "start": {}, "marks": {}, "reports": {}, "failed": {}}

    import torch  # noqa: E402
    from net import MlpNet  # noqa: E402

    if not (out / "encoder.json").exists():
        subprocess.run([str(actor), "encoder", "--pack", str(pack), "--decks", str(train_decks), "--workers", "1",
                        "--out", str(out / "encoder")], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((out / "encoder.json").read_text())
    # The kit seats Deep v100 by default; v67 is played by name (E44's check: both are seatable).
    if (report.get("engine"), report.get("deep")) != (plan["engine"], plan["shipped_deep"]):
        raise SystemExit(f"kit reports {report.get('engine')} / {report.get('deep')}, "
                         f"plan wants {plan['engine']} / {plan['shipped_deep']}")
    enc = report["encoder"]
    table = out / "cardfeat.npz"
    if not table.exists():
        subprocess.run([sys.executable, str(HERE.parent / "card_features.py"), "--pack", str(pack), "--out", str(table)],
                       check=True, stdout=subprocess.DEVNULL)
    zs = out / "nets" / "zeroshot"  # E37's feat net of MagicLP-7 for TRK: m7's start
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
        return zs / "feat.bin" if arm == "m7" else six_net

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
                   "--threads", str(args.workers), "--device", "cpu", "--seed", str(plan["seed"]),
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
            snaps = [pool / f"snap-{iters - k * every:06d}.bin" for k in range(LATE) if iters - k * every > 0]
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
        summary["catch_up_mark"] = catch_up(plan, summary)
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    track = plan["track"][0]
    starts = {arm: start_net(arm) for arm in ARMS}
    for arm in ARMS:
        if arm not in summary["start"]:
            got = match({"a": arm, "b": plan["deep"], "seed": track}, starts, "k00", track_pairs)
            summary["start"][arm] = {"score": got["score"], "se": got["paired_se"]}
            save()
    if "h2h" not in summary["start"]:
        got = match({"a": "six", "b": "m7", "seed": track}, starts, "k00", track_pairs)
        summary["start"]["h2h"] = {"score": got["score"], "se": got["paired_se"]}
        save()
    by_mark: dict[int, dict] = {}
    for mark in range(1, marks + 1):
        iters = mark * mark_updates
        key = str(mark)
        nets = by_mark.setdefault(mark, {})
        for arm in ARMS:
            if arm in summary["failed"]:
                continue
            print(json.dumps({"state": "training", "mark": mark, "arm": arm}), flush=True)
            rows = train_arm(arm, iters)
            if len(rows) < iters or unhealthy(rows[-1]):
                summary["failed"][arm] = {"mark": mark, "updates": len(rows)}
                save()
                continue
            nets[arm] = swa(arm, mark, iters)
            steady = rows[-mark_updates:]
            row = summary["marks"].setdefault(key, {}).setdefault(arm, {})
            row.update({"decisions": sum(r["recorded"] for r in rows),
                        "update_s": sum(r["wall_s"] for r in steady) / len(steady),
                        "hours": sum(r["wall_s"] for r in rows) / 3600,
                        "alarms": sorted({a for r in steady for a in r["alarms"]}),
                        "invalid_updates": sum(1 for r in steady if r.get("invalid"))})
            if "deep" not in row:
                got = match({"a": arm, "b": plan["deep"], "seed": track}, nets, f"k{mark:02d}", track_pairs)
                row["deep"] = {"score": got["score"], "se": got["paired_se"]}
            save()
        row = summary["marks"].setdefault(key, {})
        if all(arm in nets for arm in ARMS) and "h2h" not in row:
            got = match({"a": "six", "b": "m7", "seed": track}, nets, f"k{mark:02d}", track_pairs)
            row["h2h"] = {"score": got["score"], "se": got["paired_se"]}
            save()
    for m in verdict_matches(plan):
        nets = by_mark.get(m["mark"], {})
        if m["a"] not in nets or (m["b"] in ARMS and m["b"] not in nets):
            continue
        got = match(m, nets, f"verdict-k{m['mark']:02d}", verdict_scale or m["pairs"])
        summary["reports"][f"{m['a']}:{m['b']}:k{m['mark']:02d}"] = got
        summary["rule"] = rule(plan, summary["reports"])
        save()
    print(json.dumps({"state": "done", "rule": summary.get("rule")}), flush=True)
    return 0


def write_result(out: Path, plan: dict, summary: dict) -> None:
    deep = "Deep v" + plan["deep"].rsplit("-v", 1)[1]
    cell = lambda x: f"{x['score']:.3f} ± {x['se']:.3f}" if x else ""  # noqa: E731
    lines = [f"# E45: new-set race on {plan['set']} ({plan['engine']}, {deep})", "",
             f"Two starts train on {plan['set']} only with train.py, same decks (trk-pool-all, human trophy decks), "
             "recipe, seed and budget: m7 (MagicLP-7 with feature card rows) and six (E44's six-set net folded for "
             f"{plan['set']}). Each is scored against {deep} and against the other on trk-heldout-64. Nets at each mark "
             "are the SWA of the last four snapshots.", "",
             f"## Tracking (seed {plan['track'][0]:,}, {plan['track_pairs']:,} pairs)", "",
             f"| mark | updates | m7 vs {deep} | six vs {deep} | six vs m7 | box hours (m7 / six) | s/update | alarms |",
             "|---|---|---|---|---|---|---|---|"]
    s = summary["start"]
    lines.append(f"| 0 | 0 | {cell(s.get('m7'))} | {cell(s.get('six'))} | {cell(s.get('h2h'))} | | | |")
    for mark, arms in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        a, b = arms.get("m7", {}), arms.get("six", {})
        hours = " / ".join(f"{x['hours']:.1f}" if "hours" in x else "" for x in (a, b))
        rate = " / ".join(f"{x['update_s']:.1f}" if "update_s" in x else "" for x in (a, b))
        alarms = "; ".join(f"{arm}: {', '.join(x['alarms'])}" for arm, x in (("m7", a), ("six", b)) if x.get("alarms"))
        lines.append(f"| {mark} | {int(mark) * plan['mark_updates']} | {cell(a.get('deep'))} | {cell(b.get('deep'))} | "
                     f"{cell(arms.get('h2h'))} | {hours} | {rate} | {alarms} |")
    if summary["failed"]:
        lines += ["", f"Failed arms: {summary['failed']}"]
    lines += ["", f"## Verdict matches (fresh seed {plan['fresh'][0]:,})", "",
              "| mark | a | b | pairs | score of a |", "|---|---|---|---|---|"]
    for r in summary["reports"].values():
        lines.append(f"| {r['mark']} | {r['a']} | {r['b']} | {r['pairs']} | {r['score']:.3f} ± {r['paired_se']:.3f} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    rr = summary.get("rule", {})
    for key, label in (("head_start", "Head start (six beats m7 at mark 1)"),
                       ("lasting", f"Lasting (six beats m7 at mark {plan['marks']})"), ("verdict", "Verdict")):
        if key in rr:
            lines.append(f"- {label}: **{rr[key]}**.")
    if summary.get("catch_up_mark") is not None:
        lines.append(f"- Description: six's tracking score first reaches m7's mark-{plan['marks']} score at mark "
                     f"{summary['catch_up_mark']}.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
