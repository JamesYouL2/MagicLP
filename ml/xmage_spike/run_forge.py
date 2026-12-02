"""MagicLP against Forge's AI: the same deck-swapped pairs as run_match.py, played in Forge.

    python3 ml/xmage_spike/run_forge.py --out runs/forge/f1 --pairs 50 --jvms 2
    python3 ml/xmage_spike/run_forge.py --out runs/forge/f2 --pairs 50 --jvms 2 --mc max
    python3 ml/xmage_spike/run_forge.py --out runs/forge/fh1 --pairs 50 --jvms 2 --mc max --profile Hardest
    python3 ml/xmage_spike/run_forge.py --out runs/forge/fb1 --pairs 50 --jvms 2 --no-net
    python3 ml/xmage_spike/run_forge.py --out runs/forge/f1 --summary

MagicLPMatch.java (in Forge's forge-gui-desktop, package forge.magiclp) plays a schedule of
games inside one JVM: MagicLP's seat is PlayerControllerMagicLP, Forge's own AI controller
with priority, attacks, blocks and mulligans asked of decide_server.py; Forge's AI makes
every other choice. The opponent is Forge's AI with profile `--profile` (Default; Hardest
gives Monte Carlo three times the time budget), with its Monte Carlo option `--mc` off
(Forge's default), on, or at max. Both settings apply to both seats' AI.

Games are seeded (MyRandom, seed * 1000003 + game), so a rerun of the same games with the
net off starts from the same shuffles and the same coin toss for who starts.
`--no-net` points the seat at a closed port, so every decision falls back to Forge's AI:
the AI against itself through MagicLP's seat, the fairness baseline.

MagicLPMatch never runs Forge's Main, which starts Sentry error reporting; nothing leaves
the machine. Needs ~/forge-up built (forge-gui-desktop jar-with-dependencies), and the
decks in runs/forge/decks (the XMage spike's decks in Forge's .dck format).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FORGE = Path.home() / "forge-up"
JDK = Path.home() / "opt" / "jdk-21.0.13.1+2"
XMAGE_VENV_PY = Path.home() / "xmage-up" / ".venv" / "bin" / "python"
DESKTOP = FORGE / "forge-gui-desktop"
JAR = DESKTOP / "target" / "forge-gui-desktop-2.0.17-SNAPSHOT-jar-with-dependencies.jar"
CLASSES = DESKTOP / "target" / "magiclp-classes"
SRC = DESKTOP / "src" / "main" / "java" / "forge" / "magiclp"
DECIDE_PORT = 17310


def schedule(decks: list[str], pairs: int, seed: int) -> list[dict]:
    """run_match.py's schedule: the same seed gives the same pairs as the XMage runs."""
    rng = random.Random(seed)
    games = []
    for k in range(pairs):
        a, b = rng.sample(decks, 2)
        games.append({"i": 2 * k, "pair": k, "magiclp_deck": a, "ai_deck": b})
        games.append({"i": 2 * k + 1, "pair": k, "magiclp_deck": b, "ai_deck": a})
    return games


def compile_runner() -> None:
    srcs = sorted(SRC.glob("*.java"))
    stamp = CLASSES / "forge" / "magiclp" / "MagicLPMatch.class"
    if stamp.exists() and all(s.stat().st_mtime < stamp.stat().st_mtime for s in srcs):
        return
    subprocess.run([str(JDK / "bin" / "javac"), "-nowarn", "-d", str(CLASSES), "-cp", str(JAR),
                    *map(str, srcs)], check=True)


def run(out: Path, todo: list[dict], jvms: int, mc: str, timeout: int, seed: int, net: bool,
        heap: str, dump: bool, profile: str = "Default", search: str | None = None) -> None:
    compile_runner()
    env = {**os.environ, "MAGICLP_DECIDE": f"127.0.0.1:{DECIDE_PORT if net else 1}"}
    procs = []
    jvms = max(1, min(jvms, len(todo)))
    for j in range(jvms):
        shard = todo[j::jvms]
        sched = out / f"schedule-todo-{j}.jsonl"
        sched.write_text("".join(json.dumps(g) + "\n" for g in shard))
        props = [f"-Xmx{heap}", "-Djava.awt.headless=true", "-Dfile.encoding=UTF-8"]
        if not net:
            props.append("-Dmagiclp.net=off")
        if search:
            props.append(f"-Dmagiclp.search={search}")
        if dump:
            props.append(f"-Dmagiclp.dump={out / f'dump-{j}.jsonl'}")
        cmd = [str(JDK / "bin" / "java"), *props, "-cp", f"{CLASSES}:{JAR}", "forge.magiclp.MagicLPMatch",
               "--schedule", str(sched), "--out", str(out / "results.jsonl"),
               "--decks", str(ROOT / "runs" / "forge" / "decks"), "--mc", mc,
               "--timeout", str(timeout), "--seed", str(seed), "--profile", profile]
        log = open(out / f"forge-{j}.log", "a")
        log.write(f"\n=== {len(shard)} games at {time.strftime('%F %T')}, mc {mc}, profile {profile}, net {net}, search {search}\n")
        log.flush()
        # Forge finds its res folder from forge-gui.
        procs.append(subprocess.Popen(cmd, cwd=FORGE / "forge-gui", env=env, stdout=log, stderr=subprocess.STDOUT))
    for proc in procs:
        proc.wait()


def summary(out: Path) -> None:
    rows = [json.loads(line) for line in open(out / "results.jsonl")]
    done = {}
    for r in rows:
        if r.get("winner") is not None:
            done[r["i"]] = r
    games = sorted(done.values(), key=lambda r: r["i"])
    failed = len({r["i"] for r in rows} - set(done))
    if not games:
        print("no finished games")
        return
    pts = [1.0 if r["magiclp_won"] else (0.5 if r["winner"] == "draw" else 0.0) for r in games]
    n = len(pts)
    by_pair: dict[int, list[float]] = {}
    for r, p in zip(games, pts):
        by_pair.setdefault(r["i"] // 2, []).append(p)
    full = [sum(v) / 2 for v in by_pair.values() if len(v) == 2]
    if len(full) > 1:
        m = sum(full) / len(full)
        se = math.sqrt(sum((x - m) ** 2 for x in full) / (len(full) - 1) / len(full))
        se_txt = f"{m:.3f} ± {se:.3f} over {len(full)} complete pairs"
    else:
        se_txt = "too few complete pairs for an error"
    turns = sorted(r["turns"] for r in games if r.get("turns"))
    secs = sorted(r["ms"] / 1000 for r in games if r.get("ms"))
    starts = collections.Counter(r.get("starter") for r in games)
    won_start = [p for r, p in zip(games, pts) if r.get("starter") == "MagicLP"]
    won_draw = [p for r, p in zip(games, pts) if r.get("starter") != "MagicLP"]
    print(f"MagicLP score {sum(pts) / n:.3f} over {n} games ({int(sum(pts))} won); {se_txt}; "
          f"{failed} games without a result")
    print(f"  median turn {turns[len(turns) // 2]} (both players' turns), median game {secs[len(secs) // 2]:.1f} s, "
          f"mean {sum(secs) / len(secs):.1f} s")
    print(f"  starter {dict(starts)}; MagicLP on the play {sum(won_start) / max(1, len(won_start)):.3f} "
          f"({len(won_start)}), on the draw {sum(won_draw) / max(1, len(won_draw)):.3f} ({len(won_draw)})")
    tot = collections.Counter()
    for r in games:
        tot.update(r.get("stats") or {})
    print("  stats " + ", ".join(f"{k} {v}" for k, v in sorted(tot.items())))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--jvms", type=int, default=2, help="JVMs, each playing its share of games one at a time")
    p.add_argument("--seed", type=int, default=1, help="pairs (as run_match.py) and Forge's game seeds")
    p.add_argument("--mc", choices=("off", "on", "max"), default="off", help="Forge AI's Monte Carlo option")
    p.add_argument("--profile", default="Default",
                   help="Forge AI profile for both seats' AI (res/ai: Default, Hard, Hardest, ...)")
    p.add_argument("--timeout", type=int, default=1800, help="seconds per game")
    p.add_argument("--heap", default="2g")
    p.add_argument("--no-net", action="store_true", help="every decision falls back to Forge's AI (baseline)")
    p.add_argument("--search", help="search at MagicLP's main-phase plays: K:W:Z:G[:oracle][:combat or :combat-only] (PlayerControllerMagicLP)")
    p.add_argument("--dump", action="store_true", help="write every request to <out>/dump-<j>.jsonl")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summary(args.out)
        return 0
    decks = [d["label"] for d in json.load(open(ROOT / "runs" / "xmage" / "decks.json"))["written"]]
    games = schedule(decks, args.pairs, args.seed)
    results = args.out / "results.jsonl"
    tries: dict[int, list] = {}
    if results.exists():
        for line in results.open():
            r = json.loads(line)
            tries.setdefault(r["i"], []).append(r.get("winner"))
    todo = [g for g in games if not any(w is not None for w in tries.get(g["i"], []))
            and len(tries.get(g["i"], [])) < 2]
    print(f"{len(games) - len(todo)} games done, {len(todo)} to play", flush=True)
    server = None
    if todo and not args.no_net:
        server = subprocess.Popen([str(XMAGE_VENV_PY), str(HERE / "decide_server.py"), "--port", str(DECIDE_PORT),
                                   "--config", str(ROOT / "runs" / "forge" / "pilot.json")],
                                  stdout=open(args.out / "decide_server.log", "a"), stderr=subprocess.STDOUT)
        time.sleep(3)
        if server.poll() is not None:
            print("decision server failed to start; see decide_server.log")
            return 1
    try:
        if todo:
            run(args.out, todo, args.jvms, args.mc, args.timeout, args.seed, not args.no_net, args.heap, args.dump, args.profile, args.search)
        summary(args.out)
    finally:
        if server:
            server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
