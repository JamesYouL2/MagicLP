"""MagicLP against XMage's AI, through mage-bench: deck-swapped pairs, run in parallel batches.

    python3 ml/xmage_spike/run_match.py --out runs/xmage/m1 --pairs 50 --parallel 2
    python3 ml/xmage_spike/run_match.py --out runs/xmage/j1 --player java --pairs 50 --parallel 2
    python3 ml/xmage_spike/run_match.py --out runs/xmage/h1 --player headless --pairs 50 --parallel 4
    python3 ml/xmage_spike/run_match.py --out runs/xmage/m1 --summary

Each pair draws two held-out decks A and B and plays two games: MagicLP on A against
the AI on B, then the decks swapped, so deck strength cancels within the pair. Games
run `--parallel` at a time on one XMage server per batch (mage-bench's
--batch-config-manifest). Results go to <out>/results.jsonl, one line per game, and a
rerun resumes after the last game recorded.

MagicLP plays either through the bridge (`--player pilot`, pilot.py in place of
mage-bench's sleepwalker client) or inside the XMage server (`--player java`, the player
type COMPUTER_MAGICLP from MagicLPPlayer.java, which asks decide_server.py; the mad AI
covers the prompts the network doesn't answer). The java mode starts the decision server
itself.

`--player headless` plays the same player type without mage-bench: HeadlessMatch.java
(in Mage.Server, mage.server.headless) loads the card database and plays games in its own
JVM, `--parallel` games at a time over `--jvms` JVMs, at XMage AI skill `--skill`. No server, clients
or observer, so it needs no display. Its turn is XMage's turn counter, which counts both
players' turns, unlike mage-bench's.

Needs ~/xmage-up built (mage-bench merged with XMage), its venv, and the pilot config in
runs/xmage/pilot.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
XMAGE = Path.home() / "xmage-up"
LOGS = Path.home() / ".mage-bench" / "logs"
JDK = Path.home() / "opt" / "jdk-21.0.13.1+2"
MVN = Path.home() / "opt" / "apache-maven-3.9.16" / "bin"


def schedule(decks: list[str], pairs: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    games = []
    for k in range(pairs):
        a, b = rng.sample(decks, 2)
        games.append({"game": 2 * k, "pair": k, "magiclp_deck": a, "cpu_deck": b})
        games.append({"game": 2 * k + 1, "pair": k, "magiclp_deck": b, "cpu_deck": a})
    return games


DECIDE_PORT = 17300


def write_config(out: Path, g: dict, slot: int, deck_dir: Path, player: str) -> Path:
    if player == "java":
        magiclp = {"type": "cpu", "ai": "COMPUTER_MAGICLP"}
    else:
        magiclp = {"type": "sleepwalker"}
    cfg = {
        "skipPostGamePrompts": True,
        "gameType": "Two Player Duel",
        "deckType": "Limited",
        "players": [
            {"type": "cpu", "name": f"XMageAI{slot}", "deck": str(deck_dir / (g["cpu_deck"] + ".dck"))},
            {**magiclp, "name": f"MagicLP{slot}", "deck": str(deck_dir / (g["magiclp_deck"] + ".dck"))},
        ],
    }
    path = out / "configs" / f"g{g['game']:04d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1))
    return path


def game_result(game_dir: Path) -> dict:
    """Winner (MagicLP, AI or draw) and last turn, from the observer's event log."""
    meta = json.loads((game_dir / "game_meta.json").read_text())
    side = {p["name"]: ("magiclp" if p["name"].startswith("MagicLP") else "cpu") for p in meta["players"]}
    events = game_dir / "game_events.jsonl"
    winner, turn = None, None
    if events.exists():
        for line in events.open():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "state_snapshot":
                turn = e.get("turn", turn)
            elif e.get("type") == "game_over":
                m = re.search(r"Player (.+?) is the winner", e.get("message", ""))
                winner = side.get(m.group(1), m.group(1)) if m else "draw"
    return {"config": meta.get("config"), "winner": winner, "turn": turn, "dir": str(game_dir)}


def run_batch(out: Path, batch: list[dict], deck_dir: Path, timeout: int, player: str) -> None:
    paths = [write_config(out, g, slot, deck_dir, player) for slot, g in enumerate(batch)]
    manifest = out / "configs" / "manifest.json"
    manifest.write_text(json.dumps([str(p) for p in paths]))
    env = dict(os.environ)
    env.update({
        "JAVA_HOME": str(JDK),
        "PATH": f"{JDK / 'bin'}:{MVN}:{env.get('PATH', '')}",
        "MAGICLP_PILOT": str(HERE / "pilot.py"),
        "MAGICLP_PILOT_CONFIG": str(ROOT / "runs" / "xmage" / "pilot.json"),
        "MAGICLP_DECIDE": f"127.0.0.1:{DECIDE_PORT}",
    })
    if player == "java":
        env.pop("MAGICLP_PILOT")  # no bridge pilot: both seats are server-side players
    if len(paths) == 1:
        cmd = ["--config", str(paths[0])]
    else:
        cmd = ["--batch-config-manifest", str(manifest)]
    log = open(out / "orchestrator.log", "a")
    log.write(f"\n=== batch {[g['game'] for g in batch]} at {time.strftime('%F %T')}\n")
    log.flush()
    started = time.time()
    try:
        subprocess.run([str(XMAGE / ".venv" / "bin" / "python"), "-m", "magebench.cli", *cmd, "--skip-compile",
                        "--observer"], cwd=XMAGE, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        log.write("batch timed out\n")
    finally:
        # Leftover JVMs and pilots from this batch.
        subprocess.run(["pkill", "-f", "MAGICLP_PILOT_CONFIG|ml/xmage_spike/pilot.py"], check=False)
        subprocess.run(["pkill", "-f", "xmage-up/Mage"], check=False)
    names = {f"g{g['game']:04d}": g for g in batch}
    found = {}
    for d in sorted(LOGS.glob("game_*")):
        if d.stat().st_mtime < started - 5 or not (d / "game_meta.json").exists():
            continue
        try:
            r = game_result(d)
        except (OSError, json.JSONDecodeError, KeyError):
            continue
        if r["config"] in names:
            found[r["config"]] = r
    with open(out / "results.jsonl", "a") as f:
        for name, g in names.items():
            r = found.get(name, {"winner": None, "turn": None, "dir": None})
            f.write(json.dumps({**g, "winner": r["winner"], "turn": r["turn"], "dir": r["dir"],
                                "t": round(time.time())}) + "\n")


HEADLESS_MAIN = "mage.server.headless.HeadlessMatch"


def headless_classpath() -> str:
    """Mage.Server's classes and runtime jars, with HeadlessMatch compiled into the classes."""
    server = XMAGE / "Mage.Server"
    env = {**os.environ, "JAVA_HOME": str(JDK), "PATH": f"{JDK / 'bin'}:{MVN}:{os.environ.get('PATH', '')}"}
    cp_file = server / "target" / "headless.cp"
    if not cp_file.exists():
        subprocess.run(["mvn", "-q", "dependency:build-classpath", f"-Dmdep.outputFile={cp_file}",
                        "-Dmdep.includeScope=runtime"], cwd=server, env=env, check=True)
    classes = server / "target" / "classes"
    cp = f"{classes}:{cp_file.read_text().strip()}"
    src = server / "src" / "main" / "java" / "mage" / "server" / "headless" / "HeadlessMatch.java"
    cls = classes / "mage" / "server" / "headless" / "HeadlessMatch.class"
    if not cls.exists() or cls.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([str(JDK / "bin" / "javac"), "-d", str(classes), "-cp", cp, str(src)], env=env, check=True)
    return cp


def run_headless(out: Path, todo: list[dict], deck_dir: Path, parallel: int, jvms: int, skill: int,
                 timeout: int, net: bool = True, max_nodes: int | None = None, heap: str = "2g") -> None:
    """Plays `todo` in `jvms` JVMs, `parallel` games at a time in all.

    One game per JVM is the default: XMage's AI keeps its search node count in a static
    field, so games sharing a JVM reset each other's search budget.
    """
    jvms = max(1, min(jvms, parallel, len(todo)))
    # Without the net, MagicLPPlayer's calls fail at once (nothing listens on port 1) and every
    # decision falls back to the mad AI: the AI against itself, through the same seat.
    env = {**os.environ, "MAGICLP_DECIDE": f"127.0.0.1:{DECIDE_PORT if net else 1}"}
    cp = headless_classpath()
    procs = []
    for j in range(jvms):
        shard = todo[j::jvms]
        sched = out / f"schedule-todo-{j}.jsonl"
        sched.write_text("".join(json.dumps(g) + "\n" for g in shard))
        threads = parallel // jvms + (1 if j < parallel % jvms else 0)
        nodes = ["-Dxmage.ai.logNodes=true"] + ([f"-Dxmage.ai.maxNodes={max_nodes}"] if max_nodes else [])
        cmd = [str(JDK / "bin" / "java"), f"-Xmx{heap}", *nodes, "-cp", cp, HEADLESS_MAIN,
               "--schedule", str(sched), "--decks", str(deck_dir), "--results", str(out / "results.jsonl"),
               "--threads", str(threads), "--skill", str(skill), "--timeout", str(timeout)]
        log = open(out / f"headless-{j}.log", "a")
        log.write(f"\n=== {len(shard)} games at {time.strftime('%F %T')}, skill {skill}, "
                  f"max nodes {max_nodes or 5000}\n")
        log.flush()
        # The card database and log4j.properties are found relative to Mage.Server.
        procs.append(subprocess.Popen(cmd, cwd=XMAGE / "Mage.Server", env=env, stdout=log,
                                      stderr=subprocess.STDOUT))
        time.sleep(2)  # let the first JVM open the card database before the others join it
    for proc in procs:
        proc.wait()


def summary(out: Path) -> None:
    rows = [json.loads(line) for line in open(out / "results.jsonl")]
    done = {}
    for r in rows:
        if r["winner"] is not None:
            done[r["game"]] = r  # the last good result of a replayed game
    games = sorted(done.values(), key=lambda r: r["game"])
    score = {"magiclp": 1.0, "cpu": 0.0, "draw": 0.5}
    pts = [score[r["winner"]] for r in games]
    n = len(pts)
    failed = len({r["game"] for r in rows} - set(done))
    if not n:
        print("no finished games")
        return
    mean = sum(pts) / n
    # Standard error over pairs where both games finished; deck swaps are correlated.
    by_pair: dict[int, list[float]] = {}
    for r in games:
        by_pair.setdefault(r["pair"], []).append(score[r["winner"]])
    full = [sum(v) / 2 for v in by_pair.values() if len(v) == 2]
    if len(full) > 1:
        m = sum(full) / len(full)
        se = math.sqrt(sum((x - m) ** 2 for x in full) / (len(full) - 1) / len(full))
        se_txt = f"{m:.3f} ± {se:.3f} over {len(full)} complete pairs"
    else:
        se_txt = "too few complete pairs for an error"
    turns = [r["turn"] for r in games if r.get("turn")]
    print(f"MagicLP score {mean:.3f} over {n} games ({sum(1 for p in pts if p == 1)} won, "
          f"{sum(1 for p in pts if p == 0.5)} drawn); {se_txt}; {failed} games without a result; "
          f"median last turn {sorted(turns)[len(turns) // 2] if turns else '-'}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--timeout", type=int, default=None,
                   help="seconds per batch (default 2400), or per game when headless (default 900)")
    p.add_argument("--decks", type=Path, default=ROOT / "runs" / "xmage")
    p.add_argument("--player", choices=("pilot", "java", "headless"), default="pilot",
                   help="MagicLP through the bridge, as the server-side player type, or that player "
                        "in a headless in-process match")
    p.add_argument("--skill", type=int, default=1, help="XMage AI skill, headless only (mage-bench seats skill 1)")
    p.add_argument("--no-net", action="store_true",
                   help="headless only: MagicLP's seat without the decision server, so the mad AI makes every "
                        "choice (the baseline: should score about 0.5)")
    p.add_argument("--max-nodes", type=int, default=None,
                   help="headless only: XMage AI search nodes per decision (XMage's default 5000, at every skill)")
    p.add_argument("--heap", default="2g", help="headless only: -Xmx per JVM")
    p.add_argument("--jvms", type=int, default=None,
                   help="headless only: JVMs to spread the --parallel games over (default one per game)")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    args.out, args.decks = args.out.resolve(), args.decks.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summary(args.out)
        return 0
    decks = [d["label"] for d in json.load(open(args.decks / "decks.json"))["written"]]
    games = schedule(decks, args.pairs, args.seed)
    results = args.out / "results.jsonl"
    seen = {}
    if results.exists():
        for line in results.open():
            r = json.loads(line)
            seen.setdefault(r["game"], []).append(r["winner"])
    # A game is done once it has a result, or after two tries without one.
    todo = [g for g in games if not any(w is not None for w in seen.get(g["game"], []))
            and len(seen.get(g["game"], [])) < 2]
    print(f"{len(games) - len(todo)} games done, {len(todo)} to play", flush=True)
    server = None
    if args.player in ("java", "headless") and todo and not args.no_net:
        server = subprocess.Popen([str(XMAGE / ".venv" / "bin" / "python"), str(HERE / "decide_server.py"),
                                   "--port", str(DECIDE_PORT)],
                                  stdout=open(args.out / "decide_server.log", "a"), stderr=subprocess.STDOUT)
        time.sleep(3)
        if server.poll() is not None:
            print("decision server failed to start; see decide_server.log")
            return 1
    try:
        if args.player == "headless":
            if todo:
                run_headless(args.out, todo, args.decks / "decks", args.parallel, args.jvms or args.parallel,
                             args.skill, args.timeout or 900, net=not args.no_net, max_nodes=args.max_nodes,
                             heap=args.heap)
            summary(args.out)
            return 0
        for i in range(0, len(todo), args.parallel):
            run_batch(args.out, todo[i:i + args.parallel], args.decks / "decks", args.timeout or 2400, args.player)
            summary(args.out)
            sys.stdout.flush()
    finally:
        if server:
            server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
