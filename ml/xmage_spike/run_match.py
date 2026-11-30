"""MagicLP against XMage's AI, through mage-bench: deck-swapped pairs, run in parallel batches.

    python3 ml/xmage_spike/run_match.py --out runs/xmage/m1 --pairs 50 --parallel 2
    python3 ml/xmage_spike/run_match.py --out runs/xmage/j1 --player java --pairs 50 --parallel 2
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
    p.add_argument("--timeout", type=int, default=2400, help="seconds per batch")
    p.add_argument("--decks", type=Path, default=ROOT / "runs" / "xmage")
    p.add_argument("--player", choices=("pilot", "java"), default="pilot",
                   help="MagicLP through the bridge, or as the server-side player type")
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
    if args.player == "java" and todo:
        server = subprocess.Popen([str(XMAGE / ".venv" / "bin" / "python"), str(HERE / "decide_server.py"),
                                   "--port", str(DECIDE_PORT)],
                                  stdout=open(args.out / "decide_server.log", "a"), stderr=subprocess.STDOUT)
        time.sleep(3)
        if server.poll() is not None:
            print("decision server failed to start; see decide_server.log")
            return 1
    try:
        for i in range(0, len(todo), args.parallel):
            run_batch(args.out, todo[i:i + args.parallel], args.decks / "decks", args.timeout, args.player)
            summary(args.out)
            sys.stdout.flush()
    finally:
        if server:
            server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
