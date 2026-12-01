"""MagicLP decision server for the XMage player type "Computer - magiclp" (MagicLPPlayer.java).

    ~/xmage-up/.venv/bin/python ml/xmage_spike/decide_server.py [--port 17300] [--config runs/xmage/pilot.json]

MagicLPPlayer, inside the XMage server, sends one JSON line per decision:
    {"game", "me", "question", "rows", "state", "land_drops", "pending_attacks"?, "pending_blocks"?}
where state has the shape of the mage-bench bridge's get_game_state and rows are
encode.py's tuples as lists. The reply is {"pick": k, "value": v}: the argmax row, as in
the pilot, with the logits. A request with "value_only": true gets {"value": v} for its state, without
touching the seat's memory (search rollouts, PlayerControllerMagicLP). The server keeps a Memory per (game, player) and logs every decision to
<log_dir>/decide-<port>.jsonl.
"""
from __future__ import annotations

import argparse
import copy
import json
import socketserver
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from encode import Q_MULLIGAN, Encoder, Memory  # noqa: E402
from mlpnet import Net  # noqa: E402

LABELS = {2: "mulligan", 3: "bottom", 4: "priority", 5: "attack", 7: "block", 15: "trigger"}


class Brain:
    def __init__(self, cfg: dict, log_path: Path):
        self.net = Net(cfg["weights"])
        self.enc = Encoder(json.load(open(cfg["vocab"])), json.load(open(cfg["static"])))
        self.mems: OrderedDict[tuple[str, str], Memory] = OrderedDict()
        self.lock = threading.Lock()
        self.log = open(log_path, "a")

    def memory(self, key: tuple[str, str]) -> Memory:
        mem = self.mems.get(key)
        if mem is None:
            mem = self.mems[key] = Memory()
            while len(self.mems) > 64:
                self.mems.popitem(last=False)
        self.mems.move_to_end(key)
        return mem

    def value_only(self, req: dict) -> dict:
        """The value head on a hypothetical state (a search rollout's end): the seat's memory is copied, not changed."""
        state = req["state"]
        me = req["me"]
        with self.lock:
            mem = copy.deepcopy(self.memory((req["game"], me)))
        mem.observe(state)
        mem.my_land_drops = int(req.get("land_drops") or 0)
        enc, _ = self.enc.encode(state, me, mem, int(req.get("question") or 4), [("pass",)])
        value, _ = self.net.forward(enc)
        return {"value": float(value)}

    def decide(self, req: dict) -> dict:
        if req.get("value_only"):
            return self.value_only(req)
        q = int(req["question"])
        rows = [tuple(r) for r in req["rows"]]
        state = req["state"]
        me = req["me"]
        with self.lock:
            mem = self.memory((req["game"], me))
            mem.observe(state)
            mem.my_land_drops = int(req.get("land_drops") or 0)
            if len(rows) == 1:
                pick, value, logits = 0, None, [0.0]
            else:
                kw = {}
                if req.get("pending_attacks"):
                    kw["pending_attacks"] = list(req["pending_attacks"])
                if req.get("pending_blocks"):
                    kw["pending_blocks"] = [tuple(p) for p in req["pending_blocks"]]
                enc, _ = self.enc.encode(state, me, mem, q, rows, **kw)
                value, logits = self.net.forward(enc)
                pick = int(np.argmax(logits))
                value = round(float(value), 3)
            if q == Q_MULLIGAN and pick == 1:
                mem.mulligans += 1
            self.log.write(json.dumps({"t": round(time.time(), 2), "game": req["game"][:8], "me": me,
                                       "turn": state.get("turn"), "step": state.get("step"),
                                       "q": LABELS.get(q, q), "rows": rows, "value": value,
                                       "logits": [round(float(x), 2) for x in logits], "pick": pick}) + "\n")
            self.log.flush()
        return {"pick": pick, "value": value, "logits": [float(x) for x in logits]}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        brain: Brain = self.server.brain  # type: ignore[attr-defined]
        for line in self.rfile:
            if not line.strip():
                continue
            try:
                reply = brain.decide(json.loads(line))
            except Exception as e:  # noqa: BLE001 - the Java side falls back to the AI on pick -1
                reply = {"pick": -1, "error": repr(e)}
                with brain.lock:
                    brain.log.write(json.dumps({"t": round(time.time(), 2), "error": repr(e),
                                                "req": line.decode(errors="replace")[:4000]}) + "\n")
                    brain.log.flush()
            self.wfile.write((json.dumps(reply) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    root = Path(__file__).resolve().parent.parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=17300)
    p.add_argument("--config", type=Path, default=root / "runs" / "xmage" / "pilot.json")
    args = p.parse_args()
    cfg = json.load(open(args.config))
    log_dir = Path(cfg.get("log_dir", "."))
    log_dir.mkdir(parents=True, exist_ok=True)
    server = Server(("127.0.0.1", args.port), Handler)
    server.brain = Brain(cfg, log_dir / f"decide-{args.port}.jsonl")  # type: ignore[attr-defined]
    print(f"MagicLP decision server on 127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
