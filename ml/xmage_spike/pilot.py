"""MagicLP as a mage-bench player: drives one XMage seat through the bridge's MCP tools.

Launched by mage-bench's orchestrator in place of its sleepwalker client (same
arguments), with mage-bench's venv python plus numpy:

    python ml/xmage_spike/pilot.py --server localhost --port 17171 --username X \
        --project-root ~/xmage-up [--deck d.dck]

Reads its config from the JSON file in $MAGICLP_PILOT_CONFIG (weights, vocab,
static facts, log dir). The network makes priority plays, attacks, blocks,
targets, mulligans and cards to bottom; everything else has a fixed default.
Every prompt and answer is logged as JSON lines for checking the mapping.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from encode import (Q_ATTACK, Q_BLOCK, Q_BOTTOM, Q_MULLIGAN, Q_PRIORITY,  # noqa: E402
                    Q_TRIGGER, Encoder, Memory, rules_keywords)
from mcp import MCPError  # noqa: E402
from mlpnet import Net  # noqa: E402

from magebench.pilot.bridge_transport import build_bridge_launch_args, spawn_bridge_http  # noqa: E402
from magebench.pilot.tool_error import ToolExecutionError, extract_text_content  # noqa: E402

ACT_CAP = 3          # activations of one permanent's ability per turn
SAME_PROMPT_CAP = 8  # identical prompts in a row before falling back to the default answer
CAST_CAP = 2         # attempts to cast one card per turn (a cast with no legal targets fails and returns it)
RAW_PER_PROMPT = 2   # raw statuses logged per kind of prompt, for checking the mapping


class Pilot:
    def __init__(self, session, username: str, cfg: dict, log_path: Path):
        self.s = session
        self.me = username
        self.net = Net(cfg["weights"])
        self.enc = Encoder(json.load(open(cfg["vocab"])), json.load(open(cfg["static"])))
        self.mem = Memory()
        self.log = open(log_path, "a")
        self.casting = None        # ("cast"|"activate", id, k, name) of our last play, for its targets
        self.targets_picked = []   # targets already chosen for that play
        self.act_count: dict[tuple, int] = {}
        self.act_turn = -1
        self.chosen_ability = None
        self.last_prompt = None
        self.same_prompt = 0
        self.stats: dict[str, int] = {}
        self.raw_seen: dict[str, int] = {}
        self.game_over = False

    # --- plumbing -------------------------------------------------------
    async def call(self, tool: str, args: dict | None = None) -> dict:
        res = await self.s.call_tool(tool, args or {})
        return json.loads(extract_text_content(tool, res))

    def note(self, **kw):
        kw["t"] = round(time.time(), 3)
        self.log.write(json.dumps(kw, default=str) + "\n")
        self.log.flush()

    def bump(self, key: str):
        self.stats[key] = self.stats.get(key, 0) + 1

    async def state(self) -> dict:
        st = await self.call("get_game_state")
        self.mem.observe(st)
        key = "state_stack" if st.get("stack") else "state"
        if self.raw_seen.get(key, 0) < 3:
            self.raw_seen[key] = self.raw_seen.get(key, 0) + 1
            self.note(ev="raw_state", state=st)
        return st

    def pick(self, st: dict, question: int, rows: list, label: str, **kw) -> int:
        if len(rows) == 1:
            return 0
        enc, _ = self.enc.encode(st, self.me, self.mem, question, rows, **kw)
        value, logits = self.net.forward(enc)
        k = int(np.argmax(logits))
        self.bump("net_" + label)
        self.note(ev="net", label=label, value=round(value, 3), rows=rows, logits=[round(float(x), 2) for x in logits],
                  pick=k)
        return k

    # --- main loop ------------------------------------------------------
    async def run(self):
        status = await self.call("pass_priority")
        while True:
            if status.get("game_over") or status.get("player_dead"):
                if not self.game_over:
                    self.game_over = True
                    end = {}
                    try:
                        st = await self.call("get_game_state")
                        end["life"] = {p.get("name"): p.get("life") for p in st.get("players") or []}
                        end["turn"] = st.get("turn")
                        log = await self.call("get_game_log", {"max_chars": 1500})
                        end["log_tail"] = str(log.get("log") or "")[-1500:]
                    except Exception as e:  # noqa: BLE001
                        end["error"] = repr(e)
                    self.note(ev="game_over", status=status, stats=self.stats, **end)
                # Wait for the next game of the match, if any.
                status = await self.call("pass_priority")
                if status.get("game_over") and not status.get("action_pending"):
                    await asyncio.sleep(2)
                continue
            if not status.get("action_pending"):
                await asyncio.sleep(0.05)
                status = await self.call("get_action_choices")
                continue
            sig = json.dumps([status.get("action_type"), status.get("message"), status.get("choices")], sort_keys=True,
                             default=str)
            self.same_prompt = self.same_prompt + 1 if sig == self.last_prompt else 0
            self.last_prompt = sig
            kind = "%s|%s" % (status.get("action_type"), re.sub(r"[^a-z ]", "", str(status.get("message") or "").lower())[:30])
            if self.raw_seen.get(kind, 0) < RAW_PER_PROMPT:
                self.raw_seen[kind] = self.raw_seen.get(kind, 0) + 1
                self.note(ev="raw", kind=kind, status=status)
            try:
                answer = await self.decide(status)
            except Exception as e:  # noqa: BLE001 - a bad mapping must not stall the game
                self.note(ev="decide_error", error=repr(e), status=status)
                self.bump("decide_error")
                answer = self.default_answer(status)
            self.note(ev="answer", type=status.get("action_type"), msg=status.get("message"), answer=answer)
            if answer is None:
                status = await self.call("pass_priority")
                continue
            res = await self.call("choose_action", answer)
            if res.get("success") is False:
                self.note(ev="rejected", answer=answer, res=res)
                self.bump("rejected")
                fallback = self.default_answer(status)
                if fallback is None:
                    status = await self.call("pass_priority")
                    continue
                res = await self.call("choose_action", fallback)
            status = res if res.get("action_pending") or res.get("game_over") else await self.call("get_action_choices")

    def default_answer(self, status: dict):
        t = status.get("action_type")
        rt = status.get("response_type")
        if t == "GAME_SELECT":
            return None  # pass priority / declare nothing
        if rt == "boolean":
            return {"choice": "no"}
        if rt == "amount":
            return {"amount": int(status.get("min") or 0)}
        if rt == "multi_amount":
            items = status.get("items") or []
            return {"amounts": [int(i.get("default") or i.get("min") or 0) for i in items]}
        if rt == "pile":
            return {"pile": 1}
        if status.get("can_cancel"):
            return {"choice": "no"}
        return {"choice": "0"}

    async def decide(self, status: dict):
        t = status.get("action_type")
        if self.same_prompt >= SAME_PROMPT_CAP:
            self.bump("loop_fallback")
            return self.default_answer(status)
        if t == "GAME_SELECT":
            phase = status.get("combat_phase")
            # pass_priority says "attackers"/"blockers", get_action_choices "declare_attackers"/"declare_blockers".
            if phase in ("declare_attackers", "attackers"):
                return await self.attack(status)
            if phase in ("declare_blockers", "blockers"):
                return await self.block(status)
            return await self.priority(status)
        if t == "GAME_ASK":
            return await self.ask(status)
        if t == "GAME_TARGET":
            return await self.target(status)
        if t == "GAME_CHOOSE_ABILITY":
            return self.choose_ability(status)
        if t in ("GAME_PLAY_MANA", "GAME_PLAY_XMANA"):
            return self.pay_mana(status)
        if t == "GAME_GET_AMOUNT":
            # X spells and "pay any amount": the largest the prompt allows.
            return self.x_amount(status)
        return self.default_answer(status)

    # --- priority -------------------------------------------------------
    async def priority(self, status: dict):
        choices = [c for c in status.get("choices") or [] if c.get("action") in ("land", "cast", "activate")]
        self.casting = None  # back at priority: the last play is done with its targets
        if not choices:
            return None
        st = await self.state()
        turn = int(st.get("turn") or 0)
        if turn != self.act_turn:
            self.act_turn, self.act_count = turn, {}
        self.mem.my_land_drops = int(status.get("land_drops_used") or 0)
        rows, back = [("pass",)], [None]
        for c in choices:
            if c["action"] == "land":
                rows.append(("land", c["id"]))
                back.append((c, None))
            elif c["action"] == "cast":
                if self.act_count.get((c["id"], "cast"), 0) >= CAST_CAP:
                    self.bump("filtered_cast")
                    continue
                rows.append(("cast", c["id"], []))
                back.append((c, None))
            else:
                names = c.get("playable_abilities") or [None]
                for k, name in enumerate(names):
                    if self.act_count.get((c["id"], k), 0) >= ACT_CAP or self.noop_equip(st, c["id"], name):
                        self.bump("filtered_activate")
                        continue
                    rows.append(("activate", c["id"], k, []))
                    back.append((c, name))
        k = self.pick(st, Q_PRIORITY, rows, "priority")
        if back[k] is None:
            return None
        c, ability = back[k]
        row = rows[k]
        if row[0] == "activate":
            self.act_count[(c["id"], row[2])] = self.act_count.get((c["id"], row[2]), 0) + 1
            self.casting = ("activate", c["id"], row[2], c.get("name"))
        else:
            if row[0] == "cast":
                self.act_count[(c["id"], "cast")] = self.act_count.get((c["id"], "cast"), 0) + 1
            self.casting = (row[0], c["id"], 0, c.get("name"))
        self.chosen_ability = ability
        self.targets_picked = []
        return {"choice": str(c["index"])}

    def noop_equip(self, st: dict, pid: str, ability: str | None) -> bool:
        """Equip on an attached Equipment when we control no other creature: does nothing."""
        if not ability or not str(ability).lower().startswith("equip"):
            return False
        me = next((p for p in st.get("players") or [] if p.get("is_you")), {})
        bf = me.get("battlefield") or []
        eq = next((c for c in bf if c.get("id") == pid), None)
        if not eq or not eq.get("attached"):
            return False
        return sum(1 for c in bf if c.get("is_creature") and c.get("id") != pid) <= 1

    # --- combat ---------------------------------------------------------
    async def attack(self, status: dict):
        cands = [c["id"] for c in status.get("choices") or [] if c.get("choice_type") == "attacker"]
        if not cands:
            return {"choice": "no"}
        st = await self.state()
        chosen: list[str] = []
        while True:
            rows = [("attack", c) for c in cands if c not in chosen]
            if not rows:
                break
            rows.append(("done_attack",))
            k = self.pick(st, Q_ATTACK, rows, "attack", pending_attacks=chosen)
            if rows[k][0] != "attack":
                break
            chosen.append(rows[k][1])
        self.bump("attackers_%d" % min(len(chosen), 3))
        return {"attackers": ",".join(chosen)} if chosen else {"choice": "no"}

    async def block(self, status: dict):
        blockers = [c["id"] for c in status.get("choices") or [] if c.get("choice_type") == "blocker"]
        attackers = [a["id"] for a in status.get("incoming_attackers") or [] if "id" in a]
        if not blockers or not attackers:
            return {"choice": "no"}
        st = await self.state()
        perm = {c.get("id"): c for p in st.get("players") or [] for c in p.get("battlefield") or []}

        def kw(pid):
            c = perm.get(pid, {})
            return rules_keywords(c.get("rules")) | int(self.enc.facts(c.get("name"), bool(c.get("token"))).get("keywords") or 0)

        def legal(b, a):
            # A flyer is blocked only by flying or reach; nothing else is checked here.
            return not (kw(a) & 1) or bool(kw(b) & 3)

        pairs: list[tuple[str, str]] = []
        while True:
            used = {b for b, _ in pairs}
            rows = [("block", b, a) for b in blockers if b not in used for a in attackers if legal(b, a)]
            if not rows:
                break
            rows.append(("done_block",))
            k = self.pick(st, Q_BLOCK, rows, "block", pending_blocks=pairs)
            if rows[k][0] != "block":
                break
            pairs.append((rows[k][1], rows[k][2]))
        return {"blockers": ",".join(f"{b}:{a}" for b, a in pairs)} if pairs else {"choice": "no"}

    # --- other prompts ----------------------------------------------------
    async def ask(self, status: dict):
        msg = str(status.get("message") or "").lower()
        if "mulligan" in msg:
            st = await self.state()
            k = self.pick(st, Q_MULLIGAN, [("keep",), ("mulligan",)], "mulligan")
            if k == 1:
                self.mem.mulligans += 1
                return {"choice": "yes"}
            return {"choice": "no"}
        # Optional abilities, "pay X?" and similar: yes.
        return {"choice": "yes"}

    async def target(self, status: dict):
        choices = status.get("choices") or []
        if not choices:
            return self.default_answer(status)
        msg = str(status.get("message") or "")
        low = msg.lower()
        required = bool(status.get("required"))
        st = await self.state()
        me_name = self.me

        def as_target(c):
            if c.get("target_type") == "player":
                return ("me",) if c.get("is_you") or c.get("name") == me_name else ("opp",)
            return ("obj", c.get("id"))

        if "bottom" in low and (st.get("turn") in (0, None) or "mulligan" in low or "library" in low):
            rows = [("bottom", c.get("id")) for c in choices]
            k = self.pick(st, Q_BOTTOM, rows, "bottom", extra={"count": 1})
            return {"choice": str(choices[k]["index"])}
        if "to attack" in low:
            # Which defender an attacker attacks: the opponent.
            opp = next((c for c in choices if c.get("target_type") == "player" and not c.get("is_you")), choices[0])
            return {"choice": str(opp["index"])}
        if "discard" in low:
            return {"choice": str(self.discard_choice(st, choices)["index"])}
        if "starting player" in low:
            mine = next((c for c in choices if c.get("is_you")), choices[0])
            return {"choice": str(mine["index"])}
        if "surveil" in low or ("graveyard" in low and "put" in low and not self.casting):
            return self.surveil_choice(st, choices)
        if "up to" in low and self.targets_picked:
            # "Up to N" targets: one is enough.
            return {"choice": "no"}

        if self.casting:
            kind, pid, ability, _ = self.casting
            rows = [(kind, pid, self.targets_with(as_target(c))) if kind == "cast"
                    else ("activate", pid, ability, self.targets_with(as_target(c))) for c in choices]
            k = self.pick(st, Q_PRIORITY, rows, "target")
        else:
            stack = st.get("stack") or []
            subject = next((s.get("id") for s in stack if s.get("owner") == me_name), None)
            rows = [("trigger", self.targets_with(as_target(c))) for c in choices]
            k = self.pick(st, Q_TRIGGER, rows, "trigger_target", extra={"subject": subject})
        self.targets_picked.append(as_target(choices[k]))
        return {"choice": str(choices[k]["index"])}

    def surveil_choice(self, st: dict, choices: list) -> dict:
        """Surveil: bin a land when we have five or more on the battlefield, keep anything else."""
        me = next((p for p in st.get("players") or [] if p.get("is_you")), {})
        lands = sum(1 for c in me.get("battlefield") or [] if c.get("is_land"))
        for c in choices:
            if lands >= 5 and self.enc.facts(c.get("name")).get("land"):
                return {"choice": str(c["index"])}
        return {"choice": "no"}

    def x_amount(self, status: dict) -> dict:
        """X: all the untapped lands left after the rest of the cost."""
        lo = int(status.get("min") or 0)
        hi = int(status.get("max") if status.get("max") is not None else lo)
        src = re.search(r"source: ([^)]+)\)", str(status.get("message") or ""))
        mv = self.enc.facts(src.group(1)).get("mv", 0) if src else 0
        return {"amount": max(lo, min(hi, int(status.get("untapped_lands") or 0) - int(mv or 0)))}

    def targets_with(self, t):
        return list(self.targets_picked) + [t]

    def discard_choice(self, st: dict, choices: list) -> dict:
        """Discard a land when we have five or more on the battlefield, else the costliest card."""
        me = next((p for p in st.get("players") or [] if p.get("is_you")), {})
        lands = sum(1 for c in me.get("battlefield") or [] if c.get("is_land"))
        hand = {c.get("id"): c for c in me.get("hand") or []}

        def mv(c):
            h = hand.get(c.get("id"), {})
            return self.enc.facts(c.get("name")).get("mv", len(re.findall(r"\{", h.get("mana_cost", ""))))

        def is_land(c):
            return bool(hand.get(c.get("id"), {}).get("is_land") or self.enc.facts(c.get("name")).get("land"))

        land_cards = [c for c in choices if is_land(c)]
        if lands >= 5 and land_cards:
            return land_cards[0]
        spells = [c for c in choices if not is_land(c)]
        if spells:
            return max(spells, key=mv)
        return choices[0]

    def choose_ability(self, status: dict):
        choices = status.get("choices") or []
        want = (self.chosen_ability or "").lower()
        if want:
            for c in choices:
                if want[:20] and want[:20] in str(c.get("description", "")).lower():
                    return {"choice": str(c["index"])}
        for c in choices:
            if "cancel" not in str(c.get("description", "")).lower():
                return {"choice": str(c["index"])}
        return {"choice": "0"}

    def pay_mana(self, status: dict):
        for c in status.get("choices") or []:
            if c.get("choice_type") in ("tap_source", "pool_mana", "mana_source"):
                return {"choice": c.get("id") or str(c["index"])}
        return {"choice": "no"}


async def main_async(args, cfg: dict):
    launch = build_bridge_launch_args(server=args.server, port=args.port, username=args.username,
                                      deck_path=args.deck, heap_size_mb=512)
    log_dir = Path(cfg.get("log_dir", "."))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"pilot-{args.username}-{int(time.time())}.jsonl"
    async with spawn_bridge_http(mvn_args=launch.mvn_args, project_root=args.project_root,
                                 jvm_args=launch.jvm_args) as session:
        await session.initialize()
        pilot = Pilot(session, args.username, cfg, log_path)
        pilot.note(ev="start", user=args.username, deck=str(args.deck))
        while True:
            try:
                await pilot.run()
            except (MCPError, OSError, RuntimeError, ToolExecutionError, TypeError, json.JSONDecodeError) as e:
                pilot.note(ev="error", error=repr(e))
                if "shut down" in repr(e):
                    return  # the bridge is gone: the match is over
                await asyncio.sleep(1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="localhost")
    p.add_argument("--port", type=int, default=17171)
    p.add_argument("--username", default="MagicLP")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--deck", type=Path)
    args = p.parse_args()
    args.project_root = args.project_root.resolve()
    cfg = json.load(open(os.environ["MAGICLP_PILOT_CONFIG"]))
    try:
        asyncio.run(main_async(args, cfg))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
