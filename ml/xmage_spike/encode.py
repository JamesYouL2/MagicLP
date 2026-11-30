"""mage-bench bridge JSON -> MagicLP's mlp-enc-v3 inputs for one decision.

Mirrors src-tauri/sim/examples/mlp_actor/encode.rs (the columns are documented
there) as ml/phase_spike/mlp_adapter/encode.rs does for phase, from what the
bridge's get_game_state reports plus a few facts the pilot remembers between
calls (`Memory`). Columns neither engine reports stay 0, as in the phase spike.

Rows are tuples:
  ("pass",) ("land", id) ("cast", id, targets) ("activate", id, k, targets)
  ("attack", id) ("done_attack",) ("block", blocker, attacker) ("done_block",)
  ("keep",) ("mulligan",) ("bottom", id) ("trigger", targets)
where targets is a list of ("obj", id), ("me",) or ("opp",).
"""
from __future__ import annotations

import re

import numpy as np

from mlpnet import F_ARG, F_GLOBAL, F_OBJ, MAX_REFS

ROLE_SOURCE, ROLE_TARGET = 0, 1
Q_MULLIGAN, Q_BOTTOM, Q_PRIORITY, Q_ATTACK, Q_BLOCK, Q_TRIGGER = 2, 3, 4, 5, 7, 15

KEYWORD_BITS = {
    "flying": 0, "reach": 1, "menace": 2, "deathtouch": 3, "lifelink": 4, "trample": 5,
    "vigilance": 6, "first strike": 7, "double strike": 8, "defender": 9, "haste": 10,
    "flash": 11, "ward": 12, "hexproof": 13, "indestructible": 14, "prowess": 20,
    "convoke": 21, "fear": 23,
}

STEPS = ["UNTAP", "UPKEEP", "DRAW", "PRECOMBAT_MAIN", "BEGIN_COMBAT", "DECLARE_ATTACKERS",
         "DECLARE_BLOCKERS", "FIRST_COMBAT_DAMAGE", "COMBAT_DAMAGE", "END_COMBAT",
         "POSTCOMBAT_MAIN", "END_TURN", "CLEANUP"]
STEP_ALIASES = {"MAIN_1": "PRECOMBAT_MAIN", "MAIN_2": "POSTCOMBAT_MAIN", "END": "END_TURN",
                "END_STEP": "END_TURN", "BEGINNING_OF_COMBAT": "BEGIN_COMBAT",
                "FIRST_STRIKE_DAMAGE": "FIRST_COMBAT_DAMAGE"}

# The bridge lists the stack top first (XMage's SpellStack iterates from the top).
STACK_TOP_FIRST = True


def step_name(state: dict) -> str:
    s = re.sub(r"[^A-Z0-9]+", "_", str(state.get("step") or "").upper()).strip("_")
    return STEP_ALIASES.get(s, s)


def window_index(state: dict, stack: list) -> int:
    if stack:
        return 7 if stack[0].get("kind") == "triggered" else 5
    s = step_name(state)
    if s in ("DECLARE_ATTACKERS",):
        return 1
    if s == "FIRST_COMBAT_DAMAGE":
        return 6
    if s in ("DECLARE_BLOCKERS", "COMBAT_DAMAGE", "END_COMBAT"):
        return 2
    if s == "POSTCOMBAT_MAIN":
        return 3
    if s in ("END_TURN", "CLEANUP"):
        return 4
    return 0


def rules_keywords(rules) -> int:
    """Keyword bits from XMage rules lines such as "Flying, vigilance" or "Ward {2}"."""
    bits = 0
    for line in rules or []:
        line = re.sub(r"\([^)]*\)", "", str(line)).strip().lower().rstrip(".")
        for piece in line.split(","):
            piece = piece.strip()
            if piece.startswith("ward"):
                bits |= 1 << 12
            elif piece in KEYWORD_BITS:
                bits |= 1 << KEYWORD_BITS[piece]
            elif re.fullmatch(r"(plains|island|swamp|mountain|forest|desert|legendary land)walk", piece):
                bits |= 1 << 18
    return bits


def to_int(x, default=0) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        m = re.match(r"-?\d+", str(x)) if x is not None else None
        return int(m.group()) if m else default


def clamp8(x) -> int:
    return max(-127, min(127, int(x)))


def clamp16(x) -> int:
    return max(-32000, min(32000, int(x)))


class Memory:
    """What the pilot remembers between calls: board age, who went first, land drops, mulligans."""

    def __init__(self):
        self.entered: dict[str, int] = {}
        self.first_player: str | None = None
        self.turn = -1
        self.lands_at_turn_start: dict[str, int] = {}
        self.my_land_drops = 0
        self.mulligans = 0

    def observe(self, state: dict) -> None:
        turn = to_int(state.get("turn"), 0)
        players = state.get("players") or []
        if turn != self.turn:
            self.turn = turn
            self.my_land_drops = 0
            self.lands_at_turn_start = {p["name"]: sum(1 for c in p.get("battlefield") or [] if c.get("is_land"))
                                        for p in players}
            active = state.get("active_player")
            if self.first_player is None and active and turn >= 1:
                # Odd turns belong to the player who went first.
                other = [p["name"] for p in players if p["name"] != active]
                self.first_player = active if turn % 2 == 1 else (other[0] if other else active)
        for p in players:
            for c in p.get("battlefield") or []:
                self.entered.setdefault(c["id"], turn)

    def lands_played(self, state: dict, p: dict, me: bool) -> int:
        if p["name"] != state.get("active_player"):
            return 0
        if me:
            return self.my_land_drops
        now = sum(1 for c in p.get("battlefield") or [] if c.get("is_land"))
        return max(0, min(1, now - self.lands_at_turn_start.get(p["name"], now)))


class Encoder:
    def __init__(self, vocab: dict, static: dict):
        self.vocab, self.static = vocab, static

    @staticmethod
    def _name(name, token: bool) -> tuple[str, bool]:
        """XMage calls tokens "Thopter Token"; the pack calls them "Thopter"."""
        name = str(name or "")
        if name.endswith(" Token"):
            return name[:-6], True
        return name, token

    def vocab_of(self, name: str, token: bool = False) -> int:
        name, token = self._name(name, token)
        front = name.split(" // ")[0]
        if token:
            v = self.vocab["tokens"].get(name) or self.vocab["tokens"].get(front)
            if v:
                return v
        return self.vocab["cards"].get(name) or self.vocab["cards"].get(front) or 0

    def facts(self, name: str, token: bool = False) -> dict:
        name, token = self._name(name, token)
        front = name.split(" // ")[0]
        tables = (self.static["tokens"], self.static["cards"]) if token else (self.static["cards"], self.static["tokens"])
        for t in tables:
            if name in t:
                return t[name]
            if front in t:
                return t[front]
        return {}

    def encode(self, state: dict, me_name: str, mem: Memory, question: int, rows: list,
               pending_attacks=(), pending_blocks=(), extra: dict | None = None):
        """Encode one decision. Returns (enc dict for mlpnet.Net.forward, object row by id)."""
        extra = extra or {}
        players = state.get("players") or []
        me = next((p for p in players if p.get("is_you") or p.get("name") == me_name), players[0] if players else {})
        opp = next((p for p in players if p is not me), {})
        player_names = {p.get("name") for p in players}
        turn = to_int(state.get("turn"), 0)

        attacking, blocked, blocking = {}, set(), set()
        for g in state.get("combat") or []:
            to_perm = g.get("defending") not in player_names
            for a in g.get("attackers") or []:
                if "id" in a:
                    attacking[a["id"]] = to_perm
                    if g.get("blocked"):
                        blocked.add(a["id"])
            for b in g.get("blockers") or []:
                if "id" in b:
                    blocking.add(b["id"])
        for a in pending_attacks:
            attacking[a] = False
        for b, a in pending_blocks:
            blocking.add(b)
            blocked.add(a)

        controller = {}
        for p in players:
            for c in p.get("battlefield") or []:
                controller[c["id"]] = p is me

        obj_vocab, obj_group, feats, by_id = [], [], [], {}

        def push(c: dict, zone: str, mine: bool, owned: bool):
            if c.get("id") in by_id:
                return
            token = bool(c.get("token"))
            fx = self.facts(c.get("name"), token)
            f = np.zeros(F_OBJ, np.int16)
            f[0], f[1] = int(mine), int(owned)
            f[{"hand": 2, "battlefield": 3, "graveyard": 4, "exile": 5}[zone]] = 1
            on_bf = zone == "battlefield"
            power = c.get("power", fx.get("power"))
            tough = c.get("toughness", fx.get("toughness"))
            f[8], f[9] = clamp8(to_int(power)), clamp8(to_int(tough))
            f[10] = clamp8(to_int(c.get("damage", 0)))
            if c.get("loyalty") is not None:
                f[11], f[12] = 1, clamp8(to_int(c["loyalty"]))
            f[13] = int(bool(c.get("tapped")))
            f[14] = int(on_bf and bool(c.get("summoning_sick")))
            counters = c.get("counters") or {}
            f[15] = clamp8(to_int(counters.get("+1/+1", counters.get("p1p1", 0))))
            f[16] = clamp8(to_int(counters.get("-1/-1", counters.get("m1m1", 0))))
            if on_bf and c.get("id") in mem.entered:
                f[17], f[18] = 1, clamp8(min(5, max(0, turn - mem.entered[c["id"]])))
            cid = c.get("id")
            if cid in attacking:
                f[19], f[21] = 1, int(attacking[cid])
            f[20] = int(cid in blocked)
            f[22] = int(cid in blocking)
            f[23] = int(bool(c.get("attached")))
            f[24] = clamp8(to_int(c.get("mv", fx.get("mv", 0))))
            f[25] = int(bool(c.get("is_creature", fx.get("creature", False))))
            f[26] = int(bool(c.get("is_land", fx.get("land", False))))
            f[29] = int(token)
            bits = int(fx.get("keywords", 0) or 0) | rules_keywords(c.get("rules"))
            for bit in range(32):
                if bits >> bit & 1:
                    f[30 + bit] = 1
            f[27] = f[30 + 12]
            by_id[cid] = len(feats)
            obj_vocab.append(self.vocab_of(c.get("name"), token))
            if zone == "battlefield":
                obj_group.append(0 if mine else 1)
            elif zone == "hand":
                obj_group.append(2)
            elif zone == "graveyard":
                obj_group.append(4 if owned else 5)
            else:
                obj_group.append(6)
            feats.append(f)

        # My hand, then every public zone. The opponent's hand is never read.
        for c in me.get("hand") or []:
            push(c, "hand", True, True)
        for p in (me, opp):
            for c in p.get("battlefield") or []:
                push(c, "battlefield", p is me, p is me)
        for p in (me, opp):
            for c in p.get("graveyard") or []:
                push(c, "graveyard", p is me, p is me)
        for p in (me, opp):
            for c in p.get("exile") or []:
                if c.get("face_down") and p is not me:
                    continue
                push(c, "exile", p is me, p is me)

        stack = list(state.get("stack") or [])
        if not STACK_TOP_FIRST:
            stack.reverse()
        for depth, item in enumerate(stack):
            f = np.zeros(F_OBJ, np.int16)
            mine = item.get("owner") == me.get("name")
            f[0] = f[1] = int(mine)
            f[6] = 1
            kind = item.get("kind", "spell")
            f[{"spell": 62, "activated": 63, "triggered": 64}.get(kind, 63)] = 1
            targets = item.get("targets") or []
            f[65] = clamp8(len(targets))
            for t in targets:
                tid, tname = t.get("id"), t.get("name", "")
                if tid in controller:
                    f[66 if controller[tid] else 67] = 1
                elif tname == me.get("name") or str(tname).startswith(str(me.get("name")) + " "):
                    f[68] = 1
                elif tname == opp.get("name") or str(tname).startswith(str(opp.get("name")) + " "):
                    f[69] = 1
            f[70] = clamp8(depth)
            name = item.get("source_card") or item.get("name")
            f[71] = int(bool(extra.get("subject")) and item.get("id") == extra.get("subject"))
            if item.get("id"):
                by_id.setdefault(item["id"], len(feats))
            obj_vocab.append(self.vocab_of(name))
            obj_group.append(3)
            feats.append(f)

        g = np.zeros(F_GLOBAL, np.int16)
        g[0] = clamp16(turn)
        s = step_name(state)
        if s in STEPS:
            g[1 + STEPS.index(s)] = 1
        g[14] = int(state.get("active_player") == me.get("name"))
        g[15] = int(mem.first_player == me.get("name"))
        for off, p, mine in ((16, me, True), (23, opp, False)):
            g[off + 0] = clamp16(to_int(p.get("life"), 20))
            g[off + 1] = clamp16(to_int(p.get("hand_size"), len(p.get("hand") or [])))
            g[off + 2] = clamp16(to_int(p.get("library_size"), 0))
            g[off + 3] = clamp16(len(p.get("graveyard") or []))
            g[off + 4] = mem.mulligans if mine else 0
            g[off + 5] = mem.lands_played(state, p, mine) if p else 0
        g[30 + question] = 1
        if question == Q_PRIORITY:
            g[54 + window_index(state, stack)] = 1
        elif question in (Q_MULLIGAN, Q_BOTTOM):
            g[62] = clamp16(extra.get("count", mem.mulligans))
        g[63] = clamp16(len(rows))
        g[64] = clamp16(len(stack))

        n_act = len(rows)
        kinds = np.zeros(n_act, np.int64)
        refs = np.full((n_act, MAX_REFS), -1, np.int64)
        roles = np.zeros((n_act, MAX_REFS), np.int64)
        args = np.zeros((n_act, F_ARG), np.int16)

        def obj(i):
            return by_id.get(i, -1)

        for r, row in enumerate(rows):
            rr: list[tuple[int, int]] = []
            a = args[r]

            def add_targets(targets):
                count = 0
                for t in targets:
                    if t[0] == "obj":
                        rr.append((obj(t[1]), ROLE_TARGET))
                    elif t[0] == "me":
                        a[0] = 1
                    elif t[0] == "opp":
                        a[1] = 1
                    count += 1
                a[2] = count

            k = row[0]
            if k == "pass":
                kinds[r] = 46
            elif k == "land":
                kinds[r] = 6
                rr.append((obj(row[1]), ROLE_SOURCE))
            elif k == "cast":
                kinds[r] = 7
                rr.append((obj(row[1]), ROLE_SOURCE))
                add_targets(row[2])
            elif k == "activate":
                kinds[r] = 8
                rr.append((obj(row[1]), ROLE_SOURCE))
                add_targets(row[3])
                a[15] = row[2]
            elif k == "trigger":
                kinds[r] = 11
                add_targets(row[1])
            elif k == "attack":
                kinds[r] = 12
                rr.append((obj(row[1]), ROLE_SOURCE))
                a[16] = 1
            elif k == "done_attack":
                kinds[r] = 13
            elif k == "block":
                kinds[r] = 15
                rr.append((obj(row[1]), ROLE_SOURCE))
                rr.append((obj(row[2]), ROLE_TARGET))
            elif k == "done_block":
                kinds[r] = 16
            elif k == "keep":
                kinds[r] = 3
            elif k == "mulligan":
                kinds[r] = 4
            elif k == "bottom":
                kinds[r] = 5
                rr.append((obj(row[1]), ROLE_SOURCE))
                a[14] = 1
            else:
                raise ValueError(f"unknown row {row}")
            slot = 0
            for ref, role in rr:
                if ref >= 0 and slot < MAX_REFS:
                    refs[r, slot], roles[r, slot] = ref, role
                    slot += 1

        enc = {
            "obj_vocab": np.asarray(obj_vocab, np.int64),
            "obj_group": np.asarray(obj_group, np.int64),
            "obj_feat": np.asarray(feats, np.float32).reshape(-1, F_OBJ),
            "glob": g.astype(np.float32),
            "act_kind": kinds,
            "act_card": np.zeros(n_act, np.int64),
            "act_refs": refs,
            "act_role": roles,
            "act_args": args.astype(np.float32),
        }
        return enc, by_id
