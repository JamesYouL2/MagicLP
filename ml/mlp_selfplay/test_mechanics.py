"""Features v2 (mechanics.py): the registry, name reading, printed mechanics, and coverage of the pinned packs.

The pack tests read a DeckLogic checkout: $MAGICLP_DECKLOGIC, else cargo's checkout of sim-engine-v494
(7547985), the last pin whose packs have the printed text; they are skipped when neither is there.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
from pathlib import Path
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_features  # noqa: E402
import mechanics  # noqa: E402
import train_multi  # noqa: E402

PINNED = "7547985"
LIVE = ["FRA", "HOB", "TRK", "ECL", "MSH", "SOS", "TMT", "TLA", "OM1", "FDN", "DSK", "TDM", "DFT", "EOE", "FIN"]


def checkout() -> Path | None:
    env = os.environ.get("MAGICLP_DECKLOGIC")
    if env:
        return Path(env)
    hits = glob.glob(os.path.expanduser(f"~/.cargo/git/checkouts/decklogic-*/{PINNED}"))
    return Path(hits[0]) if hits else None


DL = checkout()
REG = mechanics.Registry()


def card(**kw) -> dict:
    base = {"grp_id": 1, "name": "Test", "cost": {"generic": 1, "colored": [0] * 6, "hybrid": [0] * 10, "x": 0},
            "types": ["creature"], "subtypes": [], "colors": [], "power": 1, "toughness": 1, "keywords": 0,
            "legendary": False, "layout": {"layout": "normal"}, "abilities": [], "min_blockers": 1}
    return {**base, **kw}


class RegistryTest(unittest.TestCase):
    def test_no_word_is_both_inert_and_meaningful(self):
        self.assertFalse(set(REG.words) & REG.inert)

    def test_phrases_come_first(self):
        missing: set = set()
        self.assertIn("counterspell", REG.name("counter_spell", missing, "op"))
        self.assertNotIn("counters", REG.name("counter_spell", missing, "op"))
        self.assertIn("counters", REG.name("add_counter_on", missing, "op"))
        self.assertEqual(REG.name("gain_control", missing, "op"), ["steal"])
        self.assertIn("lifegain", REG.name("gain_life", missing, "op"))
        self.assertFalse(missing)

    def test_unknown_words_are_reported(self):
        missing: set = set()
        REG.name("frobnicate_target", missing, "op")
        self.assertEqual(missing, {"word 'frobnicate' (in op:frobnicate_target)"})

    def test_keyword_bits_past_32_are_read(self):
        missing: set = set()
        self.assertIn("shrink", REG.bits(1 << 33, missing, "card"))  # wither: v1 reads only bits 0-31
        REG.bits(1 << 40, missing, "card")
        self.assertEqual(missing, {"keyword bit 40 (in card)"})

    @unittest.skipUnless(DL, "no DeckLogic checkout")
    def test_keywords_match_the_engine(self):
        text = (DL / "src-tauri/sim/src/keywords.rs").read_text()
        engine = {int(b): n for b, n in re.findall(r"^\s*[A-Z_]+ = (\d+), \"([^\"]+)\";", text, re.M)}
        engine[26] = "color protection display"  # declared apart from the macro, display only
        self.assertEqual({b: n for b, (n, _) in REG.keywords.items()}, engine)


class PrintedTest(unittest.TestCase):
    def test_lines(self):
        cases = {
            "Flying, vigilance": ["flying", "vigilance"],
            "Ward {2}": ["ward"],
            "Landfall — Whenever a land you control enters, draw a card.": ["landfall"],
            "Affinity for artifacts": ["affinity"],
            "Islandcycling {2} (reminder.)": ["landcycling"],
            "8+ | Flying": ["flying"],
            "Choose one —": ["modal"],
            "I — Target creature fights up to one target creature.": [],
            "Enchant creature you control": ["enchant"],
            "When this creature enters, choose one —": [],
            "Draw a card.": [],
            "Web-slinging {2}{U}": ["web-slinging"],
        }
        for line, want in cases.items():
            self.assertEqual(mechanics.printed(line), want, line)

    def test_faces(self):
        self.assertEqual(mechanics.printed("Flying\n//\nHaste"), ["flying", "haste"])


class CardTest(unittest.TestCase):
    def test_roles(self):
        c = card(keywords=1, kicker_cost=[{"pay": "mana", "cost": "R"}], abilities=[
            {"trigger": "etb", "cost": None, "ops": [{"op": "damage", "amount": {"amount": "literal", "value": 2}}],
             "condition": {"when": "always"}},
            {"trigger": None, "cost": [{"pay": "sacrifice_self"}], "ops": [{"op": "draw"}], "condition": {"when": "kicked"}}])
        missing: set = set()
        got = mechanics.card_concepts(c, REG, missing, "Flying\nKicker {R}")
        self.assertFalse(missing)
        self.assertIn("damage", got["eff"])
        self.assertIn("draw", got["eff"])
        self.assertIn("etb", got["trig"])
        self.assertIn("kicker", got["qual"])
        self.assertIn("sacrifice", got["cost"])
        self.assertIn("evasion", got["mech"])
        self.assertIn("kicker", got["mech"])

    def test_granted_keywords_are_effects(self):
        c = card(abilities=[{"trigger": None, "ops": [{"op": "keyword_grant", "keywords": 1}]}])
        got = mechanics.card_concepts(c, REG, set())
        self.assertIn("evasion", got["eff"])

    def test_unknown_card_field(self):
        missing: set = set()
        mechanics.card_concepts(card(brand_new_field=True), REG, missing)
        self.assertEqual(missing, {"card field 'brand_new_field'"})

    def test_unknown_printed_mechanic(self):
        missing: set = set()
        mechanics.card_concepts(card(), REG, missing, "Frobnicate {2}")
        self.assertEqual(missing, {"printed mechanic 'frobnicate'"})


class TableTest(unittest.TestCase):
    def pack(self, op: str = "draw") -> dict:
        return {"set_code": "TST", "cards": [card(abilities=[{"trigger": None, "ops": [{"op": op}]}]), card(grp_id=2)],
                "tokens": [{"def": card(grp_id=0, name="Bird token")}], "oracle": [{"name": "Test", "oracle": "Flying"}]}

    def test_v2_is_v1_then_mechanics(self):
        pack = self.pack()
        v1, _, _ = card_features.build(pack)
        v2 = train_multi.feature_table(pack, [], v2=True)
        self.assertEqual(v2.shape, (4, len(card_features.columns()) + len(mechanics.columns())))
        np.testing.assert_array_equal(v2[:, :v1.shape[1]], v1)
        self.assertFalse(v2[0].any())

    def test_v2_refuses_an_unmapped_pack(self):
        with self.assertRaises(SystemExit):
            train_multi.feature_table(self.pack("frobnicate"), [], v2=True)

    def test_v2_refuses_a_pack_without_printed_text(self):
        for oracle in ([], [{"name": "Test"}], [{"name": "Test", "oracle": ""}]):
            with self.assertRaisesRegex(SystemExit, "no printed text"):
                train_multi.feature_table({**self.pack(), "oracle": oracle}, [], v2=True)


@unittest.skipUnless(DL, "no DeckLogic checkout")
class LivePacksTest(unittest.TestCase):
    def test_every_live_pack_is_mapped(self):
        seen = []
        for s in LIVE:
            with gzip.open(DL / f"etl/sim/sim_{s}.json.gz") as handle:
                pack = json.load(handle)
            if not any(o.get("oracle") for o in pack.get("oracle", [])):
                continue  # DSK never had the text; since sim-engine-v495 no pack has
            seen.append(s)
            table, names, missing = mechanics.build(pack, REG)
            self.assertEqual(missing, set(), s)
            self.assertEqual(table.shape[0], len(pack["cards"]) + len(pack["tokens"]) + 1)
            for (c, _), row in zip(mechanics.rows_of(pack), table[1:]):
                if c["abilities"] or c["keywords"]:  # vanilla creatures and plain tokens have none
                    self.assertTrue(row.any(), f"{s}: {c['name']} has abilities but no concept")
        if not seen:
            self.skipTest("this checkout's packs have no printed text (sim-engine-v495 and later)")


if __name__ == "__main__":
    unittest.main()
