//! `mlp-enc-v3` from the bot protocol's JSON (`decklogic-bot/1`), for the
//! shared-library route (`decklogic-simlib`), where the actor sees a decision
//! as the JSON a protocol bot is sent instead of the simulator's Rust types.
//!
//! It must produce exactly what [`crate::encode::encode`] produces for the same
//! position: same rows, same columns, same values. Checked by playing the same
//! deals through `mlp_lib` and the typed `mlp_actor` and comparing every pair's
//! result and decision count (README, "The public simulator library").
//! Read [`crate::encode`] for what each column means; this file only says
//! where each value sits in the JSON.
//!
//! Adapted from DeckLogic's copy of this actor (MIT; see LICENSE).

use crate::encode::{Encoded, Vocab, F_ARG, F_GLOBAL, F_OBJ, MAX_REFS, ROLE_SOURCE, ROLE_TARGET};
use serde_json::Value;
use std::collections::HashMap;

/// The protocol's counter kinds in the encoder's column order: the column is the index.
pub const COUNTER_KINDS: [&str; 58] = [
    "plus",
    "minus",
    "stun",
    "lore",
    "hope",
    "hone",
    "trample",
    "quest",
    "finality",
    "time",
    "charge",
    "loyalty",
    "promotion",
    "peace",
    "indestructible",
    "soul",
    "incubation",
    "wish",
    "divinity",
    "fellowship",
    "revival",
    "rev",
    "flying",
    "hexproof",
    "plan",
    "landmark",
    "dread",
    "shield",
    "page",
    "first_strike",
    "lifelink",
    "deathtouch",
    "net",
    "chorus",
    "double_strike",
    "blight",
    "reach",
    "invasion",
    "haste",
    "menace",
    "vigilance",
    "void",
    "growth",
    "tower",
    "dream",
    "defense",
    "conqueror",
    "fire",
    "ice",
    "age",
    "incarnation",
    "film",
    "ingenuity",
    "bait",
    "stash",
    "decayed",
    "point",
    "luck",
];

/// `Color` in declaration order.
pub const COLORS: [&str; 6] = ["white", "blue", "black", "red", "green", "colorless"];

fn clamp8(x: i64) -> i8 {
    x.clamp(-127, 127) as i8
}

fn clamp16(x: i64) -> i16 {
    x.clamp(-32_000, 32_000) as i16
}

fn int(v: &Value) -> i64 {
    match v {
        Value::Number(n) => n.as_i64().unwrap_or(0),
        Value::Bool(b) => i64::from(*b),
        _ => 0,
    }
}

fn flag(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64().unwrap_or(0) != 0,
        _ => false,
    }
}

fn id(v: &Value) -> Option<u64> {
    v.as_u64()
}

fn len(v: &Value) -> usize {
    v.as_array().map_or(0, Vec::len)
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn step_index(step: &str) -> usize {
    match step {
        "untap" => 0,
        "upkeep" => 1,
        "draw" => 2,
        "precombat_main" => 3,
        "begin_combat" => 4,
        "declare_attackers" => 5,
        "declare_blockers" => 6,
        "first_strike_damage" => 7,
        "combat_damage" => 8,
        "end_combat" => 9,
        "postcombat_main" => 10,
        "end_step" => 11,
        _ => 12,
    }
}

fn window_index(window: &str) -> usize {
    match window {
        "post_attack_response" => 1,
        "post_block_response" => 2,
        "postcombat_main" => 3,
        "end_step" => 4,
        "stack_response" => 5,
        "first_strike_damage" => 6,
        "trigger_response" => 7,
        // precombat_main, and upkeep / draw (no trained slot; see encode.rs).
        _ => 0,
    }
}

/// The question's kind index and the object ids it names.
fn question_parts(q: &Value) -> (usize, Vec<u64>) {
    let one = |key: &str| id(&q[key]).into_iter().collect::<Vec<_>>();
    match q["kind"].as_str().unwrap_or("") {
        "untap" => (0, one("object")),
        "entry_attack_defender" => (1, one("card")),
        "mulligan" => (2, vec![]),
        "bottom" => (3, vec![]),
        "priority" => (4, vec![]),
        "declare_attackers" => (5, vec![]),
        "attack_tax" => (6, vec![]),
        "declare_blockers" => (7, vec![]),
        "pick" => (8, one("context")),
        "assign_combat_damage" => (9, [one("attacker"), one("blocker")].concat()),
        "assign_top" => (10, list(&q["revealed"]).iter().filter_map(id).collect()),
        "library_placement" => (11, one("card")),
        "choose_pile" => (12, vec![]),
        "behold_elf" => (13, vec![]),
        "behold_jace" => (14, vec![]),
        "trigger_targets" => (15, one("source")),
        "stored_choice" => (16, one("source")),
        "keyword_choice" => (16, [one("source"), one("card")].concat()),
        "pick_one_per_card_type" => (17, one("source")),
        "cast_card_copies" => (18, one("source")),
        "cast_produced_within_budget" => (19, one("source")),
        "remove_counters" => (20, one("target")),
        "choose_counter_kind" | "counter_replacement" => (21, one("target")),
        "damage_replacement" => {
            let mut subjects = one("source");
            subjects.extend(id(&q["target"]["object"]));
            (21, subjects)
        }
        "life_gain_replacement" | "mill_replacement" => (21, vec![]),
        "reveal_from_outside_the_game" => (22, one("source")),
        "choose_revealed_from_outside_the_game" => (23, one("source")),
        // trigger_order, and any kind this encoder predates.
        _ => (15, vec![]),
    }
}

fn summary(out: &mut [i16], s: &Value) {
    out[0] = clamp16(int(&s["life"]));
    out[1] = clamp16(int(&s["hand_count"]));
    out[2] = clamp16(int(&s["library_count"]));
    out[3] = clamp16(int(&s["graveyard_count"]));
    out[4] = int(&s["mulligans"]) as i16;
    out[5] = clamp16(int(&s["lands_played"]));
    out[6] = clamp16(int(&s["face_down_exile_count"]));
}

struct Rows {
    by_object: HashMap<u64, i32>,
    by_stack: HashMap<u64, i32>,
}

impl Rows {
    fn object(&self, v: &Value) -> i32 {
        id(v)
            .and_then(|i| self.by_object.get(&i).copied())
            .unwrap_or(-1)
    }
    fn stack(&self, v: &Value) -> i32 {
        id(v)
            .and_then(|i| self.by_stack.get(&i).copied())
            .unwrap_or(-1)
    }
}

fn vocab_object(vocab: &Vocab, grp: &Value, token: &Value) -> i32 {
    vocab.object(int(grp) as u32, token.as_u64().map(|t| t as u16))
}

fn group_of(o: &Value, seat: i64, extra: bool) -> u8 {
    match o["zone"].as_str().unwrap_or("") {
        "battlefield" => u8::from(int(&o["controller"]) != seat),
        "hand" if !extra => 2,
        "stack" => 3,
        "graveyard" => {
            if int(&o["owner"]) == seat {
                4
            } else {
                5
            }
        }
        "exile" => 6,
        _ => 7,
    }
}

fn push_object(
    enc: &mut Encoded,
    vocab: &Vocab,
    o: &Value,
    seat: i64,
    extra: bool,
    subjects: &[u64],
) {
    let mut f = [0i8; F_OBJ];
    f[0] = i8::from(int(&o["controller"]) == seat);
    f[1] = i8::from(int(&o["owner"]) == seat);
    let zone = match o["zone"].as_str().unwrap_or("") {
        "hand" if !extra => 2,
        "battlefield" => 3,
        "graveyard" => 4,
        "exile" => 5,
        "stack" => 6,
        _ => 7,
    };
    f[zone] = 1;
    f[8] = clamp8(int(&o["power"]));
    f[9] = clamp8(int(&o["toughness"]));
    f[10] = clamp8(int(&o["damage"]));
    if !o["loyalty"].is_null() {
        f[11] = 1;
        f[12] = clamp8(int(&o["loyalty"]));
    }
    f[13] = i8::from(flag(&o["tapped"]));
    f[14] = i8::from(flag(&o["summoning_sick"]));
    f[15] = clamp8(int(&o["plus_counters"]));
    f[16] = clamp8(int(&o["minus_counters"]));
    let counters = &o["counters"];
    f[72] = clamp8(int(&counters["charge"]));
    f[73] = clamp8(int(&counters["promotion"]));
    f[74] = clamp8(int(&counters["peace"]));
    f[75] = clamp8(int(&counters["indestructible"]));
    if !o["board_age"].is_null() {
        f[17] = 1;
        f[18] = clamp8(int(&o["board_age"]).min(5));
    }
    let attack = o["attack_state"].as_str().unwrap_or("none");
    f[19] = i8::from(attack != "none");
    f[20] = i8::from(attack == "blocked");
    f[21] = i8::from(!o["attack_defender"].is_null());
    f[22] = i8::from(!o["blocking"].is_null());
    f[23] = i8::from(!o["attached_to"].is_null());
    f[24] = clamp8(int(&o["mana_value"]));
    f[25] = i8::from(flag(&o["is_creature"]));
    f[26] = i8::from(flag(&o["is_land"]));
    f[27] = i8::from(len(&o["ward"]) > 0);
    f[28] = i8::from(flag(&o["prepared"]));
    f[29] = i8::from(!o["token_index"].is_null());
    let keywords = int(&o["keywords"]) as u64;
    for bit in 0..32 {
        f[30 + bit] = ((keywords >> bit) & 1) as i8;
    }
    f[71] = i8::from(id(&o["id"]).is_some_and(|i| subjects.contains(&i)));
    enc.obj_vocab
        .push(vocab_object(vocab, &o["grp_id"], &o["token_index"]));
    enc.obj_group.push(group_of(o, seat, extra));
    enc.obj_feat.extend_from_slice(&f);
}

/// Encode one decision from its protocol JSON: `observation` is the
/// decision's observation, `question` its question and `actions` its offered
/// actions (each `{"id","action",..}` or a bare action object).
pub fn encode(vocab: &Vocab, observation: &Value, question: &Value, actions: &[Value]) -> Encoded {
    let base = observation;
    let seat = int(&base["seat"]);
    let (question_kind, subjects) = question_parts(question);
    let mut enc = Encoded::default();
    let mut rows = Rows {
        by_object: HashMap::new(),
        by_stack: HashMap::new(),
    };
    let mut controller: HashMap<u64, i64> = HashMap::new();

    for (key, extra) in [
        ("hand", false),
        ("board", false),
        ("revealed", true),
        ("decision_objects", true),
    ] {
        for o in list(&base[key]) {
            let Some(object_id) = id(&o["id"]) else {
                continue;
            };
            if rows.by_object.contains_key(&object_id) {
                continue;
            }
            rows.by_object.insert(object_id, enc.n_obj() as i32);
            controller.insert(object_id, int(&o["controller"]));
            push_object(&mut enc, vocab, o, seat, extra, &subjects);
        }
    }

    let stack = list(&base["stack"]);
    let depth = stack.len();
    for (position, item) in stack.iter().enumerate() {
        let row = enc.n_obj() as i32;
        if let Some(stack_id) = id(&item["stack_item_id"]) {
            rows.by_stack.insert(stack_id, row);
        }
        let source = id(&item["source"]);
        if let Some(source) = source {
            rows.by_object.entry(source).or_insert(row);
        }
        let mut f = [0i8; F_OBJ];
        f[0] = i8::from(int(&item["controller"]) == seat);
        f[1] = f[0];
        f[6] = 1;
        f[29] = i8::from(!item["token_index"].is_null());
        match item["kind"].as_str().unwrap_or("") {
            "Spell" => f[62] = 1,
            "Activated" => f[63] = 1,
            _ => f[64] = 1,
        }
        let n_targets = len(&item["target_objects"])
            + len(&item["target_stack_items"])
            + len(&item["target_seats"]);
        f[65] = clamp8(n_targets as i64);
        for target in list(&item["target_objects"]) {
            match id(target).and_then(|t| controller.get(&t)) {
                Some(owner) if *owner == seat => f[66] = 1,
                Some(_) => f[67] = 1,
                None => {}
            }
        }
        for target in list(&item["target_seats"]) {
            if int(target) == seat {
                f[68] = 1;
            } else {
                f[69] = 1;
            }
        }
        f[70] = clamp8((depth - 1 - position) as i64);
        f[71] = i8::from(source.is_some_and(|s| subjects.contains(&s)));
        enc.obj_vocab
            .push(vocab_object(vocab, &item["grp_id"], &item["token_index"]));
        enc.obj_group.push(3);
        enc.obj_feat.extend_from_slice(&f);
    }

    let mut g = [0i16; F_GLOBAL];
    g[0] = clamp16(int(&base["turn"]));
    g[1 + step_index(base["step"].as_str().unwrap_or(""))] = 1;
    g[14] = i16::from(int(&base["active"]) == seat);
    g[15] = i16::from(int(&base["on_play"]) == seat);
    summary(&mut g[16..23], &base["you"]);
    summary(&mut g[23..30], &base["opponent"]);
    g[30 + question_kind] = 1;
    match question["kind"].as_str().unwrap_or("") {
        "priority" => g[54 + window_index(question["window"].as_str().unwrap_or(""))] = 1,
        "mulligan" => g[62] = int(&question["taken"]) as i16,
        "bottom" => g[62] = int(&question["count"]) as i16,
        "assign_combat_damage" => g[65] = clamp16(int(&question["remaining"])),
        _ => {}
    }
    g[63] = clamp16(actions.len() as i64);
    g[64] = clamp16(depth as i64);
    enc.global.extend_from_slice(&g);

    for entry in actions {
        let action = if entry.get("action").is_some_and(Value::is_object) {
            &entry["action"]
        } else {
            entry
        };
        encode_action(&mut enc, vocab, &rows, seat, action);
    }
    enc
}

struct ActionRow {
    kind: u8,
    card: i32,
    refs: Vec<(i32, u8)>,
    args: [i16; F_ARG],
}

impl ActionRow {
    fn source(&mut self, row: i32) {
        self.refs.push((row, ROLE_SOURCE));
    }
    fn target(&mut self, row: i32) {
        self.refs.push((row, ROLE_TARGET));
    }
}

/// `mode` is `null`, an index, or `{"subset": bits}`.
fn mode_args(args: &mut [i16; F_ARG], mode: &Value) {
    if let Some(index) = mode.as_u64() {
        args[3] = 1;
        args[4] = index as i16;
    } else if let Some(bits) = mode.get("subset").and_then(Value::as_u64) {
        args[3] = 1;
        args[4] = bits.count_ones() as i16;
    }
}

/// Targets are `"none"`, `{"object":id}`, `{"stack_item":id}` or `{"player":seat}`.
fn target_args(row: &mut ActionRow, rows: &Rows, seat: i64, targets: &Value) {
    let mut count = 0;
    for target in list(targets) {
        if let Some(object) = target.get("object") {
            row.target(rows.object(object));
        } else if let Some(item) = target.get("stack_item") {
            row.target(rows.stack(item));
        } else if let Some(player) = target.get("player") {
            if int(player) == seat {
                row.args[0] = 1;
            } else {
                row.args[1] = 1;
            }
        } else {
            continue;
        }
        count += 1;
    }
    row.args[2] = count;
}

fn index_of(table: &[&str], name: &Value) -> i16 {
    name.as_str()
        .and_then(|n| table.iter().position(|t| *t == n))
        .map_or(-1, |i| i as i16)
}

#[allow(clippy::too_many_lines)]
fn encode_action(enc: &mut Encoded, vocab: &Vocab, rows: &Rows, seat: i64, a: &Value) {
    let mut r = ActionRow {
        kind: 0,
        card: 0,
        refs: Vec::new(),
        args: [0; F_ARG],
    };
    let obj = |key: &str| rows.object(&a[key]);
    let spell_args = |r: &mut ActionRow| {
        target_args(r, rows, seat, &a["targets"]);
        mode_args(&mut r.args, &a["mode"]);
        r.args[5] = int(&a["x"]) as i16;
        r.args[7] = len(&a["payment"]) as i16;
    };
    match a["action"].as_str().unwrap_or("") {
        "activate_mana_grant" => {
            r.kind = 0;
            r.source(obj("source"));
            r.target(obj("grantor"));
            r.args[15] = int(&a["ability"]) as i16;
        }
        "choose_untap" => {
            r.kind = 1;
            r.source(obj("object"));
            r.args[12] = int(&a["untap"]) as i16;
        }
        "choose_entry_attack_defender" => {
            r.kind = 2;
            let defender = &a["defender"];
            if defender["kind"] == "player" {
                r.args[16] = 1;
            } else {
                r.target(rows.object(&defender["id"]));
            }
        }
        "keep" => r.kind = 3,
        "mulligan" => r.kind = 4,
        "put_on_bottom" => {
            r.kind = 5;
            for card in list(&a["cards"]) {
                r.source(rows.object(card));
            }
            r.args[14] = len(&a["cards"]) as i16;
        }
        "play_land" => {
            r.kind = 6;
            r.source(obj("card"));
        }
        "cast" => {
            r.kind = 7;
            r.source(obj("card"));
            spell_args(&mut r);
            r.args[6] = int(&a["kicked"]) as i16;
            r.args[8] = i16::from(!a["additional_cost_choice"].is_null());
            r.args[9] = i16::from(!a["gift"].is_null());
            r.args[10] = i16::from(a["origin"] != "hand");
            r.args[11] = i16::from(a["face"] != "own");
            r.args[17] = int(&a["replicate_paid"]) as i16;
            r.args[18] = i16::from(!a["beam_up_grant"].is_null());
        }
        "activate" => {
            r.kind = 8;
            r.source(obj("source"));
            spell_args(&mut r);
            r.args[12] = int(&a["equip_alt"]) as i16;
            r.args[15] = int(&a["ability"]) as i16;
        }
        "activate_granted" => {
            r.kind = 9;
            r.source(obj("source"));
            spell_args(&mut r);
            r.args[15] = int(&a["granted"]) as i16;
        }
        "activate_paying_life" => {
            r.kind = 10;
            r.source(obj("source"));
            spell_args(&mut r);
            r.args[13] = list(&a["life"]).iter().map(|l| int(l) as i16).sum();
            r.args[15] = int(&a["ability"]) as i16;
        }
        "choose_trigger_targets" => {
            r.kind = 11;
            target_args(&mut r, rows, seat, &a["targets"]);
            mode_args(&mut r.args, &a["mode"]);
            r.args[19] = len(&a["damage_split"]) as i16;
        }
        "add_attacker" => {
            r.kind = 12;
            r.source(obj("creature"));
            if a["defender"].is_null() {
                r.args[16] = 1;
            } else {
                r.target(obj("defender"));
            }
        }
        "done_attacking" => r.kind = 13,
        "choose_attack_subset" => {
            r.kind = 14;
            for creature in list(&a["attackers"]) {
                r.source(rows.object(creature));
            }
            r.args[14] = len(&a["attackers"]) as i16;
        }
        "add_block" => {
            r.kind = 15;
            r.source(obj("blocker"));
            r.target(obj("attacker"));
        }
        "done_blocking" => r.kind = 16,
        "pick" => {
            r.kind = 17;
            r.source(obj("card"));
        }
        "remove_counter" => {
            r.kind = 18;
            r.args[19] = index_of(&COUNTER_KINDS, &a["kind"]);
        }
        "choose_counter_kind" => {
            r.kind = 19;
            r.args[19] = index_of(&COUNTER_KINDS, &a["kind"]);
        }
        "assign_top" => {
            r.kind = 20;
            for card in list(&a["top"]) {
                r.source(rows.object(card));
            }
            for card in list(&a["other"]) {
                r.target(rows.object(card));
            }
            r.args[14] = len(&a["top"]) as i16;
        }
        "put_on_library" => {
            r.kind = 21;
            r.source(obj("card"));
            r.args[12] = match a["placement"].as_str() {
                Some("top") => 1,
                Some("second_from_top") => 2,
                _ => 0,
            };
        }
        "decline_take" => r.kind = 22,
        "decline_optional" => r.kind = 23,
        "behold_elf_from_hand" => {
            r.kind = 24;
            r.source(obj("card"));
        }
        "behold_elf_permanent" => {
            r.kind = 25;
            r.source(obj("permanent"));
        }
        "behold_jace_from_hand" => {
            r.kind = 26;
            r.source(obj("card"));
        }
        "behold_jace_permanent" => {
            r.kind = 27;
            r.source(obj("permanent"));
        }
        "pay_optional_cost" => r.kind = 28,
        "pay_optional_mana_with_life" => {
            r.kind = 28;
            r.args[13] = clamp16(int(&a["black_pips"]).saturating_mul(2));
            r.args[14] = a["x"].as_i64().map_or(-1, clamp16);
        }
        "pay_ward" => {
            r.kind = 29;
            r.args[7] = len(&a["payment"]) as i16;
        }
        "choose_stored_choice" | "choose_keyword" | "choose_clan" | "choose_card_type" => {
            r.kind = 30;
        }
        "choose_odd_or_even" => {
            r.kind = 31;
            r.args[12] = i16::from(a["parity"] == "odd");
        }
        "choose_entry_replacement" => {
            r.kind = 32;
            r.source(obj("source"));
            r.args[13] = int(&a["index"]) as i16;
        }
        "choose_counter_replacement" => {
            r.kind = 32;
            r.args[19] = 1;
            let effect = &a["effect"];
            r.args[14] = clamp16(int(&effect["add"]));
            r.args[15] = clamp16(int(&effect["multiplier"]));
            let identity = &effect["id"];
            if identity["kind"] == "static" {
                r.source(rows.object(&identity["source"]));
                r.args[16] = clamp16(int(&identity["ability"]));
                r.args[17] = clamp16(int(&identity["op"]));
            } else {
                r.args[12] = if identity["kind"] == "turn_own_creature_plus" {
                    2
                } else {
                    1
                };
                r.args[13] = clamp16(int(&identity["occurrence"]));
            }
        }
        "choose_damage_replacement" => {
            r.kind = 32;
            r.args[19] = 3;
            let effect = &a["effect"];
            let change = &effect["change"];
            r.args[12] = match change["kind"].as_str() {
                Some("double") => 1,
                Some("prevent") => 2,
                Some("spend_shield") => 3,
                Some("add") => {
                    r.args[14] = clamp16(int(&change["amount"]));
                    0
                }
                _ => 0,
            };
            let identity = &effect["id"];
            if identity["kind"] == "static" {
                r.source(rows.object(&identity["source"]));
                r.args[16] = clamp16(int(&identity["ability"]));
                r.args[17] = clamp16(int(&identity["op"]));
            }
        }
        "choose_life_gain_replacement" => {
            r.kind = 32;
            r.args[19] = 4;
            r.args[12] = i16::from(a["effect"] == "double");
        }
        "choose_mill_replacement" => {
            r.kind = 32;
            r.args[19] = 5;
            let change = &a["change"];
            if let Some(factor) = change["multiply"].as_i64() {
                r.args[12] = 1;
                r.args[13] = clamp16(factor);
            } else {
                r.args[13] = clamp16(int(&change["add"]));
            }
        }
        "choose_would_die_replacement" => {
            r.kind = 32;
            r.args[19] = 2;
            let effect = &a["effect"];
            if let Some(controller) = effect["follow_up_controller"].as_i64() {
                r.args[usize::from(controller != seat)] = 1;
            }
            let identity = &effect["id"];
            match identity["kind"].as_str() {
                Some("static") => {
                    r.source(rows.object(&identity["source"]));
                    r.args[16] = clamp16(int(&identity["ability"]));
                    r.args[17] = clamp16(int(&identity["op"]));
                }
                Some("marked_for_exile") => r.args[12] = 1,
                Some("finality") => r.args[12] = 2,
                Some("shield") => r.args[12] = 3,
                Some("prevent_damage") => r.args[12] = 4,
                Some("heal_instead_of_destroy") => r.args[12] = 5,
                _ => {}
            }
        }
        "choose_number" => {
            r.kind = 33;
            r.args[13] = int(&a["number"]) as i16;
        }
        "choose_card_name" => r.kind = 34,
        "browse_card_names" => r.kind = 35,
        "pick_card_from_outside" => {
            r.kind = 36;
            r.card = vocab.card(int(&a["card"]) as u32);
        }
        "play_land_from_outside" => {
            r.kind = 37;
            r.card = vocab.card(int(&a["card"]) as u32);
        }
        "choose_color" => {
            r.kind = 38;
            r.args[19] = index_of(&COLORS, &a["color"]);
        }
        "select_for_proliferate" => {
            r.kind = 39;
            r.source(obj("object"));
        }
        "choose_attachment_player" => {
            r.kind = 17;
            r.args[usize::from(int(&a["player"]) != seat)] = 1;
        }
        "select_player_for_proliferate" => {
            r.kind = 39;
            r.args[usize::from(int(&a["player"]) != seat)] = 1;
        }
        "done_selecting" => r.kind = 40,
        "search_and_fail" => r.kind = 41,
        "choose_pile" => {
            r.kind = 42;
            r.args[12] = int(&a["face_up"]) as i16;
        }
        "take_life_loss" => r.kind = 43,
        "pay_life" => {
            r.kind = 44;
            r.args[13] = int(&a["amount"]) as i16;
        }
        "assign_combat_damage" => {
            r.kind = 45;
            r.args[13] = clamp16(int(&a["amount"]));
        }
        // pass, choose_trigger_order (no trained slot), and any kind this
        // encoder predates.
        _ => r.kind = 46,
    }
    enc.act_kind.push(r.kind);
    enc.act_card.push(r.card);
    let mut refs = [-1i32; MAX_REFS];
    let mut roles = [0u8; MAX_REFS];
    for (slot, (row, role)) in r
        .refs
        .iter()
        .filter(|(row, _)| *row >= 0)
        .take(MAX_REFS)
        .enumerate()
    {
        refs[slot] = *row;
        roles[slot] = *role;
    }
    enc.act_refs.extend_from_slice(&refs);
    enc.act_role.extend_from_slice(&roles);
    enc.act_args.extend_from_slice(&r.args);
}
