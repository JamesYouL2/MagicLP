//! phase-rs GameState -> mlp-enc-v3 columns, for priority, attack and block
//! questions only. Column meanings follow MagicLP's encode.rs exactly; where
//! phase has no equivalent the column stays 0 (listed in GAPS below).
//!
//! GAPS (phase has the fact but this spike does not read it, or the
//! encodings do not line up):
//! - keyword bits 15-17, 19, 22, 24, 25 (can't block, can't be blocked, doesn't
//!   untap, can't attack, can't attack alone, attacks each combat, max one
//!   blocker) are static abilities in phase, not keywords: left 0.
//! - stack-item target columns 65-69: left 0.
//! - mulligans, face-down exile count, prepared, charge/promotion/peace/
//!   indestructible counters: left 0.
//! - Cast rows carry no targets/mode/X: phase picks those in follow-up prompts,
//!   which phase's AI answers.
//!
//! Only public information and the acting seat's own hand are read.

use std::collections::HashMap;

use engine::game::combat::AttackTarget;
use engine::game::game_object::GameObject;
use engine::types::actions::GameAction;
use engine::types::game_state::{GameState, StackEntryKind};
use engine::types::identifiers::ObjectId;
use engine::types::{CoreType, CounterType, Keyword, Phase, PlayerId, Zone};

use crate::consts::{Encoded, F_ARG, F_GLOBAL, F_OBJ, MAX_REFS, ROLE_SOURCE, ROLE_TARGET};

pub struct Vocab {
    pub size: usize,
    cards: HashMap<String, i32>,
    tokens: HashMap<String, i32>,
}

impl Vocab {
    pub fn load(path: &str) -> Vocab {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let map = |k: &str| -> HashMap<String, i32> {
            v[k].as_object()
                .unwrap()
                .iter()
                .map(|(n, i)| (n.clone(), i.as_i64().unwrap() as i32))
                .collect()
        };
        Vocab { size: v["size"].as_u64().unwrap() as usize, cards: map("cards"), tokens: map("tokens") }
    }

    pub fn of_name(&self, name: &str, token: bool) -> i32 {
        if token {
            let n = name.strip_suffix(" Token").or_else(|| name.strip_suffix(" token")).unwrap_or(name);
            return self.tokens.get(n).copied().unwrap_or(0);
        }
        if let Some(i) = self.cards.get(name) {
            return *i;
        }
        name.split(" // ").next().and_then(|f| self.cards.get(f)).copied().unwrap_or(0)
    }

    fn of(&self, o: &GameObject) -> i32 {
        if o.face_down {
            0
        } else {
            self.of_name(&o.name, o.is_token)
        }
    }
}

/// Pending (not yet submitted) combat choices, shown as committed state the
/// way DeckLogic's one-at-a-time declaration shows them.
#[derive(Default, Clone)]
pub struct Pending {
    pub attacks: Vec<(ObjectId, AttackTarget)>,
    pub blocks: Vec<(ObjectId, ObjectId)>,
}

/// One offered action in MagicLP terms.
pub enum Row {
    Pass,
    PlayLand(ObjectId),
    Cast(ObjectId),
    Activate(ObjectId, usize),
    /// Any other priority action (equip, crew, ...): an activation with no refs.
    OtherActivate(Option<ObjectId>),
    AddAttacker(ObjectId, AttackTarget),
    DoneAttacking,
    AddBlock(ObjectId, ObjectId),
    DoneBlocking,
}

impl Row {
    pub fn of_priority(a: &GameAction) -> Row {
        match a {
            GameAction::PassPriority => Row::Pass,
            GameAction::PlayLand { object_id, .. } => Row::PlayLand(*object_id),
            GameAction::CastSpell { object_id, .. } => Row::Cast(*object_id),
            GameAction::ActivateAbility { source_id, ability_index, .. } => Row::Activate(*source_id, *ability_index),
            _ => Row::OtherActivate(None),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Question {
    Priority,
    DeclareAttackers,
    DeclareBlockers,
}

fn clamp8(x: i64) -> i8 {
    x.clamp(-127, 127) as i8
}
fn clamp16(x: i64) -> i16 {
    x.clamp(-32_000, 32_000) as i16
}

fn keyword_bit(k: &Keyword) -> Option<usize> {
    Some(match k {
        Keyword::Flying => 0,
        Keyword::Reach => 1,
        Keyword::Menace => 2,
        Keyword::Deathtouch => 3,
        Keyword::Lifelink => 4,
        Keyword::Trample => 5,
        Keyword::Vigilance => 6,
        Keyword::FirstStrike => 7,
        Keyword::DoubleStrike => 8,
        Keyword::Defender => 9,
        Keyword::Haste => 10,
        Keyword::Flash => 11,
        Keyword::Ward(_) => 12,
        Keyword::Hexproof => 13,
        Keyword::Indestructible => 14,
        Keyword::Prowess => 20,
        Keyword::Convoke => 21,
        Keyword::Fear => 23,
        _ => {
            if format!("{k:?}").starts_with("Landwalk") {
                18
            } else {
                return None;
            }
        }
    })
}

fn step_index(p: Phase) -> usize {
    match p {
        Phase::Untap => 0,
        Phase::Upkeep => 1,
        Phase::Draw => 2,
        Phase::PreCombatMain => 3,
        Phase::BeginCombat => 4,
        Phase::DeclareAttackers => 5,
        Phase::DeclareBlockers => 6,
        Phase::CombatDamage => 8,
        Phase::EndCombat => 9,
        Phase::PostCombatMain => 10,
        Phase::End => 11,
        Phase::Cleanup => 12,
    }
}

/// DeckLogic's priority windows: 0 precombat main, 1 post-attack response,
/// 2 post-block response, 3 postcombat main, 4 end step, 5 stack response,
/// 6 first-strike damage, 7 trigger response. phase stops in more steps; the
/// extras read as the nearest window.
fn window_index(state: &GameState) -> usize {
    if let Some(top) = state.stack.back() {
        return match top.kind {
            StackEntryKind::TriggeredAbility { .. } => 7,
            _ => 5,
        };
    }
    match state.phase {
        Phase::Untap | Phase::Upkeep | Phase::Draw | Phase::PreCombatMain | Phase::BeginCombat => 0,
        Phase::DeclareAttackers => 1,
        Phase::DeclareBlockers | Phase::CombatDamage | Phase::EndCombat => 2,
        Phase::PostCombatMain => 3,
        Phase::End | Phase::Cleanup => 4,
    }
}

struct Rows {
    by_object: HashMap<ObjectId, i32>,
}
impl Rows {
    fn get(&self, id: ObjectId) -> i32 {
        self.by_object.get(&id).copied().unwrap_or(-1)
    }
}

struct Combat {
    attacking: HashMap<ObjectId, bool>, // value: attacks a permanent
    blocked: std::collections::HashSet<ObjectId>,
    blocking: std::collections::HashSet<ObjectId>,
}

fn combat_view(state: &GameState, pending: &Pending) -> Combat {
    let mut c = Combat { attacking: HashMap::new(), blocked: Default::default(), blocking: Default::default() };
    if let Some(cs) = &state.combat {
        for a in &cs.attackers {
            c.attacking.insert(a.object_id, !matches!(a.attack_target, AttackTarget::Player(_)));
            if a.blocked {
                c.blocked.insert(a.object_id);
            }
        }
        for (b, atts) in &cs.blocker_to_attacker {
            if !atts.is_empty() {
                c.blocking.insert(*b);
            }
        }
    }
    for (id, t) in &pending.attacks {
        c.attacking.insert(*id, !matches!(t, AttackTarget::Player(_)));
    }
    for (b, a) in &pending.blocks {
        c.blocking.insert(*b);
        c.blocked.insert(*a);
    }
    c
}

fn push_object(enc: &mut Encoded, vocab: &Vocab, state: &GameState, o: &GameObject, me: PlayerId, combat: &Combat) {
    let mut f = [0i8; F_OBJ];
    f[0] = i8::from(o.controller == me);
    f[1] = i8::from(o.owner == me);
    let zone = match o.zone {
        Zone::Hand => 2,
        Zone::Battlefield => 3,
        Zone::Graveyard => 4,
        Zone::Exile => 5,
        Zone::Stack => 6,
        _ => 7,
    };
    f[zone] = 1;
    f[8] = clamp8(i64::from(o.power.unwrap_or(0)));
    f[9] = clamp8(i64::from(o.toughness.unwrap_or(0)));
    f[10] = clamp8(i64::from(o.damage_marked));
    if let Some(l) = o.loyalty {
        f[11] = 1;
        f[12] = clamp8(i64::from(l));
    }
    let on_bf = o.zone == Zone::Battlefield;
    f[13] = i8::from(o.tapped);
    f[14] = i8::from(on_bf && o.summoning_sick);
    f[15] = clamp8(i64::from(o.counters.get(&CounterType::Plus1Plus1).copied().unwrap_or(0)));
    f[16] = clamp8(i64::from(o.counters.get(&CounterType::Minus1Minus1).copied().unwrap_or(0)));
    if on_bf {
        if let Some(t) = o.entered_battlefield_turn {
            f[17] = 1;
            f[18] = clamp8(i64::from(state.turn_number.saturating_sub(t).min(5)));
        }
    }
    if let Some(perm) = combat.attacking.get(&o.id) {
        f[19] = 1;
        f[21] = i8::from(*perm);
    }
    f[20] = i8::from(combat.blocked.contains(&o.id));
    f[22] = i8::from(combat.blocking.contains(&o.id));
    f[23] = i8::from(o.attached_to.is_some());
    f[24] = clamp8(i64::from(o.mana_cost.mana_value()));
    f[25] = i8::from(o.card_types.core_types.contains(&CoreType::Creature));
    f[26] = i8::from(o.card_types.core_types.contains(&CoreType::Land));
    f[29] = i8::from(o.is_token);
    for k in &o.keywords {
        if let Some(bit) = keyword_bit(k) {
            f[30 + bit] = 1;
            if bit == 12 {
                f[27] = 1;
            }
        }
    }
    enc.obj_vocab.push(vocab.of(o));
    let group = match o.zone {
        Zone::Battlefield => u8::from(o.controller != me),
        Zone::Hand => 2,
        Zone::Stack => 3,
        Zone::Graveyard => 4 + u8::from(o.owner != me),
        Zone::Exile => 6,
        _ => 7,
    };
    enc.obj_group.push(group);
    enc.obj_feat.extend_from_slice(&f);
}

fn summary(out: &mut [i16], state: &GameState, p: PlayerId) {
    let pl = &state.players[p.0 as usize];
    out[0] = clamp16(i64::from(pl.life));
    out[1] = clamp16(pl.hand.len() as i64);
    out[2] = clamp16(pl.library.len() as i64);
    out[3] = clamp16(pl.graveyard.len() as i64);
    out[4] = 0;
    out[5] = if state.active_player == p { i16::from(state.lands_played_this_turn) } else { 0 };
    out[6] = 0;
}

/// Encode one decision for seat `me`.
pub fn encode(vocab: &Vocab, state: &GameState, me: PlayerId, q: Question, rows_in: &[Row], pending: &Pending) -> Encoded {
    let opp = PlayerId(1 - me.0);
    let mut enc = Encoded::default();
    let mut rows = Rows { by_object: HashMap::new() };
    let combat = combat_view(state, pending);

    // My hand, then every public zone. Opponent's hand is never read.
    let mut ids: Vec<ObjectId> = state.players[me.0 as usize].hand.iter().copied().collect();
    ids.extend(state.battlefield.iter().copied());
    for p in [me, opp] {
        ids.extend(state.players[p.0 as usize].graveyard.iter().copied());
    }
    ids.extend(state.exile.iter().copied());
    for id in ids {
        if rows.by_object.contains_key(&id) {
            continue;
        }
        let Some(o) = state.objects.get(&id) else { continue };
        if o.zone == Zone::Exile && o.face_down && o.owner != me {
            continue;
        }
        rows.by_object.insert(id, enc.n_obj() as i32);
        push_object(&mut enc, vocab, state, o, me, &combat);
    }

    // Stack items; `state.stack` is bottom first, the back is the top.
    let depth = state.stack.len();
    for (position, item) in state.stack.iter().enumerate() {
        let row = enc.n_obj() as i32;
        rows.by_object.insert(item.id, row);
        rows.by_object.entry(item.source_id).or_insert(row);
        let mut f = [0i8; F_OBJ];
        f[0] = i8::from(item.controller == me);
        f[1] = f[0];
        f[6] = 1;
        let src = state.objects.get(&item.source_id).or_else(|| state.objects.get(&item.id));
        f[29] = i8::from(src.is_some_and(|o| o.is_token));
        match item.kind {
            StackEntryKind::Spell { .. } => f[62] = 1,
            StackEntryKind::ActivatedAbility { .. } => f[63] = 1,
            StackEntryKind::TriggeredAbility { .. } => f[64] = 1,
            #[allow(unreachable_patterns)]
            _ => f[63] = 1,
        }
        f[70] = clamp8((depth - 1 - position) as i64);
        enc.obj_vocab.push(src.map(|o| vocab.of(o)).unwrap_or(0));
        enc.obj_group.push(3);
        enc.obj_feat.extend_from_slice(&f);
    }

    let mut g = [0i16; F_GLOBAL];
    g[0] = clamp16(i64::from(state.turn_number));
    g[1 + step_index(state.phase)] = 1;
    g[14] = i16::from(state.active_player == me);
    // Odd turns belong to the player who went first.
    let first = if state.turn_number % 2 == 1 { state.active_player } else { PlayerId(1 - state.active_player.0) };
    g[15] = i16::from(first == me);
    summary(&mut g[16..23], state, me);
    summary(&mut g[23..30], state, opp);
    let qk = match q {
        Question::Priority => 4,
        Question::DeclareAttackers => 5,
        Question::DeclareBlockers => 7,
    };
    g[30 + qk] = 1;
    if let Question::Priority = q {
        g[54 + window_index(state)] = 1;
    }
    g[63] = clamp16(rows_in.len() as i64);
    g[64] = clamp16(state.stack.len() as i64);
    enc.global.extend_from_slice(&g);

    for r in rows_in {
        let mut kind = 0u8;
        let mut refs: Vec<(i32, u8)> = Vec::new();
        let mut args = [0i16; F_ARG];
        match r {
            Row::Pass => kind = 46,
            Row::PlayLand(id) => {
                kind = 6;
                refs.push((rows.get(*id), ROLE_SOURCE));
            }
            Row::Cast(id) => {
                kind = 7;
                refs.push((rows.get(*id), ROLE_SOURCE));
            }
            Row::Activate(id, ability) => {
                kind = 8;
                refs.push((rows.get(*id), ROLE_SOURCE));
                args[15] = clamp16(*ability as i64);
            }
            Row::OtherActivate(id) => {
                kind = 8;
                if let Some(id) = id {
                    refs.push((rows.get(*id), ROLE_SOURCE));
                }
            }
            Row::AddAttacker(id, t) => {
                kind = 12;
                refs.push((rows.get(*id), ROLE_SOURCE));
                match t {
                    AttackTarget::Player(_) => args[16] = 1,
                    AttackTarget::Planeswalker(p) | AttackTarget::Battle(p) => refs.push((rows.get(*p), ROLE_TARGET)),
                }
            }
            Row::DoneAttacking => kind = 13,
            Row::AddBlock(b, a) => {
                kind = 15;
                refs.push((rows.get(*b), ROLE_SOURCE));
                refs.push((rows.get(*a), ROLE_TARGET));
            }
            Row::DoneBlocking => kind = 16,
        }
        enc.act_kind.push(kind);
        enc.act_card.push(0);
        let mut rr = [-1i32; MAX_REFS];
        let mut roles = [0u8; MAX_REFS];
        for (slot, (row, role)) in refs.iter().filter(|(row, _)| *row >= 0).take(MAX_REFS).enumerate() {
            rr[slot] = *row;
            roles[slot] = *role;
        }
        enc.act_refs.extend_from_slice(&rr);
        enc.act_role.extend_from_slice(&roles);
        enc.act_args.extend_from_slice(&args);
    }
    enc
}
