//! `mlp-enc-v3`: one seat's `ActorView` and the offered `ActionSet` as small
//! integers. Every column is a raw integer; the network multiplies it by the
//! column's fixed scale (`OBJ_SCALE`, `GLOBAL_SCALE`, `ARG_SCALE`), so Rust and
//! Python feed the first layer bit-identical inputs.
//!
//! Only the seat's own view is read: `ActorView` is `SeatView` (which cannot
//! carry hidden zones) plus the objects a committed decision names.

use decklogic_sim::action::{
    Action, ActionSet, AttackDefender, CastFace, CastOrigin, LibraryPlacement, Question, Target,
    Window,
};
use decklogic_sim::cards::def::{Mode, Parity};
use decklogic_sim::cards::pack::SimPack;
use decklogic_sim::event::Step;
use decklogic_sim::ids::{InstanceId, Seat, StackItemId, ZoneKind};
use decklogic_sim::object::AttackState;
use decklogic_sim::view::{ActorView, SeatSummary, StackKindView, VisibleObject};
use std::collections::HashMap;

/// v3 appends four public counter columns (SIM-313) and reads the corrected current
/// `is_creature` (SIM-312), so a learner can see station progress. The object width
/// moves; v2 weights and shards are refused, never reshaped.
/// v2 adds semantic counter-replacement action features; tensor dimensions stay fixed.
/// v1 weights remain shape-loadable, but are not qualified for these new features.
pub const ENCODING: &str = "mlp-enc-v3";
pub const F_OBJ: usize = 76;
pub const F_GLOBAL: usize = 66;
pub const F_ARG: usize = 20;
pub const N_GROUPS: usize = 8;
pub const N_KINDS: usize = 47;
pub const N_QUESTIONS: usize = 24;
pub const MAX_REFS: usize = 6;
pub const ROLE_SOURCE: u8 = 0;
pub const ROLE_TARGET: u8 = 1;

const T: f32 = 1.0 / 3.0;
const F: f32 = 0.2;

/// Per object column scale. Columns: 0 mine, 1 owned, 2-7 zone (hand,
/// battlefield, graveyard, exile, stack, other/revealed), 8 power,
/// 9 toughness, 10 damage, 11 has loyalty, 12 loyalty, 13 tapped,
/// 14 summoning sick, 15 +1/+1, 16 -1/-1, 17 has board age, 18 age (cap 5),
/// 19 attacking, 20 blocked, 21 attacks a permanent, 22 blocking, 23 attached,
/// 24 mana value, 25 creature, 26 land, 27 ward, 28 prepared, 29 token,
/// 30-61 keyword bits, 62-64 stack kind (spell, activated, triggered),
/// 65 target count, 66 targets my object, 67 targets an opponent's object,
/// 68 targets me, 69 targets the opponent, 70 depth from the stack top,
/// 71 named by the question, 72 charge, 73 promotion, 74 peace, 75 indestructible.
pub const OBJ_SCALE: [f32; F_OBJ] = {
    let mut s = [1.0; F_OBJ];
    s[8] = F;
    s[9] = F;
    s[10] = F;
    s[12] = F;
    s[15] = T;
    s[16] = T;
    s[18] = F;
    s[24] = F;
    s[65] = T;
    s[70] = F;
    s[72] = F;
    s[73] = T;
    s[74] = T;
    s[75] = T;
    s
};

/// Globals: 0 turn, 1-13 step, 14 my turn, 15 I was on the play, 16-22 my
/// summary (life, hand, library, graveyard, mulligans, lands played, face-down
/// exile), 23-29 the opponent's, 30-53 question kind, 54-61 priority window,
/// 62 mulligans taken or cards to bottom, 63 offered actions, 64 stack size,
/// 65 combat damage left to assign.
pub const GLOBAL_SCALE: [f32; F_GLOBAL] = {
    let mut s = [1.0; F_GLOBAL];
    s[0] = 0.1;
    let summary = [0.05, 1.0 / 7.0, 1.0 / 40.0, 0.05, T, 0.1, F];
    let mut i = 0;
    while i < 7 {
        s[16 + i] = summary[i];
        s[23 + i] = summary[i];
        i += 1;
    }
    s[62] = T;
    s[63] = 1.0 / 16.0;
    s[64] = F;
    s[65] = 0.1;
    s
};

/// Action arguments: 0 targets me, 1 targets the opponent, 2 target count,
/// 3 has a mode, 4 mode index (or subset size), 5 X, 6 kicked, 7 payment size,
/// 8 additional cost chosen, 9 gift, 10 cast from outside the hand,
/// 11 second face, 12 the action's yes/no flag, 13 amount, 14 cards named,
/// 15 ability index, 16 attacks a player, 17 replicate copies, 18 granted cast,
/// 19 counter kind or colour.
pub const ARG_SCALE: [f32; F_ARG] = {
    let mut s = [1.0; F_ARG];
    s[2] = T;
    s[4] = 0.25;
    s[5] = F;
    s[7] = F;
    s[13] = F;
    s[14] = F;
    s[15] = 0.25;
    s[17] = T;
    s[19] = 0.125;
    s
};

/// Card identity: 0 is "none", then the pack's cards by grp id, then its
/// tokens by declared index.
pub struct Vocab {
    cards: HashMap<u32, i32>,
    n_cards: i32,
    pub size: usize,
    /// Each basic land printing's basic, 0..`n_basics` (the pack's order). The net
    /// sees every basic as id 0; E34's belief tells them apart.
    basics: HashMap<u32, i32>,
    pub n_basics: usize,
}

impl Vocab {
    pub fn of(pack: &SimPack) -> Vocab {
        let mut ids: Vec<u32> = pack.cards.iter().map(|card| card.grp_id.0).collect();
        ids.sort_unstable();
        ids.dedup();
        let cards: HashMap<u32, i32> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i as i32 + 1))
            .collect();
        let n_cards = ids.len() as i32;
        let basics: HashMap<u32, i32> = pack
            .basic_lands
            .iter()
            .enumerate()
            .flat_map(|(k, land)| land.grp_ids.iter().map(move |g| (g.0, k as i32)))
            .collect();
        Vocab {
            cards,
            n_cards,
            size: 1 + ids.len() + pack.tokens.len(),
            basics,
            n_basics: pack.basic_lands.len(),
        }
    }

    /// E34's belief ids: the net's id for a card it knows, `size + k` for basic
    /// land `k`, and 0 otherwise. `size + n_basics` ids in all.
    pub fn belief_id(&self, grp: u32) -> i32 {
        match (self.card(grp), self.basics.get(&grp)) {
            (0, Some(k)) => self.size as i32 + k,
            (id, _) => id,
        }
    }

    pub fn belief_size(&self) -> usize {
        self.size + self.n_basics
    }

    pub fn card(&self, grp: u32) -> i32 {
        self.cards.get(&grp).copied().unwrap_or(0)
    }

    fn object(&self, grp: u32, token: Option<u16>) -> i32 {
        match token {
            Some(index) => 1 + self.n_cards + i32::from(index),
            None => self.card(grp),
        }
    }
}

/// One encoded decision. Objects and actions are row-major.
#[derive(Default)]
pub struct Encoded {
    pub obj_vocab: Vec<i32>,
    pub obj_group: Vec<u8>,
    pub obj_feat: Vec<i8>,
    pub global: Vec<i16>,
    pub act_kind: Vec<u8>,
    pub act_card: Vec<i32>,
    pub act_refs: Vec<i32>,
    pub act_role: Vec<u8>,
    pub act_args: Vec<i16>,
}

impl Encoded {
    pub fn n_obj(&self) -> usize {
        self.obj_vocab.len()
    }
    pub fn n_act(&self) -> usize {
        self.act_kind.len()
    }
}

fn clamp8(x: i64) -> i8 {
    x.clamp(-127, 127) as i8
}

fn clamp16(x: i64) -> i16 {
    x.clamp(-32_000, 32_000) as i16
}

fn step_index(step: Step) -> usize {
    match step {
        Step::Untap => 0,
        Step::Upkeep => 1,
        Step::Draw => 2,
        Step::PrecombatMain => 3,
        Step::BeginCombat => 4,
        Step::DeclareAttackers => 5,
        Step::DeclareBlockers => 6,
        Step::FirstStrikeDamage => 7,
        Step::CombatDamage => 8,
        Step::EndCombat => 9,
        Step::PostcombatMain => 10,
        Step::EndStep => 11,
        Step::Cleanup => 12,
    }
}

fn window_index(window: Window) -> usize {
    match window {
        Window::PrecombatMain => 0,
        Window::PostAttackResponse => 1,
        Window::PostBlockResponse => 2,
        Window::PostcombatMain => 3,
        Window::EndStep => 4,
        Window::StackResponse => 5,
        Window::FirstStrikeDamage => 6,
        Window::TriggerResponse => 7,
        // BOT-176: sim-engine-v204 added these windows after this encoder's shape was trained.
        // The trained shape has no slot for them, so they read as the nearest main-phase window
        // until the net is retrained on the current rules.
        Window::Upkeep | Window::Draw => 0,
    }
}

/// The question's kind and the objects it names.
fn question_parts(question: &Question) -> (usize, Vec<InstanceId>) {
    match question {
        Question::Untap { object, .. } => (0, vec![*object]),
        Question::EntryAttackDefender { card, .. } => (1, vec![*card]),
        Question::Mulligan { .. } => (2, vec![]),
        Question::Bottom { .. } => (3, vec![]),
        Question::Priority { .. } => (4, vec![]),
        Question::DeclareAttackers { .. } => (5, vec![]),
        Question::AttackTax { .. } => (6, vec![]),
        Question::DeclareBlockers { .. } => (7, vec![]),
        Question::Pick { context, .. } => (8, context.iter().copied().collect()),
        Question::AssignCombatDamage {
            attacker, blocker, ..
        } => (9, vec![*attacker, *blocker]),
        Question::AssignTop { revealed, .. } => (10, revealed.clone()),
        Question::LibraryPlacement { card, .. } => (11, vec![*card]),
        Question::ChoosePile { .. } => (12, vec![]),
        Question::BeholdElf { .. } => (13, vec![]),
        Question::BeholdJace { .. } => (14, vec![]),
        Question::TriggerTargets { source, .. } => (15, vec![*source]),
        Question::StoredChoice { source, .. } => (16, vec![*source]),
        // The frozen v3 tensor has no dedicated resolution-keyword slot.
        // Reuse its named-choice family, retaining both public objects.
        Question::KeywordChoice { source, card, .. } => (16, vec![*source, *card]),
        Question::PickOnePerCardType { source, .. } => (17, vec![*source]),
        Question::CastCardCopies { source, .. } => (18, vec![*source]),
        Question::CastProducedWithinBudget { source, .. } => (19, vec![*source]),
        Question::RemoveCounters { target, .. } => (20, vec![*target]),
        Question::ChooseCounterKind { target, .. } => (21, vec![*target]),
        // Existing counter-question family; keep the frozen tensor dimensions.
        Question::CounterReplacement { target, .. } => (21, vec![*target]),
        Question::ManaActivationReversal { source, .. } => (21, vec![*source]),
        Question::DamageReplacement { source, target, .. } => {
            let mut subjects = source.iter().copied().collect::<Vec<_>>();
            if let Target::Object(object) = target {
                subjects.push(*object);
            }
            (21, subjects)
        }
        Question::LifeGainReplacement { .. } | Question::TurnSkipReplacement { .. } => (21, vec![]),
        Question::RevealFromOutsideTheGame { source, .. } => (22, vec![*source]),
        Question::ChooseRevealedFromOutsideTheGame { source, .. } => (23, vec![*source]),
        // BOT-176: no trained slot yet; read as the trigger question it belongs with.
        Question::TriggerOrder { .. } => (15, vec![]),
    }
}

fn summary(out: &mut [i16], s: &SeatSummary) {
    out[0] = clamp16(i64::from(s.life));
    out[1] = clamp16(s.hand_count as i64);
    out[2] = clamp16(s.library_count as i64);
    out[3] = clamp16(s.graveyard_count as i64);
    out[4] = i16::from(s.mulligans);
    out[5] = clamp16(i64::from(s.lands_played));
    out[6] = clamp16(s.face_down_exile_count as i64);
}

struct Rows {
    by_object: HashMap<InstanceId, i32>,
    by_stack: HashMap<StackItemId, i32>,
}

impl Rows {
    fn object(&self, id: InstanceId) -> i32 {
        self.by_object.get(&id).copied().unwrap_or(-1)
    }
    fn stack(&self, id: StackItemId) -> i32 {
        self.by_stack.get(&id).copied().unwrap_or(-1)
    }
}

fn group_of(object: &VisibleObject, seat: Seat, extra: bool) -> u8 {
    match object.zone {
        ZoneKind::Battlefield => {
            if object.controller == seat {
                0
            } else {
                1
            }
        }
        ZoneKind::Hand if !extra => 2,
        ZoneKind::Stack => 3,
        ZoneKind::Graveyard => {
            if object.owner == seat {
                4
            } else {
                5
            }
        }
        ZoneKind::Exile => 6,
        _ => 7,
    }
}

fn push_object(
    enc: &mut Encoded,
    vocab: &Vocab,
    object: &VisibleObject,
    seat: Seat,
    extra: bool,
    subjects: &[InstanceId],
) {
    let mut f = [0i8; F_OBJ];
    f[0] = i8::from(object.controller == seat);
    f[1] = i8::from(object.owner == seat);
    let zone = match object.zone {
        ZoneKind::Hand if !extra => 2,
        ZoneKind::Battlefield => 3,
        ZoneKind::Graveyard => 4,
        ZoneKind::Exile => 5,
        ZoneKind::Stack => 6,
        _ => 7,
    };
    f[zone] = 1;
    f[8] = clamp8(i64::from(object.power));
    f[9] = clamp8(i64::from(object.toughness));
    f[10] = clamp8(i64::from(object.damage));
    if let Some(loyalty) = object.loyalty {
        f[11] = 1;
        f[12] = clamp8(i64::from(loyalty));
    }
    f[13] = i8::from(object.tapped);
    f[14] = i8::from(object.summoning_sick);
    f[15] = clamp8(i64::from(object.plus_counters));
    f[16] = clamp8(i64::from(object.minus_counters));
    f[72] = clamp8(i64::from(object.charge_counters));
    f[73] = clamp8(i64::from(object.promotion_counters));
    f[74] = clamp8(i64::from(object.peace_counters));
    f[75] = clamp8(i64::from(object.indestructible_counters));
    if let Some(age) = object.board_age {
        f[17] = 1;
        f[18] = clamp8(i64::from(age.min(5)));
    }
    f[19] = i8::from(object.attack_state != AttackState::None);
    f[20] = i8::from(object.attack_state == AttackState::Blocked);
    f[21] = i8::from(object.attack_defender.is_some());
    f[22] = i8::from(object.blocking.is_some());
    f[23] = i8::from(object.attached_to.is_some());
    f[24] = clamp8(i64::from(object.mana_value));
    f[25] = i8::from(object.is_creature);
    f[26] = i8::from(object.is_land);
    f[27] = i8::from(!object.ward.is_empty());
    f[28] = i8::from(object.prepared);
    f[29] = i8::from(object.token_index.is_some());
    for bit in 0..32 {
        f[30 + bit] = ((object.keywords.0 >> bit) & 1) as i8;
    }
    f[71] = i8::from(subjects.contains(&object.id));
    enc.obj_vocab
        .push(vocab.object(object.grp_id.0, object.token_index));
    enc.obj_group.push(group_of(object, seat, extra));
    enc.obj_feat.extend_from_slice(&f);
}

/// Encode one decision. Returns the encoding; `rows` maps ids to object rows.
pub fn encode(vocab: &Vocab, view: &ActorView, actions: &ActionSet) -> Encoded {
    let base = &view.base;
    let seat = base.seat;
    let (question_kind, subjects) = question_parts(&actions.question);
    let mut enc = Encoded::default();
    let mut rows = Rows {
        by_object: HashMap::new(),
        by_stack: HashMap::new(),
    };
    let mut controller: HashMap<InstanceId, Seat> = HashMap::new();

    for (list, extra) in [
        (&base.hand, false),
        (&base.board, false),
        (&base.revealed, true),
        (&view.decision_objects, true),
    ] {
        for object in list {
            if rows.by_object.contains_key(&object.id) {
                continue;
            }
            rows.by_object.insert(object.id, enc.n_obj() as i32);
            controller.insert(object.id, object.controller);
            push_object(&mut enc, vocab, object, seat, extra, &subjects);
        }
    }

    // Stack items, top first. A spell's card may already be a row (a
    // decision object); the stack row is the item, the card row the card.
    let depth = base.stack.len();
    for (position, item) in base.stack.iter().enumerate() {
        let row = enc.n_obj() as i32;
        if let Some(id) = item.id {
            rows.by_stack.insert(id, row);
        }
        rows.by_object.entry(item.source).or_insert(row);
        let mut f = [0i8; F_OBJ];
        f[0] = i8::from(item.controller == seat);
        f[1] = f[0];
        f[6] = 1;
        f[29] = i8::from(item.token_index.is_some());
        match item.kind {
            StackKindView::Spell => f[62] = 1,
            StackKindView::Activated => f[63] = 1,
            StackKindView::Triggered => f[64] = 1,
        }
        let n_targets =
            item.target_objects.len() + item.target_stack_items.len() + item.target_seats.len();
        f[65] = clamp8(n_targets as i64);
        for target in &item.target_objects {
            match controller.get(target) {
                Some(owner) if *owner == seat => f[66] = 1,
                Some(_) => f[67] = 1,
                None => {}
            }
        }
        for target in &item.target_seats {
            if *target == seat {
                f[68] = 1;
            } else {
                f[69] = 1;
            }
        }
        // `base.stack` is bottom first; depth 0 is the top.
        f[70] = clamp8((depth - 1 - position) as i64);
        f[71] = i8::from(subjects.contains(&item.source));
        enc.obj_vocab
            .push(vocab.object(item.grp_id.0, item.token_index));
        enc.obj_group.push(3);
        enc.obj_feat.extend_from_slice(&f);
    }

    let mut g = [0i16; F_GLOBAL];
    g[0] = clamp16(i64::from(base.turn));
    g[1 + step_index(base.step)] = 1;
    g[14] = i16::from(base.active == seat);
    g[15] = i16::from(base.on_play == seat);
    summary(&mut g[16..23], &base.you);
    summary(&mut g[23..30], &base.opponent);
    g[30 + question_kind] = 1;
    match &actions.question {
        Question::Priority { window, .. } => g[54 + window_index(*window)] = 1,
        Question::Mulligan { taken, .. } => g[62] = i16::from(*taken),
        Question::Bottom { count, .. } => g[62] = i16::from(*count),
        Question::AssignCombatDamage { remaining, .. } => g[65] = clamp16(i64::from(*remaining)),
        _ => {}
    }
    g[63] = clamp16(actions.actions.len() as i64);
    g[64] = clamp16(base.stack.len() as i64);
    enc.global.extend_from_slice(&g);

    for action in &actions.actions {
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

fn mode_args(args: &mut [i16; F_ARG], mode: &Option<Mode>) {
    match mode {
        None => {}
        Some(Mode::Index(index)) => {
            args[3] = 1;
            args[4] = i16::from(*index);
        }
        Some(selection @ (Mode::Subset(_) | Mode::Repeated(_))) => {
            args[3] = 1;
            args[4] = selection.chosen_count() as i16;
        }
    }
}

fn target_args(row: &mut ActionRow, rows: &Rows, seat: Seat, targets: &[Target]) {
    let mut count = 0;
    for target in targets {
        match target {
            Target::None => continue,
            Target::Object(id) => row.target(rows.object(*id)),
            Target::StackItem(id) => row.target(rows.stack(*id)),
            Target::Player(player) if *player == seat => row.args[0] = 1,
            Target::Player(_) => row.args[1] = 1,
        }
        count += 1;
    }
    row.args[2] = count;
}

#[allow(clippy::too_many_lines)]
fn encode_action(enc: &mut Encoded, vocab: &Vocab, rows: &Rows, seat: Seat, action: &Action) {
    let mut r = ActionRow {
        kind: 0,
        card: 0,
        refs: Vec::new(),
        args: [0; F_ARG],
    };
    let obj = |id: &InstanceId| rows.object(*id);
    match action {
        Action::ActivateManaGrant {
            source,
            grantor,
            ability,
            ..
        } => {
            r.kind = 0;
            r.source(obj(source));
            r.target(obj(grantor));
            r.args[15] = i16::from(*ability);
        }
        Action::ChooseUntap { object, untap } => {
            r.kind = 1;
            r.source(obj(object));
            r.args[12] = i16::from(*untap);
        }
        Action::ChooseEntryAttackDefender { defender } => {
            r.kind = 2;
            match defender {
                AttackDefender::Player(_) => r.args[16] = 1,
                AttackDefender::Permanent(id) => r.target(obj(id)),
            }
        }
        Action::Keep => r.kind = 3,
        Action::Mulligan => r.kind = 4,
        Action::PutOnBottom { cards } => {
            r.kind = 5;
            for card in cards {
                r.source(obj(card));
            }
            r.args[14] = cards.len() as i16;
        }
        Action::PlayLand { card } => {
            r.kind = 6;
            r.source(obj(card));
        }
        Action::Cast {
            beam_up_grant,
            phyrexian_life: _,
            mana_symbols: _,
            card,
            mode,
            targets,
            origin,
            face,
            kicked,
            gift,
            additional_cost_choice,
            replicate_paid,
            x,
            payment,
        } => {
            r.kind = 7;
            r.source(obj(card));
            target_args(&mut r, rows, seat, targets);
            mode_args(&mut r.args, mode);
            r.args[5] = i16::from(*x);
            r.args[6] = i16::from(*kicked);
            r.args[7] = payment.len() as i16;
            r.args[8] = i16::from(additional_cost_choice.is_some());
            r.args[9] = i16::from(gift.is_some());
            r.args[10] = i16::from(*origin != CastOrigin::Hand);
            r.args[11] = i16::from(*face != CastFace::Own);
            r.args[17] = i16::from(*replicate_paid);
            r.args[18] = i16::from(beam_up_grant.is_some());
        }
        Action::Activate {
            source,
            ability,
            mode,
            targets,
            x,
            payment,
            equip_alt,
        } => {
            r.kind = 8;
            r.source(obj(source));
            target_args(&mut r, rows, seat, targets);
            mode_args(&mut r.args, mode);
            r.args[5] = i16::from(*x);
            r.args[7] = payment.len() as i16;
            r.args[12] = i16::from(*equip_alt);
            r.args[15] = i16::from(*ability);
        }
        Action::ActivateGranted {
            source,
            granted,
            mode,
            targets,
            x,
            payment,
            equip_alt,
        } => {
            r.kind = 9;
            r.source(obj(source));
            target_args(&mut r, rows, seat, targets);
            mode_args(&mut r.args, mode);
            r.args[5] = i16::from(*x);
            r.args[7] = payment.len() as i16;
            r.args[12] = i16::from(*equip_alt);
            r.args[15] = i16::from(*granted);
        }
        Action::ActivatePayingLife {
            source,
            ability,
            mode,
            targets,
            x,
            payment,
            life,
        } => {
            r.kind = 10;
            r.source(obj(source));
            target_args(&mut r, rows, seat, targets);
            mode_args(&mut r.args, mode);
            r.args[5] = i16::from(*x);
            r.args[7] = payment.len() as i16;
            r.args[13] = life.iter().map(|l| i16::from(*l)).sum();
            r.args[15] = i16::from(*ability);
        }
        Action::ChooseTriggerTargets {
            mode,
            targets,
            damage_split,
        } => {
            r.kind = 11;
            target_args(&mut r, rows, seat, targets);
            mode_args(&mut r.args, mode);
            r.args[19] = damage_split.len() as i16;
        }
        Action::AddAttacker { creature, defender } => {
            r.kind = 12;
            r.source(obj(creature));
            match defender {
                Some(id) => r.target(obj(id)),
                None => r.args[16] = 1,
            }
        }
        Action::DoneAttacking => r.kind = 13,
        Action::ChooseAttackSubset { attackers } => {
            r.kind = 14;
            for creature in attackers {
                r.source(obj(creature));
            }
            r.args[14] = attackers.len() as i16;
        }
        Action::AddBlock { blocker, attacker } => {
            r.kind = 15;
            r.source(obj(blocker));
            r.target(obj(attacker));
        }
        Action::DoneBlocking => r.kind = 16,
        Action::Pick { card } => {
            r.kind = 17;
            r.source(obj(card));
        }
        Action::RemoveCounter { kind } => {
            r.kind = 18;
            r.args[19] = *kind as i16;
        }
        Action::ChooseCounterKind { kind } => {
            r.kind = 19;
            r.args[19] = *kind as i16;
        }
        Action::AssignTop { top, other } => {
            r.kind = 20;
            for card in top {
                r.source(obj(card));
            }
            for card in other {
                r.target(obj(card));
            }
            r.args[14] = top.len() as i16;
        }
        Action::PutOnLibrary { card, placement } => {
            r.kind = 21;
            r.source(obj(card));
            r.args[12] = match placement {
                LibraryPlacement::Bottom => 0,
                LibraryPlacement::Top => 1,
                LibraryPlacement::SecondFromTop => 2,
            };
        }
        Action::DeclineTake => r.kind = 22,
        Action::DeclineOptional => r.kind = 23,
        Action::BeholdElfFromHand { card } => {
            r.kind = 24;
            r.source(obj(card));
        }
        Action::BeholdElfPermanent { permanent } => {
            r.kind = 25;
            r.source(obj(permanent));
        }
        Action::BeholdJaceFromHand { card } => {
            r.kind = 26;
            r.source(obj(card));
        }
        Action::BeholdJacePermanent { permanent } => {
            r.kind = 27;
            r.source(obj(permanent));
        }
        Action::PayOptionalCost => r.kind = 28,
        Action::PayWard { payment } => {
            r.kind = 29;
            r.args[7] = payment.len() as i16;
        }
        Action::ChooseStoredChoice { .. } => r.kind = 30,
        // Like creature-type names in v3, keyword answers are not separately
        // represented. Distinguishing them needs a new encoding and retraining.
        Action::ChooseKeyword { .. }
        | Action::ChooseClan { .. }
        | Action::ChooseCardType { .. } => r.kind = 30,
        Action::ChooseOddOrEven { parity } => {
            r.kind = 31;
            r.args[12] = i16::from(*parity == Parity::Odd);
        }
        Action::ChooseEntryReplacement { index, source, .. } => {
            r.kind = 32;
            r.source(obj(source));
            r.args[13] = i16::from(*index);
        }
        Action::ChooseCounterReplacement { effect, .. } => {
            // Existing replacement family, with distinct public effect features.
            r.kind = 32;
            r.args[19] = 1;
            r.args[14] = clamp16(i64::from(effect.add));
            r.args[15] = clamp16(i64::from(effect.multiplier));
            match effect.id {
                decklogic_sim::action::CounterReplacementId::Static {
                    source,
                    ability,
                    op,
                    ..
                } => {
                    r.source(obj(&source));
                    r.args[16] = clamp16(i64::from(ability));
                    r.args[17] = clamp16(i64::from(op));
                }
                decklogic_sim::action::CounterReplacementId::Turn { occurrence, .. } => {
                    r.args[12] = 1;
                    r.args[13] = clamp16(i64::from(occurrence));
                }
                decklogic_sim::action::CounterReplacementId::TurnOwnCreaturePlus {
                    occurrence,
                    ..
                } => {
                    r.args[12] = 2;
                    r.args[13] = clamp16(i64::from(occurrence));
                }
            }
        }
        Action::ChooseDamageReplacement { effect, .. } => {
            use decklogic_sim::action::{DamageChange, DamageReplacementId};

            r.kind = 32;
            r.args[19] = 3;
            r.args[12] = match effect.change {
                DamageChange::Add(amount) => {
                    r.args[14] = clamp16(i64::from(amount));
                    0
                }
                DamageChange::Double => 1,
                DamageChange::Prevent => 2,
                DamageChange::SpendShield => 3,
                DamageChange::Triple => 4,
                DamageChange::RedirectToObject(target) => {
                    r.target(obj(&target));
                    5
                }
                DamageChange::PreventAndAddPlusCounters => 6,
                DamageChange::PreventAndReflectDuringTurn => 7,
                DamageChange::PreventAndAddCounter { .. } => 8,
            };
            if let DamageReplacementId::Static {
                source,
                ability,
                op,
                ..
            } = effect.id
            {
                r.source(obj(&source));
                r.args[16] = clamp16(i64::from(ability));
                r.args[17] = clamp16(i64::from(op));
            }
        }
        Action::ChooseLifeGainReplacement { effect, .. } => {
            use decklogic_sim::action::LifeGainChange;

            r.kind = 32;
            r.args[19] = 4;
            r.args[12] = i16::from(*effect == LifeGainChange::Double);
        }
        Action::ChooseWouldDieReplacement { effect, .. } => {
            use decklogic_sim::action::WouldDieEffectId;

            r.kind = 32;
            r.args[19] = 2;
            if let Some(controller) = effect.follow_up_controller {
                r.args[usize::from(controller != seat)] = 1;
            }
            match effect.id {
                WouldDieEffectId::Static {
                    source,
                    ability,
                    op,
                    ..
                } => {
                    r.source(obj(&source));
                    r.args[16] = clamp16(i64::from(ability));
                    r.args[17] = clamp16(i64::from(op));
                }
                WouldDieEffectId::MarkedForExile => r.args[12] = 1,
                WouldDieEffectId::Finality => r.args[12] = 2,
                WouldDieEffectId::Shield => r.args[12] = 3,
                WouldDieEffectId::PreventDamage => r.args[12] = 4,
                WouldDieEffectId::HealInsteadOfDestroy => r.args[12] = 5,
                WouldDieEffectId::ResolvedDreamExile => r.args[12] = 7,
                WouldDieEffectId::ResolvedAdventure => r.args[12] = 8,
                WouldDieEffectId::ResolvedOmen => r.args[12] = 9,
                WouldDieEffectId::ResolvedRebound => r.args[12] = 10,
                WouldDieEffectId::Regenerate => r.args[12] = 6,
            }
        }
        Action::ChooseNumber { number } => {
            r.kind = 33;
            r.args[13] = i16::from(*number);
        }
        Action::ChooseCardName { .. } => r.kind = 34,
        Action::BrowseCardNames { .. } => r.kind = 35,
        Action::PickCardFromOutside { card } => {
            r.kind = 36;
            r.card = vocab.card(card.0);
        }
        Action::PlayLandFromOutside { card } => {
            r.kind = 37;
            r.card = vocab.card(card.0);
        }
        Action::ChooseColor { color } => {
            r.kind = 38;
            r.args[19] = *color as i16;
        }
        Action::SelectForProliferate(id) => {
            r.kind = 39;
            r.source(obj(id));
        }
        Action::SelectPlayerForProliferate { player } => {
            r.kind = 39;
            r.args[usize::from(*player != seat)] = 1;
        }
        Action::DoneSelecting => r.kind = 40,
        Action::SearchAndFail => r.kind = 41,
        Action::ChoosePile { face_up } => {
            r.kind = 42;
            r.args[12] = i16::from(*face_up);
        }
        Action::TakeLifeLoss => r.kind = 43,
        Action::PayLife { amount } => {
            r.kind = 44;
            r.args[13] = clamp16(i64::from(*amount));
        }
        Action::AssignCombatDamage { amount } => {
            r.kind = 45;
            r.args[13] = clamp16(i64::from(*amount));
        }
        Action::Pass => r.kind = 46,
        // The frozen actor uses the neutral slot for actions outside its training vocabulary.
        Action::ChooseTriggerOrder { .. }
        | Action::ChooseTurnSkipReplacement { .. }
        | Action::ChooseManaActivationReversal { .. }
        | Action::Foretell { .. }
        | Action::Plot { .. }
        | Action::Suspend { .. }
        | Action::TurnFaceUp { .. }
        | Action::TurnDisguiseFaceUp { .. }
        | Action::TurnMorphFaceUp { .. }
        | Action::UnlockRoom { .. }
        | Action::ChooseEndure { .. }
        | Action::BeginCastTargets { .. }
        | Action::ChooseTutorDestination { .. }
        | Action::ChooseLibraryOrGraveyardSearch { .. } => r.kind = 46,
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

#[cfg(test)]
mod counter_replacement_tests {
    use super::*;
    use decklogic_sim::action::{CounterReplacement, CounterReplacementId};
    #[test]
    fn public_effects_and_occurrences_have_distinct_legal_rows_without_tensor_growth() {
        let vocab = Vocab {
            cards: HashMap::new(),
            n_cards: 0,
            size: 1,
            basics: HashMap::new(),
            n_basics: 0,
        };
        let rows = Rows {
            by_object: HashMap::from([(InstanceId(70), 0)]),
            by_stack: HashMap::new(),
        };
        let mut encoded = Encoded::default();
        let identities = [
            CounterReplacementId::Static {
                source: InstanceId(70),
                incarnation: 1,
                ability: 0,
                op: 0,
            },
            CounterReplacementId::Turn {
                seat: Seat::FIRST,
                turn: 2,
                occurrence: 0,
            },
            CounterReplacementId::Turn {
                seat: Seat::FIRST,
                turn: 2,
                occurrence: 1,
            },
            CounterReplacementId::TurnOwnCreaturePlus {
                seat: Seat::FIRST,
                turn: 2,
                occurrence: 0,
            },
        ];
        for (index, id) in identities.into_iter().enumerate() {
            encode_action(
                &mut encoded,
                &vocab,
                &rows,
                Seat::FIRST,
                &Action::ChooseCounterReplacement {
                    event: 3,
                    step: 0,
                    effect: CounterReplacement {
                        id,
                        add: i32::from(index > 0),
                        multiplier: if index == 0 { 2 } else { 1 },
                    },
                },
            );
        }
        assert_eq!(ENCODING, "mlp-enc-v3");
        assert_eq!(encoded.n_act(), 4);
        assert_eq!(encoded.act_kind, vec![32; 4]);
        let args: Vec<_> = encoded.act_args.chunks_exact(F_ARG).collect();
        assert_ne!(args[0], args[1]);
        assert_ne!(args[1], args[2]);
        assert_ne!(args[1], args[3]);
        assert_eq!(encoded.act_refs[0], 0);
        assert_eq!(encoded.act_refs[MAX_REFS], -1);
        assert_eq!(F_ARG, 20);
        assert_eq!(N_KINDS, 47);
    }
}
