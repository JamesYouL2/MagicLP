//! `mlp-enc-v5`: one seat's `ActorView` and the offered `ActionSet` as small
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
use decklogic_sim::cards::def::{CardDef, Mode, Parity};
use decklogic_sim::cards::pack::SimPack;
use decklogic_sim::event::Step;
use decklogic_sim::ids::{InstanceId, Seat, StackItemId, ZoneKind};
use decklogic_sim::object::AttackState;
use crate::{combat, mana};
use decklogic_sim::view::{ActorView, SeatSummary, StackKindView, VisibleObject};
use std::collections::HashMap;

pub use crate::encode_core::*;

/// The vocabulary of a typed pack.
pub fn vocab_of(pack: &SimPack) -> Vocab {
    let ids: Vec<u32> = pack.cards.iter().map(|card| card.grp_id.0).collect();
    let basics: Vec<Vec<u32>> = pack
        .basic_lands
        .iter()
        .map(|land| land.grp_ids.iter().map(|g| g.0).collect())
        .collect();
    let mut vocab = Vocab::from_parts(&ids, pack.tokens.len(), &basics);
    let mut table = vec![CardMana::default(); vocab.belief_size()];
    for card in &pack.cards {
        table[vocab.card(card.grp_id.0) as usize] = card_mana(card);
    }
    for (index, token) in pack.tokens.iter().enumerate() {
        table[vocab.object(0, Some(index as u16)) as usize] = card_mana(&token.def);
    }
    for (k, land) in pack.basic_lands.iter().enumerate() {
        table[vocab.size + k] = card_mana(&land.def);
    }
    vocab.mana = table;
    vocab
}

/// What a card's printed text says about mana, for `mana.rs`.
fn card_mana(def: &CardDef) -> CardMana {
    let mut out = CardMana {
        symbols: std::array::from_fn(|k| def.cost.colored[k]),
        hybrid: def.cost.hybrid,
        ..CardMana::default()
    };
    for colour in def.mana_colors() {
        out.makes[colour.slot()] = true;
    }
    out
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
        Question::PlaceSagaLore { saga, .. } => (21, vec![*saga]),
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
        Question::LifeGainReplacement { .. }
        | Question::MillReplacement { .. }
        | Question::TurnSkipReplacement { .. } => (21, vec![]),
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
/// `declared` is the game's own list of blocks picked so far (`declared_blocks`), which
/// the seat being asked picked itself.
pub fn encode(
    vocab: &Vocab,
    view: &ActorView,
    actions: &ActionSet,
    declared: &[(InstanceId, InstanceId)],
) -> Encoded {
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
    if matches!(actions.question, Question::DeclareBlockers { .. }) {
        let row = |id: &InstanceId| rows.by_object.get(id).map(|r| *r as usize);
        let declared: Vec<(usize, usize)> = declared
            .iter()
            .filter_map(|(blocker, attacker)| Some((row(blocker)?, row(attacker)?)))
            .collect();
        combat::fill(&mut enc, &declared);
    }
    // Each row's card, with the basic lands told apart.
    let mut ids = enc.obj_vocab.clone();
    for object in [&base.hand, &base.board, &base.revealed, &view.decision_objects]
        .into_iter()
        .flatten()
        .filter(|o| o.token_index.is_none())
    {
        if let Ok(row) = usize::try_from(rows.object(object.id)) {
            ids[row] = vocab.belief_id(object.grp_id.0);
        }
    }
    mana::fill(&mut enc, vocab, &ids);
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
        Action::PayOptionalManaWithLife { black_pips, x, .. } => {
            r.kind = 28;
            r.args[13] = i16::from(*black_pips) * 2;
            r.args[14] = x.map_or(-1, i16::from);
        }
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
        Action::ChooseMillReplacement { change, .. } => {
            use decklogic_sim::action::MillChange;

            r.kind = 32;
            r.args[19] = 5;
            let (multiply, value) = match change {
                MillChange::Multiply(factor) => (true, *factor),
                MillChange::Add(bonus) => (false, *bonus),
            };
            r.args[12] = i16::from(multiply);
            r.args[13] = i16::from(value);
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
        Action::ChooseAttachmentPlayer { player } => {
            r.kind = 17;
            r.args[usize::from(*player != seat)] = 1;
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
        let vocab = Vocab::from_parts(&[], 0, &[]);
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
        assert_eq!(ENCODING, "mlp-enc-v5");
        assert_eq!(encoded.n_act(), 4);
        assert_eq!(encoded.act_kind, vec![32; 4]);
        let args: Vec<_> = encoded.act_args.chunks_exact(F_ARG).collect();
        assert_ne!(args[0], args[1]);
        assert_ne!(args[1], args[2]);
        assert_ne!(args[1], args[3]);
        assert_eq!(encoded.act_refs[0], 0);
        assert_eq!(encoded.act_refs[MAX_REFS], -1);
        assert_eq!((F_ARG, F_GLOBAL), (43, 100));
        assert_eq!(N_KINDS, 47);
    }
}
