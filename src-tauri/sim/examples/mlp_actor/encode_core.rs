//! The part of `mlp-enc-v3` that needs no simulator types: the tensor's sizes
//! and scales, the card vocabulary, and one encoded decision. [`crate::encode`]
//! fills an [`Encoded`] from the simulator's Rust types and `encode_json` from
//! the bot protocol's JSON, so an actor built on the shared library alone
//! (`lib_actor/`) includes this file and not `encode.rs`.

use std::collections::HashMap;

/// v3 appends four public counter columns (SIM-313) and reads the corrected current
/// `is_creature` (SIM-312), so a learner can see station progress. The object width
/// moves; v2 weights and shards are refused, never reshaped.
/// v2 adds semantic counter-replacement action features; tensor dimensions stay fixed.
/// v1 weights remain shape-loadable, but are not qualified for these new features.
/// v4 (E65) appends 11 action arguments that say what a block would do (`combat.rs`),
/// with the blocks already picked counted in. Nothing else moves, so v3 weights play
/// unchanged: the loader gives them zero columns.
/// v5 (E66) appends the mana each player can make, by colour, to the globals and what a
/// land or spell does to it to the action arguments (`mana.rs`). Again nothing else
/// moves: older weights read only the columns they were trained with.
pub const ENCODING: &str = "mlp-enc-v5";
pub const F_ARG_V3: usize = 20;
pub const F_ARG_V4: usize = 31;
pub const F_GLOBAL_V4: usize = 66;
pub const F_OBJ: usize = 76;
pub const F_GLOBAL: usize = 100;
pub const F_ARG: usize = 43;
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
/// 65 combat damage left to assign. Mana sources by colour (W U B R G): 66-70 I can use
/// now, 71-75 all of mine, 76-80 the opponent can use now, 81-85 all of theirs; 86-90
/// symbols the spells in my hand need; 91 my usable sources, 92 theirs; 93 spells in my
/// hand short of a colour, 94 not short; 95-99 lands in my hand by colour.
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
    let mut c = 66;
    while c < F_GLOBAL {
        s[c] = T;
        c += 1;
    }
    let mut c = 86;
    while c < 91 {
        s[c] = 0.25;
        c += 1;
    }
    s[91] = F;
    s[92] = F;
    s
};

/// Action arguments: 0 targets me, 1 targets the opponent, 2 target count,
/// 3 has a mode, 4 mode index (or subset size), 5 X, 6 kicked, 7 payment size,
/// 8 additional cost chosen, 9 gift, 10 cast from outside the hand,
/// 11 second face, 12 the action's yes/no flag, 13 amount, 14 cards named,
/// 15 ability index, 16 attacks a player, 17 replicate copies, 18 granted cast,
/// 19 counter kind or colour. What adding this block would do: 20 the blocker alone
/// kills the attacker, 21 the blocker dies, 22 it completes a kill, 23 the attacker
/// already dies, 24 damage stopped, 25 mana value won, 26 damage is lethal now, 27 still
/// lethal after, 28 blockers already on it. Done blocking: 29 damage is lethal,
/// 30 damage as a percentage of my life (at most 200). Playing a land: 31-35 it makes
/// W U B R G, 41 spells in hand it gives their last missing colour, 42 symbols the hand
/// is still short of. Casting: 36-40 W U B R G symbols in the cost.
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
    s[24] = F;
    s[25] = T;
    s[28] = 1.0;
    s[30] = 0.01;
    let mut c = 36;
    while c < 41 {
        s[c] = 0.5;
        c += 1;
    }
    s[42] = T;
    s
};

/// What a card's printed text says about mana. Slot 5 of `makes` is colourless.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct CardMana {
    pub makes: [bool; 6],
    pub symbols: [u8; 5],
    pub hybrid: [u8; 10],
}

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
    /// What each `belief_id` says about mana; empty when only the card ids are known.
    pub mana: Vec<CardMana>,
}

impl Vocab {
    /// `card_ids`: the pack's card grp ids, in any order and with repeats. `basics`:
    /// each basic land's printings, in the pack's order.
    pub fn from_parts(card_ids: &[u32], n_tokens: usize, basics: &[Vec<u32>]) -> Vocab {
        let mut ids = card_ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let cards: HashMap<u32, i32> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i as i32 + 1))
            .collect();
        let basic_ids: HashMap<u32, i32> = basics
            .iter()
            .enumerate()
            .flat_map(|(k, printings)| printings.iter().map(move |g| (*g, k as i32)))
            .collect();
        Vocab {
            cards,
            n_cards: ids.len() as i32,
            size: 1 + ids.len() + n_tokens,
            basics: basic_ids,
            n_basics: basics.len(),
            mana: Vec::new(),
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

    pub fn object(&self, grp: u32, token: Option<u16>) -> i32 {
        match token {
            Some(index) => 1 + self.n_cards + i32::from(index),
            None => self.card(grp),
        }
    }
}

/// One encoded decision. Objects and actions are row-major.
#[derive(Clone, Default)]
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
