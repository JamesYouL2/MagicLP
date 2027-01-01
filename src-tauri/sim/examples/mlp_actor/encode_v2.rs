//! `mlp-enc-v2` for weights trained before SIM-312/SIM-313 (MagicLP E11-E14,
//! whose actor was built at b3f5f72b24). `Net::encoder_version() == 2` selects it,
//! in the `mlp_actor` example and in the library seat (`policy::mlp_seat`), which
//! includes this file by path like `encode.rs`. The `mlp-enc-v3` encoder is unchanged.
//!
//! v3 is v2 with four more object columns, a re-sourced `is_creature`, and two
//! action arguments that v2 left at 0. This module reproduces v2 from the v3
//! encoder, restoring each of those exactly:
//!
//! 1. Object columns 72..76 (charge, promotion, peace and indestructible counters)
//!    do not exist in v2. A v2 net reads columns 0..72 only ([`OBJ_COLS_V2`]); they
//!    are also zeroed here so a recorded v2 row never carries them.
//! 2. Column 25 `is_creature`: v2 read the printed type line minus a removed
//!    creature type (`def.is_creature() && !creature_type_removed`); v3 asks the
//!    kernel for current types (SIM-312). [`restore_v2_creature`] recomputes the v2
//!    formula on the view before encoding.
//! 3. ActivateGranted (kind 9) `args[12]` carries `equip_alt`, a field that action
//!    gained after v2 froze (v2 encoded it for `Activate`, kind 8, and still does);
//!    v2 left kind 9's `args[12]` at 0.
//! 4. PutOnLibrary (kind 21) `args[12]`: v2 encoded `placement == Top`, so Bottom
//!    and SecondFromTop were both 0; v3 encodes SecondFromTop as 2.
//!
//! Neutral slots. Actions and questions the engine added after v2 froze had no v2
//! encoding, so there is no trained meaning to restore; they keep the v3 encoder's
//! neutral or nearest slot, and a v2 net reads them as it would read that slot:
//!
//! - questions `KeywordChoice` (named-choice family 16), `DamageReplacement` and
//!   `LifeGainReplacement` (replacement family 21);
//! - `ChooseKeyword`, `ChooseClan`, `ChooseCardType` (kind 30, the named-choice kind);
//! - `ChooseDamageReplacement`, `ChooseLifeGainReplacement`,
//!   `ChooseWouldDieReplacement` and `CounterReplacementId::TurnOwnCreaturePlus`
//!   (kind 32, the replacement kind, told apart by `args[19]`/`args[12]`);
//! - `SelectPlayerForProliferate` (kind 39);
//! - `Plot`, `TurnFaceUp`, `TurnDisguiseFaceUp`, `UnlockRoom`, `ChooseEndure`,
//!   `BeginCastTargets`, `ChooseTutorDestination` (kind 46, the neutral kind);
//! - `Mode::Repeated` (counted like `Mode::Subset`).

use super::encode::{self, Encoded, Vocab, F_ARG, F_OBJ};
use decklogic_sim::action::ActionSet;
use decklogic_sim::ids::InstanceId;
use decklogic_sim::state::{CardLookup, GameSim};
use decklogic_sim::view::{ActorView, VisibleObject};

/// The encoder identity a v2 weights header names (`Net::encoder_version() == 2`).
#[allow(dead_code)]
pub const ENCODING: &str = "mlp-enc-v2";
/// The object columns a v2 net reads (v3 has `F_OBJ` = 76).
pub const OBJ_COLS_V2: usize = 72;
pub const KIND_ACTIVATE_GRANTED: u8 = 9;
pub const KIND_PUT_ON_LIBRARY: u8 = 21;
const ARG_EQUIP_ALT: usize = 12;
const ARG_PLACEMENT: usize = 12;
const PLACEMENT_SECOND_FROM_TOP: i16 = 2;

/// `is_creature` as v2's view computed it: the printed type line, minus a
/// creature type an ability removes (SIM-312 replaced this with current types).
pub fn v2_is_creature(sim: &GameSim, defs: &dyn CardLookup, id: InstanceId) -> bool {
    let printed = sim
        .get(id)
        .ok()
        .and_then(|object| defs.object(object))
        .map(|def| def.is_creature())
        .unwrap_or(false);
    printed && !sim.creature_type_removed(id, defs)
}

/// Rewrites every object's `is_creature` in `view` to [`v2_is_creature`].
pub fn restore_v2_creature(view: &mut ActorView, sim: &GameSim, defs: &dyn CardLookup) {
    let fix =
        |object: &mut VisibleObject| object.is_creature = v2_is_creature(sim, defs, object.id);
    view.base.hand.iter_mut().for_each(fix);
    view.base.board.iter_mut().for_each(fix);
    view.base.revealed.iter_mut().for_each(fix);
    view.decision_objects.iter_mut().for_each(fix);
}

/// Restores the v2 meaning of a v3 encoding's object columns and action arguments.
pub fn to_v2(enc: &mut Encoded) {
    for o in 0..enc.n_obj() {
        enc.obj_feat[o * F_OBJ + OBJ_COLS_V2..(o + 1) * F_OBJ].fill(0);
    }
    for a in 0..enc.n_act() {
        let args = &mut enc.act_args[a * F_ARG..(a + 1) * F_ARG];
        match enc.act_kind[a] {
            KIND_ACTIVATE_GRANTED => args[ARG_EQUIP_ALT] = 0,
            KIND_PUT_ON_LIBRARY if args[ARG_PLACEMENT] == PLACEMENT_SECOND_FROM_TOP => {
                args[ARG_PLACEMENT] = 0
            }
            _ => {}
        }
    }
}

/// A v2 encoding of `view` (whose `is_creature` [`restore_v2_creature`] has set).
pub fn encode(vocab: &Vocab, view: &ActorView, actions: &ActionSet) -> Encoded {
    let mut enc = encode::encode(vocab, view, actions, &[]);
    to_v2(&mut enc);
    enc
}
