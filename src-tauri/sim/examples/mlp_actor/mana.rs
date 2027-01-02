//! What mana each player can make, by colour, worked out for the net (E66).
//!
//! The net's card ids give every basic land the same id (0) and no colour, so without
//! these columns it cannot tell a Plains from an Island: not in its hand, not in play.
//! They are appended to the globals (`FIRST_GLOBAL`..) and to the action arguments of
//! `PlayLand` and `Cast` (`FIRST_ARG`..); every other action keeps zeros there.
//!
//! A source is a permanent whose printed card has a mana ability: lands, and creatures
//! or artifacts that tap for mana. It counts once for every colour it can make, so a
//! two-colour land is in two columns; the totals count it once. "Can make now" means
//! untapped and, for a creature, not summoning sick. A spell is short of colour when
//! some colour it needs has fewer sources in play than the spell has symbols of it
//! (hybrid symbols take either colour). Granted abilities and costs that change are not
//! seen.

use crate::encode::{CardMana, Encoded, Vocab, F_ARG, F_ARG_V4, F_GLOBAL_V4, F_OBJ, MAX_REFS, ROLE_SOURCE};

pub const FIRST_GLOBAL: usize = F_GLOBAL_V4;
pub const N_GLOBAL: usize = 34;
pub const FIRST_ARG: usize = F_ARG_V4;
pub const N_ARG: usize = 12;
const KIND_PLAY_LAND: u8 = 6;
const KIND_CAST: u8 = 7;
/// `HYBRID_PAIRS` of the simulator as colour slots (W U B R G).
pub const PAIRS: [(usize, usize); 10] =
    [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)];

fn short(card: &CardMana, sources: &[i32; 5], pairs: &[i32; 10]) -> i32 {
    let plain: i32 = (0..5).map(|k| (i32::from(card.symbols[k]) - sources[k]).max(0)).sum();
    let hybrid: i32 = (0..10).map(|k| (i32::from(card.hybrid[k]) - pairs[k]).max(0)).sum();
    plain + hybrid
}

/// The number of `sources` of each colour and of either colour of each pair.
fn counts<'a>(sources: impl Iterator<Item = &'a CardMana> + Clone) -> ([i32; 5], [i32; 10]) {
    let one = std::array::from_fn(|k| sources.clone().filter(|c| c.makes[k]).count() as i32);
    let two = std::array::from_fn(|k| {
        let (a, b) = PAIRS[k];
        sources.clone().filter(|c| c.makes[a] || c.makes[b]).count() as i32
    });
    (one, two)
}

/// Fills the mana columns. `ids` gives each object row's `Vocab::belief_id` (its card id, or
/// one past the vocabulary for each basic land).
pub fn fill(enc: &mut Encoded, vocab: &Vocab, ids: &[i32]) {
    if vocab.mana.is_empty() {
        return;
    }
    let card = |row: usize| usize::try_from(ids[row]).ok().and_then(|i| vocab.mana.get(i));
    let feature = |row: usize, column: usize| enc.obj_feat[row * F_OBJ + column] != 0;
    let rows = 0..enc.n_obj();
    let sources = |group: u8, now: bool| -> Vec<&CardMana> {
        rows.clone()
            .filter(|r| enc.obj_group[*r] == group)
            // 13 tapped, 14 summoning sick, 25 creature, 26 land
            .filter(|r| {
                !now || (!feature(*r, 13) && (!feature(*r, 25) || !feature(*r, 14) || feature(*r, 26)))
            })
            .filter_map(card)
            .filter(|c| c.makes.contains(&true))
            .collect()
    };
    let (my_now, mine, their_now, theirs) =
        (sources(0, true), sources(0, false), sources(1, true), sources(1, false));
    let hand: Vec<&CardMana> = rows
        .clone()
        .filter(|r| enc.obj_group[*r] == 2 && !feature(*r, 26) && ids[*r] > 0)
        .filter_map(card)
        .collect();
    let held: Vec<&CardMana> = rows
        .clone()
        .filter(|r| enc.obj_group[*r] == 2 && feature(*r, 26))
        .filter_map(card)
        .collect();

    let (one, two) = counts(mine.iter().copied());
    let missing: Vec<i32> = hand.iter().map(|c| short(c, &one, &two)).collect();
    let mut g: Vec<i32> = Vec::with_capacity(N_GLOBAL);
    for list in [&my_now, &mine, &their_now, &theirs] {
        g.extend(counts(list.iter().copied()).0.map(|n| n.min(12)));
    }
    g.extend((0..5).map(|k| hand.iter().map(|c| i32::from(c.symbols[k])).sum::<i32>().min(16)));
    g.push((my_now.len() as i32).min(20));
    g.push((their_now.len() as i32).min(20));
    g.push((missing.iter().filter(|m| **m > 0).count() as i32).min(12));
    g.push((missing.iter().filter(|m| **m == 0).count() as i32).min(12));
    g.extend(counts(held.iter().copied()).0.map(|n| n.min(12)));

    let mut filled: Vec<(usize, [i32; N_ARG])> = Vec::new();
    for action in 0..enc.n_act() {
        let kind = enc.act_kind[action];
        if kind != KIND_PLAY_LAND && kind != KIND_CAST {
            continue;
        }
        let slots = action * MAX_REFS..(action + 1) * MAX_REFS;
        let source = slots
            .filter(|s| enc.act_role[*s] == ROLE_SOURCE)
            .find_map(|s| usize::try_from(enc.act_refs[s]).ok());
        let Some(played) = source.and_then(card) else {
            continue;
        };
        let mut row = [0; N_ARG];
        if kind == KIND_PLAY_LAND {
            for k in 0..5 {
                row[k] = i32::from(played.makes[k]);
            }
            let (one, two) = counts(mine.iter().copied().chain([played]));
            let after: Vec<i32> = hand.iter().map(|c| short(c, &one, &two)).collect();
            let freed = missing.iter().zip(&after).filter(|(b, a)| **b > 0 && **a == 0).count();
            row[10] = (freed as i32).min(4);
            row[11] = after.iter().sum::<i32>().min(12);
        } else {
            for k in 0..5 {
                row[5 + k] = i32::from(played.symbols[k]).min(8);
            }
        }
        filled.push((action, row));
    }
    for (column, value) in g.into_iter().enumerate() {
        enc.global[FIRST_GLOBAL + column] = value as i16;
    }
    for (action, row) in filled {
        for (column, value) in row.into_iter().enumerate() {
            enc.act_args[action * F_ARG + FIRST_ARG + column] = value as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::F_GLOBAL;

    /// Ids: 0 nothing, 1 a {1}{W}{W} spell, 2 a {U/B} spell, 3 a white-blue land, 4 an elf
    /// that makes green; then the basics Forest 5, Island 6, Mountain 7, Plains 8, Swamp 9.
    fn vocab() -> Vocab {
        let mut v = Vocab::from_parts(&[10, 20, 30, 40], 0, &[vec![1], vec![2], vec![3], vec![4], vec![5]]);
        let makes = |slots: &[usize]| {
            let mut c = CardMana::default();
            slots.iter().for_each(|s| c.makes[*s] = true);
            c
        };
        let (mut wall, mut mix) = (CardMana::default(), CardMana::default());
        wall.symbols[0] = 2;
        mix.hybrid[4] = 1;
        v.mana = vec![CardMana::default(), wall, mix, makes(&[0, 1]), makes(&[4]), makes(&[4]), makes(&[1]), makes(&[3]), makes(&[0]), makes(&[2])];
        v
    }

    fn object(enc: &mut Encoded, ids: &mut Vec<i32>, group: u8, id: i32, on: &[usize]) {
        let mut f = [0i8; F_OBJ];
        on.iter().for_each(|c| f[*c] = 1);
        enc.obj_vocab.push(if id > 4 { 0 } else { id });
        enc.obj_group.push(group);
        enc.obj_feat.extend_from_slice(&f);
        ids.push(id);
    }

    fn action(enc: &mut Encoded, kind: u8, source: i32) {
        let mut refs = [-1; MAX_REFS];
        refs[0] = source;
        enc.act_kind.push(kind);
        enc.act_card.push(0);
        enc.act_refs.extend_from_slice(&refs);
        enc.act_role.extend_from_slice(&[ROLE_SOURCE; MAX_REFS]);
        enc.act_args.extend_from_slice(&[0; F_ARG]);
    }

    #[test]
    fn lands_in_play_and_in_hand_are_told_apart() {
        let (mut enc, mut ids) = (Encoded::default(), Vec::new());
        enc.global = vec![0; F_GLOBAL];
        object(&mut enc, &mut ids, 0, 8, &[26, 13]); // my tapped Plains
        object(&mut enc, &mut ids, 0, 4, &[25, 14]); // my elf, summoning sick
        object(&mut enc, &mut ids, 1, 3, &[26]); // their white-blue land
        object(&mut enc, &mut ids, 2, 1, &[]); // in hand: the {1}{W}{W} spell,
        object(&mut enc, &mut ids, 2, 2, &[]); // the {U/B} spell,
        object(&mut enc, &mut ids, 2, 8, &[26]); // a Plains
        object(&mut enc, &mut ids, 2, 9, &[26]); // and a Swamp
        action(&mut enc, KIND_PLAY_LAND, 5);
        action(&mut enc, KIND_PLAY_LAND, 6);
        action(&mut enc, KIND_CAST, 3);
        action(&mut enc, 46, -1);
        fill(&mut enc, &vocab(), &ids);
        let g = &enc.global[FIRST_GLOBAL..];
        assert_eq!(g[0..5], [0, 0, 0, 0, 0]); // nothing untapped and ready
        assert_eq!(g[5..10], [1, 0, 0, 0, 1]);
        assert_eq!(g[10..15], [1, 1, 0, 0, 0]);
        assert_eq!(g[15..20], [1, 1, 0, 0, 0]);
        assert_eq!(g[20..25], [2, 0, 0, 0, 0]);
        assert_eq!(g[25..29], [0, 1, 2, 0]);
        assert_eq!(g[29..34], [1, 0, 1, 0, 0]);
        let a = |k: usize| enc.act_args[k * F_ARG + FIRST_ARG..(k + 1) * F_ARG].to_vec();
        assert_eq!(a(0), [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]); // the Plains casts the wall; {U/B} still short
        assert_eq!(a(1), [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1]); // the Swamp casts the other; one W still short
        assert_eq!(a(2), [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0]);
        assert_eq!(a(3), [0; N_ARG]);
    }
}
