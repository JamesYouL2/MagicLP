//! What a block would do, worked out for the net (E65).
//!
//! Blocks are picked one at a time and the earlier picks show nowhere else in the
//! encoding, so without these columns the net cannot see that an attacker is already
//! blocked. They fill the last `N_COMBAT` action arguments of `AddBlock` (20-28) and
//! `DoneBlocking` (29-30); every other action keeps zeros there.
//!
//! The results are read from the encoded object rows (power, toughness, damage and the
//! printed-or-granted keyword bits), not from the rules engine: first strike, double
//! strike, deathtouch, trample and indestructible count, tricks and abilities do not.

use crate::encode::{Encoded, F_ARG, F_OBJ, MAX_REFS};

/// The first combat column among the action arguments.
pub const FIRST: usize = 20;
pub const KIND_ADD_BLOCK: u8 = 15;
pub const KIND_DONE_BLOCKING: u8 = 16;

const DEATHTOUCH: usize = 33;
const TRAMPLE: usize = 35;
const FIRST_STRIKE: usize = 37;
const DOUBLE_STRIKE: usize = 38;
const INDESTRUCTIBLE: usize = 44;
const MY_LIFE: usize = 16;

struct Body {
    power: i32,
    /// Toughness less the damage already on it.
    left: i32,
    mana: i32,
    deathtouch: bool,
    trample: bool,
    first: bool,
    double: bool,
    indestructible: bool,
}

impl Body {
    fn read(enc: &Encoded, row: usize) -> Body {
        let f = &enc.obj_feat[row * F_OBJ..(row + 1) * F_OBJ];
        Body {
            power: i32::from(f[8]),
            left: i32::from(f[9]) - i32::from(f[10]),
            mana: i32::from(f[24]),
            deathtouch: f[DEATHTOUCH] != 0,
            trample: f[TRAMPLE] != 0,
            first: f[FIRST_STRIKE] != 0,
            double: f[DOUBLE_STRIKE] != 0,
            indestructible: f[INDESTRUCTIBLE] != 0,
        }
    }
    fn early(&self) -> bool {
        self.first || self.double
    }
    fn dies_to(&self, damage: i32, deathtouch: bool) -> bool {
        damage > 0 && !self.indestructible && (deathtouch || damage >= self.left)
    }
}

/// `a` attacks and all of `blockers` block it: does `a` die, does the last blocker die
/// if `a` strikes it first.
fn fight(a: &Body, blockers: &[&Body]) -> (bool, bool) {
    let Some(last) = blockers.last() else {
        return (false, false);
    };
    let early: i32 = blockers.iter().filter(|b| b.early()).map(|b| b.power.max(0)).sum();
    let normal: i32 = blockers.iter().filter(|b| !b.first).map(|b| b.power.max(0)).sum();
    let touch_early = blockers.iter().any(|b| b.deathtouch && b.power > 0 && b.early());
    let touch = blockers.iter().any(|b| b.deathtouch && b.power > 0);
    let a_early = a.dies_to(early, touch_early);
    let last_early = a.early() && last.dies_to(a.power, a.deathtouch);
    let strikes_back = !a_early || a.early();
    let normal_too = !a.first || a.double || !a.early();
    let hits = if a.double { 2 } else { 1 };
    let last_dies =
        last_early || (strikes_back && normal_too && last.dies_to(a.power * hits, a.deathtouch));
    if last_early && blockers.len() == 1 && !last.early() {
        return (false, true);
    }
    (a_early || a.dies_to(early + normal, touch), last_dies)
}

/// Fills the combat columns of a block decision. `declared` holds the blocks picked so
/// far as (blocker row, attacker row), in the order they were picked.
pub fn fill(enc: &mut Encoded, declared: &[(usize, usize)]) {
    if !enc.act_kind.contains(&KIND_DONE_BLOCKING) && !enc.act_kind.contains(&KIND_ADD_BLOCK) {
        return;
    }
    let bodies: Vec<Body> = (0..enc.n_obj()).map(|row| Body::read(enc, row)).collect();
    let attackers: Vec<usize> = (0..enc.n_obj())
        .filter(|row| enc.obj_group[*row] == 1 && enc.obj_feat[row * F_OBJ + 19] != 0)
        .collect();
    let on = |attacker: usize| -> Vec<&Body> {
        declared
            .iter()
            .filter(|(_, a)| *a == attacker)
            .map(|(b, _)| &bodies[*b])
            .collect()
    };
    // Damage that reaches me with the blocks so far and, if given, one more.
    let incoming = |extra: Option<(usize, usize)>| -> i32 {
        attackers
            .iter()
            .map(|attacker| {
                let a = &bodies[*attacker];
                let mut blockers = on(*attacker);
                if let Some((b, _)) = extra.filter(|(_, x)| x == attacker) {
                    blockers.push(&bodies[b]);
                }
                let through = if blockers.is_empty() {
                    a.power.max(0)
                } else if a.trample {
                    (a.power - blockers.iter().map(|b| b.left).sum::<i32>()).max(0)
                } else {
                    0
                };
                through * if a.double { 2 } else { 1 }
            })
            .sum()
    };
    let life = i32::from(enc.global[MY_LIFE]).max(1);
    let now = incoming(None);
    let mut filled: Vec<(usize, Vec<i32>)> = Vec::new();
    for action in 0..enc.n_act() {
        match enc.act_kind[action] {
            KIND_ADD_BLOCK => {
                let refs = &enc.act_refs[action * MAX_REFS..action * MAX_REFS + 2];
                let (Ok(b), Ok(x)) = (usize::try_from(refs[0]), usize::try_from(refs[1])) else {
                    continue;
                };
                let (attacker, blocker) = (&bodies[x], &bodies[b]);
                let mut gang = on(x);
                let already = fight(attacker, &gang).0;
                gang.push(blocker);
                let new_kill = fight(attacker, &gang).0 && !already;
                let (kills, dies) = fight(attacker, &[blocker]);
                let after = incoming(Some((b, x)));
                let mana = if new_kill { attacker.mana } else { 0 } - if dies { blocker.mana } else { 0 };
                filled.push((
                    action,
                    vec![
                        kills.into(),
                        dies.into(),
                        new_kill.into(),
                        already.into(),
                        (now - after).clamp(-15, 15),
                        mana.clamp(-9, 9),
                        (now >= life).into(),
                        (after >= life).into(),
                        (gang.len() as i32 - 1).min(3),
                    ],
                ));
            }
            KIND_DONE_BLOCKING => {
                let share = (f64::from(now) / f64::from(life)).clamp(0.0, 2.0);
                let mut row = vec![0; 9];
                row.extend([(now >= life).into(), (100.0 * share).round() as i32]);
                filled.push((action, row));
            }
            _ => {}
        }
    }
    for (action, row) in filled {
        for (column, value) in row.into_iter().enumerate() {
            enc.act_args[action * F_ARG + FIRST + column] = value as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{F_ARG_V4, F_GLOBAL};

    /// One creature row: group (0 mine, 1 theirs), power, toughness, mana value, keyword columns.
    fn creature(enc: &mut Encoded, group: u8, pt: (i8, i8), mana: i8, keywords: &[usize]) {
        let mut f = [0i8; F_OBJ];
        (f[8], f[9], f[24], f[25]) = (pt.0, pt.1, mana, 1);
        f[19] = i8::from(group == 1);
        for k in keywords {
            f[*k] = 1;
        }
        enc.obj_vocab.push(0);
        enc.obj_group.push(group);
        enc.obj_feat.extend_from_slice(&f);
    }

    fn action(enc: &mut Encoded, kind: u8, refs: [i32; 2]) {
        let mut row = [-1; MAX_REFS];
        row[..2].copy_from_slice(&refs);
        enc.act_kind.push(kind);
        enc.act_card.push(0);
        enc.act_refs.extend_from_slice(&row);
        enc.act_role.extend_from_slice(&[0; MAX_REFS]);
        enc.act_args.extend_from_slice(&[0; F_ARG]);
    }

    fn results(enc: &Encoded, a: usize) -> Vec<i16> {
        enc.act_args[a * F_ARG + FIRST..a * F_ARG + F_ARG_V4].to_vec()
    }

    #[test]
    fn a_second_blocker_completes_the_kill_and_a_third_is_wasted() {
        let mut enc = Encoded::default();
        for _ in 0..3 {
            creature(&mut enc, 0, (2, 2), 2, &[]);
        }
        creature(&mut enc, 1, (4, 4), 5, &[]);
        enc.global = vec![0; F_GLOBAL];
        enc.global[MY_LIFE] = 4;
        action(&mut enc, KIND_ADD_BLOCK, [0, 3]);
        action(&mut enc, KIND_DONE_BLOCKING, [-1, -1]);
        let mut first = enc.clone();
        fill(&mut first, &[]);
        // No kill alone, the 2/2 dies, all 4 damage stopped, lethal unless blocked.
        assert_eq!(results(&first, 0), [0, 1, 0, 0, 4, -2, 1, 0, 0, 0, 0]);
        assert_eq!(results(&first, 1), [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 100]);
        let mut second = enc.clone();
        fill(&mut second, &[(1, 3)]);
        assert_eq!(results(&second, 0), [0, 1, 1, 0, 0, 3, 0, 0, 1, 0, 0]);
        let mut third = enc.clone();
        fill(&mut third, &[(1, 3), (2, 3)]);
        assert_eq!(results(&third, 0), [0, 1, 0, 1, 0, -2, 0, 0, 2, 0, 0]);
    }

    #[test]
    fn first_strike_deathtouch_trample_and_indestructible_count() {
        let (small, big) = (creature as fn(&mut Encoded, u8, (i8, i8), i8, &[usize]), (5, 5));
        let one = |mine: &[usize], theirs: &[usize]| {
            let mut enc = Encoded::default();
            small(&mut enc, 0, (1, 1), 1, mine);
            small(&mut enc, 1, big, 5, theirs);
            enc.global = vec![0; F_GLOBAL];
            enc.global[MY_LIFE] = 20;
            action(&mut enc, KIND_ADD_BLOCK, [0, 1]);
            fill(&mut enc, &[]);
            results(&enc, 0)[..5].to_vec()
        };
        assert_eq!(one(&[DEATHTOUCH], &[]), [1, 1, 1, 0, 5]);
        assert_eq!(one(&[DEATHTOUCH, FIRST_STRIKE], &[]), [1, 0, 1, 0, 5]);
        assert_eq!(one(&[DEATHTOUCH], &[FIRST_STRIKE]), [0, 1, 0, 0, 5]);
        assert_eq!(one(&[DEATHTOUCH], &[INDESTRUCTIBLE]), [0, 1, 0, 0, 5]);
        assert_eq!(one(&[INDESTRUCTIBLE], &[TRAMPLE]), [0, 0, 0, 0, 1]);
    }
}
