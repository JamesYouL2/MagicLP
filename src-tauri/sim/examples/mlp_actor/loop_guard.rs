//! `--loop-guard`, on by default: keep a net from making the same move forever.
//!
//! A greedy net answers the same position the same way every time. When a move leads
//! back to the position it was made in, the game repeats until the engine's decision cap
//! and is scored half a point. Two kinds were found in E56's games (2026-12-26): starting
//! a spell or ability and cancelling it while paying, and activating a free ability (an
//! equip, say) again and again, each copy landing on the stack above the last.
//!
//! The rule: a move at priority is withheld once the seat has made it twice this turn and
//! the position is what it was the last time but for the seat's own additions to the
//! stack. Pass is never withheld, so something is always left. The seat uses only what it
//! may see: its own view and the mana pools.
//!
//! The first time a move is made only the move is kept. Positions are built from the
//! second time on, so a game without repeats pays next to nothing.

/// A position as one seat sees it, the stack apart: the bottom of the stack first, each
/// item with whether the seat controls it.
#[derive(Clone, Debug)]
pub struct Position<V, S> {
    pub rest: V,
    pub stack: Vec<(bool, S)>,
}

impl<V: PartialEq, S: PartialEq> Position<V, S> {
    /// Whether this is `earlier` again, give or take the seat's own additions to the stack.
    fn repeats(&self, earlier: &Self) -> bool {
        self.stack.len() >= earlier.stack.len()
            && self.stack[..earlier.stack.len()] == earlier.stack[..]
            && self.stack[earlier.stack.len()..]
                .iter()
                .all(|(own, _)| *own)
            && self.rest == earlier.rest
    }
}

/// One seat's moves this turn. `at` holds the positions from the second time on.
struct Made<P, A> {
    action: A,
    at: Vec<P>,
}

pub struct LoopGuard<V, S, A> {
    turn: u32,
    made: Vec<Made<Position<V, S>, A>>,
}

impl<V, S, A> Default for LoopGuard<V, S, A> {
    fn default() -> Self {
        Self {
            turn: 0,
            made: Vec::new(),
        }
    }
}

impl<V: PartialEq, S: PartialEq, A: PartialEq> LoopGuard<V, S, A> {
    /// Whether any offered move might be withheld, so that a position is worth building.
    pub fn suspects(&self, turn: u32, offered: &[A]) -> bool {
        self.turn == turn
            && self
                .made
                .iter()
                .any(|m| !m.at.is_empty() && offered.contains(&m.action))
    }

    /// Whether `action` was already made in this position.
    pub fn withholds(&self, turn: u32, now: &Position<V, S>, action: &A) -> bool {
        self.turn == turn
            && self
                .made
                .iter()
                .any(|m| m.action == *action && m.at.iter().any(|p| now.repeats(p)))
    }

    /// Record a move (never Pass) made at priority.
    pub fn note(&mut self, turn: u32, action: &A, position: impl FnOnce() -> Position<V, S>)
    where
        A: Clone,
    {
        if self.turn != turn {
            self.turn = turn;
            self.made.clear();
        }
        match self.made.iter_mut().find(|m| m.action == *action) {
            Some(m) => m.at.push(position()),
            None => self.made.push(Made {
                action: action.clone(),
                at: Vec::new(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Guard = LoopGuard<u32, u32, &'static str>;

    fn at(rest: u32, stack: &[(bool, u32)]) -> Position<u32, u32> {
        Position {
            rest,
            stack: stack.to_vec(),
        }
    }

    #[test]
    fn a_cancelled_cast_is_withheld_after_the_second_try() {
        let mut g = Guard::default();
        g.note(5, &"cast", || panic!("the first time needs no position"));
        assert!(!g.suspects(5, &["cast", "pass"]));
        g.note(5, &"cast", || at(1, &[]));
        assert!(g.suspects(5, &["cast", "pass"]));
        assert!(!g.suspects(5, &["pass"]));
        assert!(g.withholds(5, &at(1, &[]), &"cast"));
        assert!(!g.withholds(5, &at(1, &[]), &"other"));
    }

    #[test]
    fn a_changed_position_or_a_new_turn_allows_it_again() {
        let mut g = Guard::default();
        g.note(5, &"pump", || at(1, &[]));
        g.note(5, &"pump", || at(1, &[]));
        assert!(!g.withholds(5, &at(2, &[]), &"pump"));
        assert!(!g.withholds(6, &at(1, &[]), &"pump"));
        g.note(6, &"other", || at(1, &[]));
        assert!(!g.suspects(6, &["pump"]));
    }

    #[test]
    fn a_free_ability_piling_up_on_the_stack_is_the_same_position() {
        let mut g = Guard::default();
        g.note(5, &"equip", || at(1, &[]));
        g.note(5, &"equip", || at(1, &[(true, 10)]));
        assert!(g.withholds(5, &at(1, &[(true, 10), (true, 11)]), &"equip"));
        // Once they resolve and it is on the same creature, nothing has been learned.
        assert!(!g.withholds(5, &at(1, &[]), &"equip"));
        g.note(5, &"equip", || at(1, &[]));
        assert!(g.withholds(5, &at(1, &[(true, 12)]), &"equip"));
    }

    #[test]
    fn the_opponents_answer_is_a_change() {
        let mut g = Guard::default();
        g.note(5, &"counter", || at(1, &[(false, 10)]));
        g.note(5, &"counter", || at(1, &[(false, 10)]));
        assert!(g.withholds(5, &at(1, &[(false, 10)]), &"counter"));
        assert!(!g.withholds(5, &at(1, &[(false, 10), (false, 11)]), &"counter"));
        assert!(!g.withholds(5, &at(1, &[(false, 12)]), &"counter"));
    }

    #[test]
    fn moves_that_undo_each_other_end() {
        // Equipment swapped between two creatures for free: positions 1 and 2 alternate.
        let mut g = Guard::default();
        let mut now = 1;
        let mut moves = 0;
        while moves < 100 {
            let action = if now == 1 { "to b" } else { "to a" };
            if g.withholds(5, &at(now, &[]), &action) {
                break;
            }
            g.note(5, &action, || at(now, &[]));
            now = 3 - now;
            moves += 1;
        }
        assert_eq!(moves, 4);
    }
}
