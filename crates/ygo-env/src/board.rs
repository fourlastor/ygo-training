//! The cards and Life Points as a turn leaves them, and whether another play leaves the same and
//! more: what a player calls a card wasted by.
//!
//! A board is taken from the engine as the turn changes, before the next draw, so that the two ends
//! of one turn differ by what was played in it alone.  It holds how each card in use lies, exactly:
//! where, its position, its ATK and DEF, its counters and materials, and whether its effects are
//! negated.  It does not hold the zones, what an Equip Card is on, or an effect that lasts with no
//! card to show it; and it knows of no use a card has in a Graveyard, nor of a hand that is better
//! empty.  Whoever goes by it looks at how the duel goes on too.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use ygo_policies_duel::Duel;
use ygo_policies_ocgcore::wire::{location, query, status};

use crate::Result;

const ASKED: u32 =
    query::CODE | query::POSITION | query::ATTACK | query::DEFENSE | query::OVERLAY_CARD | query::COUNTERS | query::STATUS;
/// The places of a Monster Zone and of a Spell & Trap Zone, some of them empty.
const ZONES: [(u8, u32); 2] = [(location::MZONE, 7), (location::SZONE, 8)];

/// A card in use, as it lies: where, its code, its position, its ATK and DEF and whether its effects
/// are negated, and its counters.  Of a card in the hand, and of one under a monster, only the code
/// tells it from another.
type Lies = (u8, u32, [i32; 4], Vec<u32>);

/// One player's side of a board.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
struct Side {
    life: u32,
    /// The cards still its player's to use: in the hand, on the field and under a monster.
    held: Vec<Lies>,
    /// The cards in the Graveyard and banished, each with where.
    gone: Vec<(u8, u32)>,
}

/// Both players' sides, the one who goes first before the other.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Board([Side; 2]);

/// How a turn ended.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum End {
    /// The duel goes on from this.
    Left(Board),
    /// The duel ended in it: who won, where someone did.
    Over(Option<u8>),
}

/// How one end of a turn stands to another of the same turn, for a player.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Stands {
    Same,
    /// It has all the other has, and more.
    Better,
    Worse,
    /// Each has something the other lacks, or nothing here can tell.
    Apart,
}

/// How many of each of `cards` there are.
fn counted<T: Ord>(cards: impl IntoIterator<Item = T>) -> BTreeMap<T, usize> {
    let mut counts = BTreeMap::new();
    for card in cards {
        *counts.entry(card).or_default() += 1;
    }
    counts
}

fn within<T: Ord>(few: &BTreeMap<T, usize>, many: &BTreeMap<T, usize>) -> bool {
    few.iter().all(|(card, count)| many.get(card).is_some_and(|more| more >= count))
}

/// `many` without the cards of `few`.
fn less<T: Ord + Clone>(many: &BTreeMap<T, usize>, few: &BTreeMap<T, usize>) -> BTreeMap<T, usize> {
    let left = many.iter().map(|(card, count)| (card.clone(), count.saturating_sub(few.get(card).copied().unwrap_or(0))));
    left.filter(|(_, count)| *count > 0).collect()
}

impl Side {
    fn of(duel: &Duel, player: u8, life: u32) -> Result<Side> {
        let mut side = Side { life, ..Side::default() };
        let hand = duel.count(player, location::HAND.into())?;
        for at in 0..hand {
            side.held.push((location::HAND, asked(duel, player, location::HAND, at)?.ok_or(MISSING)?.code, [0; 4], Vec::new()));
        }
        for (place, zones) in ZONES {
            for at in 0..zones {
                let Some(card) = asked(duel, player, place, at)? else { continue };
                side.held.extend(card.materials.into_iter().map(|code| (location::OVERLAY, code, [0; 4], Vec::new())));
                side.held.push((place, card.code, card.lies, card.counters));
            }
        }
        for place in [location::GRAVE, location::REMOVED] {
            for at in 0..duel.count(player, place.into())? {
                side.gone.push((place, asked(duel, player, place, at)?.ok_or(MISSING)?.code));
            }
        }
        side.held.sort_unstable();
        side.gone.sort_unstable();
        Ok(side)
    }

    /// Whether the two sides differ in what has gone only by cards this one still holds: none gone
    /// here alone, and each gone in `spent` alone is held here beyond what `spent` holds.
    fn only_kept(&self, spent: &Side) -> bool {
        let (own, theirs) = (counted(&self.gone), counted(&spent.gone));
        if !within(&own, &theirs) {
            return false;
        }
        let codes = |side: &Side| counted(side.held.iter().map(|card| card.1));
        let gone = less(&theirs, &own);
        let gone = counted(gone.iter().flat_map(|((_, code), count)| std::iter::repeat_n(*code, *count)));
        within(&gone, &less(&codes(self), &codes(spent)))
    }

    /// Whether this side has all `other` has: as many Life Points, every card in use lying as it
    /// does there, and nothing gone that is not gone there.
    fn no_less(&self, other: &Side) -> bool {
        self.life >= other.life && within(&counted(&other.held), &counted(&self.held)) && self.only_kept(other)
    }
}

const MISSING: &str = "the engine names no card where it counts one";

/// What the engine tells of one card.
struct Asked {
    code: u32,
    lies: [i32; 4],
    counters: Vec<u32>,
    materials: Vec<u32>,
}

/// The card at a place, or none where it is empty: fields of a `u16` size, a `u32` flag and the
/// value.
fn asked(duel: &Duel, player: u8, place: u8, at: u32) -> Result<Option<Asked>> {
    let bytes = duel.card(ASKED, player, place.into(), at)?;
    let mut card = Asked { code: 0, lies: [0; 4], counters: Vec::new(), materials: Vec::new() };
    let mut rest = &bytes[..];
    while let Some((size, after)) = rest.split_first_chunk::<2>() {
        let size = usize::from(u16::from_le_bytes(*size));
        let field = after.get(..size).filter(|field| field.len() >= 4).ok_or("the engine's word on a card is cut short")?;
        let word = |at: usize| field.get(4 * at..4 * at + 4).map_or(0, |word| u32::from_le_bytes(word.try_into().expect("four bytes")));
        let list = || {
            let mut list: Vec<u32> = (0..word(1) as usize).map(|at| word(2 + at)).collect();
            list.sort_unstable();
            list
        };
        match word(0) {
            query::CODE => card.code = word(1),
            query::POSITION => card.lies[0] = word(1) as i32,
            query::ATTACK => card.lies[1] = word(1) as i32,
            query::DEFENSE => card.lies[2] = word(1) as i32,
            query::STATUS => card.lies[3] = i32::from(word(1) & status::DISABLED != 0),
            query::OVERLAY_CARD => card.materials = list(),
            query::COUNTERS => card.counters = list(),
            _ => {}
        }
        rest = &after[size..];
    }
    Ok((card.code != 0).then_some(card))
}

impl Board {
    /// The board of `duel` now, at these Life Points.
    pub(crate) fn of(duel: &Duel, life: [u32; 2]) -> Result<Board> {
        Ok(Board([Side::of(duel, 0, life[0])?, Side::of(duel, 1, life[1])?]))
    }

    /// Whether `player` is no worse off here than on `other`.
    fn no_worse(&self, other: &Board, player: u8) -> bool {
        let (own, theirs) = (usize::from(player), usize::from(1 - player));
        self.0[own].no_less(&other.0[own]) && other.0[theirs].no_less(&self.0[theirs])
    }
}

impl End {
    /// How this end of a turn stands to `other` for `player`.  A duel won is better than any board
    /// and one lost worse; one that ended in neither is apart from one that goes on.
    pub fn stands(&self, other: &End, player: u8) -> Stands {
        let (no_worse, no_better) = match (self, other) {
            (End::Left(own), End::Left(theirs)) => (own.no_worse(theirs, player), theirs.no_worse(own, player)),
            _ => {
                let worth = |end: &End| match end {
                    End::Over(Some(winner)) => if *winner == player { 2 } else { 0 },
                    End::Over(None) | End::Left(_) => 1,
                };
                let (own, theirs) = (worth(self), worth(other));
                if own == 1 && theirs == 1 && self != other {
                    return Stands::Apart;
                }
                (own >= theirs, theirs >= own)
            }
        };
        match (no_worse, no_better) {
            (true, true) => Stands::Same,
            (true, false) => Stands::Better,
            (false, true) => Stands::Worse,
            (false, false) => Stands::Apart,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HERO: u32 = 1;
    const TRAP: u32 = 2;

    fn side(life: u32, held: &[(u8, u32)], gone: &[u32]) -> Side {
        Side {
            life,
            held: held.iter().map(|(place, code)| (*place, *code, [0; 4], Vec::new())).collect(),
            gone: gone.iter().map(|code| (location::GRAVE, *code)).collect(),
        }
    }

    fn left(own: Side, theirs: Side) -> End {
        End::Left(Board([own, theirs]))
    }

    #[test]
    fn a_card_kept_is_more_and_one_moved_is_not() {
        let none = || side(8000, &[], &[]);
        let kept = left(side(8000, &[(location::HAND, HERO), (location::SZONE, TRAP)], &[]), none());
        let spent = left(side(8000, &[(location::HAND, HERO)], &[TRAP]), none());
        let moved = left(side(8000, &[(location::HAND, HERO), (location::HAND, TRAP)], &[]), none());
        assert_eq!(kept.stands(&spent, 0), Stands::Better);
        assert_eq!(spent.stands(&kept, 0), Stands::Worse);
        assert_eq!(kept.stands(&spent, 1), Stands::Worse);
        assert_eq!(kept.stands(&kept.clone(), 0), Stands::Same);
        assert_eq!(kept.stands(&moved, 0), Stands::Apart);
        // A card more in the hand is no gain told here where another has gone for it.
        let other = left(side(8000, &[(location::HAND, HERO), (location::HAND, 3)], &[TRAP, 4]), none());
        assert_eq!(other.stands(&spent, 0), Stands::Apart);
    }

    #[test]
    fn the_other_players_loss_is_a_gain() {
        let own = || side(8000, &[(location::MZONE, HERO)], &[]);
        let before = left(own(), side(3000, &[(location::MZONE, 7)], &[]));
        let struck = left(own(), side(2500, &[(location::MZONE, 7)], &[]));
        let destroyed = left(own(), side(3000, &[], &[7]));
        assert_eq!(struck.stands(&before, 0), Stands::Better);
        assert_eq!(destroyed.stands(&before, 0), Stands::Better);
        assert_eq!(destroyed.stands(&struck, 0), Stands::Apart);
    }

    #[test]
    fn a_duel_won_is_more_than_any_board() {
        let board = left(side(8000, &[(location::HAND, HERO)], &[]), side(100, &[], &[]));
        assert_eq!(End::Over(Some(0)).stands(&board, 0), Stands::Better);
        assert_eq!(End::Over(Some(1)).stands(&board, 0), Stands::Worse);
        assert_eq!(End::Over(None).stands(&board, 0), Stands::Apart);
        assert_eq!(End::Over(Some(0)).stands(&End::Over(Some(0)), 0), Stands::Same);
        assert_eq!(End::Over(None).stands(&End::Over(Some(1)), 0), Stands::Better);
    }
}
