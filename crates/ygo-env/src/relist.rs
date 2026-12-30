//! The other player's hidden cards, those of another list than their own.
//!
//! The worlds a search deals ([`crate::Episode::deal`]) deal the other player's own hidden cards
//! again: a search so knows their list, which its seat does not.  Here those cards are first
//! replaced by the ones another list would hide there (`relist.cpp`): the list less every card of
//! the other player's own that is not hidden, which the seat knows.  The world is then dealt from
//! them as any other.
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;

use ygo_policies_duel::{Deck, Duel};
use ygo_policies_ocgcore::wire::{location, position, query};

use crate::Result;

extern "C" {
    fn ygo_env_printed_code(duel: *mut c_void, team: u8, location: u32, sequence: u32) -> u32;
    fn ygo_env_card_number(duel: *mut c_void, team: u8, location: u32, sequence: u32) -> u32;
    fn ygo_env_lets_go(duel: *mut c_void, team: u8, location: u32, sequence: u32, beside_set: i32) -> i32;
    fn ygo_env_list_last(duel: *mut c_void, team: u8, location: u32, sequence: u32);
    fn ygo_env_replace_hidden_card(duel: *mut c_void, team: u8, location: u32, sequence: u32, code: u32) -> i32;
}

const QUERY_IS_PUBLIC: u32 = 0x100000;
const TYPE_MONSTER: u32 = 0x1;
const TYPE_SPELL_OR_TRAP: u32 = 0x2 | 0x4;
const TYPE_FIELD: u32 = 0x80000;
/// Fusion, Ritual, Synchro, Xyz, Link: never Set from the hand.
const TYPE_NOT_SET: u32 = 0x40 | 0x80 | 0x2000 | 0x800000 | 0x4000000;
/// Fusion, Synchro, Xyz, Link: a monster of the Extra Deck.
const TYPE_EXTRA: u32 = 0x40 | 0x2000 | 0x800000 | 0x4000000;
/// The Spell & Trap Zone of a Field Spell.
const FIELD_ZONE: u32 = 5;

/// A place of the other player's with a card the seat does not know, and the code printed on it.
struct Place {
    location: u32,
    sequence: u32,
    code: u32,
}

/// The value of the field `wanted` of a card query's answer: fields of a `u16` size, a `u32`
/// flag and the value.
fn queried(bytes: &[u8], wanted: u32) -> Option<&[u8]> {
    let mut at = 0;
    while at + 6 <= bytes.len() {
        let size = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
        if size < 4 || at + 2 + size > bytes.len() {
            return None;
        }
        if u32::from_le_bytes(bytes[at + 2..at + 6].try_into().ok()?) == wanted {
            return Some(&bytes[at + 6..at + 2 + size]);
        }
        at += 2 + size;
    }
    None
}

/// The places of `player` a world deals again, as the policies' worlds list them
/// (`ygo_policies_search::worlds`): their Deck, their hand, their Set Spells and Traps and their
/// Set monsters in the zones `monsters`, but for the `known`; then, apart, their Extra Deck's.
fn places(duel: &Duel, player: u8, known: &[(u8, u32, u32)], monsters: &[u32]) -> Result<(Vec<Place>, Vec<Place>)> {
    let (deck, hand) = (u32::from(location::DECK), u32::from(location::HAND));
    let (spells, field, extra) = (u32::from(location::SZONE), u32::from(location::MZONE), u32::from(location::EXTRA));
    let hidden = |location: u32, sequence: u32, face_down: bool| -> Result<Option<Place>> {
        let bytes = duel.card(query::POSITION | QUERY_IS_PUBLIC, player, location, sequence)?;
        let code = unsafe { ygo_env_printed_code(duel.handle(), player, location, sequence) };
        if bytes.is_empty() || code == 0 || known.contains(&(player, location, sequence)) {
            return Ok(None);
        }
        let lies = queried(&bytes, query::POSITION).and_then(|value| value.first().copied()).unwrap_or(0);
        let public = queried(&bytes, QUERY_IS_PUBLIC).is_some_and(|value| value.first() != Some(&0));
        let kept = public || (face_down && u32::from(lies) & position::FACEDOWN == 0);
        Ok((!kept).then_some(Place { location, sequence, code }))
    };
    let mut main = Vec::new();
    for location in [deck, hand] {
        for sequence in 0..duel.count(player, location)? {
            main.extend(hidden(location, sequence, false)?);
        }
    }
    for sequence in 0..8 {
        main.extend(hidden(spells, sequence, true)?);
    }
    for &sequence in monsters {
        main.extend(hidden(field, sequence, true)?);
    }
    let mut others = Vec::new();
    for sequence in 0..duel.count(player, extra)? {
        others.extend(hidden(extra, sequence, true)?);
    }
    Ok((main, others))
}

/// The cards of `list` that would be hidden where `hidden`, of the player's `own` list, are: the
/// list less the cards of their own that are not hidden, each card by its `name`.
fn left(own: &[u32], hidden: &[Place], list: &[u32], name: &impl Fn(u32) -> u32) -> Result<Vec<u32>> {
    if own.len() != list.len() {
        return Err(format!("the list has {} cards and the player's own {}", list.len(), own.len()));
    }
    let mut elsewhere: HashMap<u32, usize> = HashMap::new();
    for &code in own {
        *elsewhere.entry(name(code)).or_default() += 1;
    }
    for place in hidden {
        match elsewhere.get_mut(&name(place.code)) {
            Some(count) if *count > 0 => *count -= 1,
            _ => return Err(format!("the hidden card {} is not of the player's own list", place.code)),
        }
    }
    let mut left = Vec::with_capacity(hidden.len());
    for &code in list {
        match elsewhere.get_mut(&name(code)) {
            Some(count) if *count > 0 => *count -= 1,
            _ => left.push(code),
        }
    }
    match elsewhere.into_iter().find(|(_, count)| *count > 0) {
        Some((code, _)) => Err(format!("the list does not hold the card {code} as often as it is known")),
        None => Ok(left),
    }
}

/// Which card of `stock` goes to each of `places`: the card there already where the stock has it,
/// the places of the field first, which not every card can be in (`fits`).
fn placed(places: &[Place], mut stock: Vec<u32>, name: &impl Fn(u32) -> u32, fits: &impl Fn(&Place, u32) -> bool) -> Result<Vec<u32>> {
    let anywhere = |place: &Place| [location::DECK, location::HAND, location::EXTRA].map(u32::from).contains(&place.location);
    let mut wanted: Vec<Option<u32>> = vec![None; places.len()];
    for on_the_field in [true, false] {
        for its_own in [true, false] {
            for (place, wanted) in places.iter().zip(&mut wanted) {
                if wanted.is_some() || anywhere(place) == on_the_field {
                    continue;
                }
                let found = stock.iter().position(|code| {
                    if its_own { name(*code) == name(place.code) } else { fits(place, *code) }
                });
                *wanted = found.map(|at| stock.remove(at));
            }
        }
    }
    wanted
        .into_iter()
        .zip(places)
        .map(|(code, place)| code.ok_or(format!("the list has no card left for the Set card at {:x}:{}", place.location, place.sequence)))
        .collect()
}

/// Replace the hidden cards of `player`, whose list is `own`, by those `list` would hide there:
/// how many were replaced, the cards both lists hold left as they are, or every one replaced
/// where they are to be `anew`.  `known` and `monsters` are the world's
/// ([`crate::Episode::deal`]).  An error where the list cannot be the player's by what is known,
/// or a card cannot be replaced: the duel is then not to be played on.
pub(crate) fn relist(
    duel: &mut Duel,
    player: u8,
    own: &Deck,
    list: &Deck,
    known: &[(u8, u32, u32)],
    monsters: &[u32],
    anew: bool,
) -> Result<usize> {
    let (main, extra) = places(duel, player, known, monsters)?;
    // The name a card has in the duel, which the seats are shown: the card it is a print of.
    let name = |code: u32| duel.printed(code).map_or(code, |card| if card.alias == 0 { code } else { card.alias });
    let fits = |place: &Place, code: u32| {
        let Some(card) = duel.printed(code) else { return false };
        if place.location == u32::from(location::SZONE) {
            card.kind & TYPE_SPELL_OR_TRAP != 0 && (card.kind & TYPE_FIELD != 0) == (place.sequence == FIELD_ZONE)
        } else if place.location == u32::from(location::MZONE) {
            card.kind & TYPE_MONSTER != 0 && card.kind & TYPE_NOT_SET == 0 && card.level <= 4
        } else {
            true
        }
    };
    // The engine puts a card in the Deck its kind belongs in, whichever a list names it under.
    let split = |deck: &Deck| -> (Vec<u32>, Vec<u32>) {
        let extra = |code: &u32| duel.printed(*code).is_some_and(|card| card.kind & TYPE_MONSTER != 0 && card.kind & TYPE_EXTRA != 0);
        deck.main.iter().chain(&deck.extra).copied().partition(|code| !extra(code))
    };
    let (own, list) = (split(own), split(list));
    let mut wanted = Vec::with_capacity(main.len() + extra.len());
    for (places, own, list) in [(&main, &own.0, &list.0), (&extra, &own.1, &list.1)] {
        for (place, code) in places.iter().zip(placed(places, left(own, places, list, &name)?, &name, &fits)?) {
            if anew || name(code) != name(place.code) {
                wanted.push((place.location, place.sequence, code));
            }
        }
    }
    for &(location, sequence, code) in &wanted {
        if unsafe { ygo_env_replace_hidden_card(duel.handle(), player, location, sequence, code) } != 1 {
            return Err(format!("the engine would not replace the card at {location:x}:{sequence} by {code}"));
        }
    }
    Ok(wanted.len())
}

/// The places a world of `viewer`'s deals again: those of their own Deck, and all the other
/// player's that are hidden from them, `known` and `monsters` as there.
fn dealt(duel: &Duel, viewer: u8, known: &[(u8, u32, u32)], monsters: &[u32]) -> Result<[(u8, Vec<Place>); 2]> {
    let mut own = places(duel, viewer, known, &[])?.0;
    own.retain(|place| place.location == u32::from(location::DECK));
    Ok([(viewer, own), (1 - viewer, places(duel, 1 - viewer, known, monsters)?.0)])
}

/// Whether the engine lets go of every card a world deals again.  Where it holds one, a world can
/// be dealt only if it leaves that very card where it lies.
pub(crate) fn lets_go(duel: &Duel, viewer: u8, known: &[(u8, u32, u32)], monsters: &[u32]) -> Result<bool> {
    Ok(dealt(duel, viewer, known, monsters)?.iter().all(|(player, places)| {
        let beside_set = i32::from(places.iter().any(|place| place.location == u32::from(location::MZONE)));
        places.iter().all(|place| unsafe { ygo_env_lets_go(duel.handle(), *player, place.location, place.sequence, beside_set) } == 1)
    }))
}

/// List the effects of the cards a world of `viewer`'s dealt anew by the places they are in: each
/// exchange lists the effects of its two cards last, so that their order tells the exchanges made.
pub(crate) fn even_effects(duel: &mut Duel, viewer: u8, known: &[(u8, u32, u32)], monsters: &[u32]) -> Result<()> {
    for (player, places) in dealt(duel, viewer, known, monsters)? {
        for place in places {
            unsafe { ygo_env_list_last(duel.handle(), player, place.location, place.sequence) };
        }
    }
    Ok(())
}

/// Which of the engine's cards lies at each place of the Decks, the hands and the field.
#[cfg(test)]
pub(crate) fn numbers(duel: &Duel) -> Vec<(u8, u32, u32, u32)> {
    let mut numbers = Vec::new();
    for player in 0..2 {
        for (place, size) in [(location::DECK, 60), (location::HAND, 60), (location::MZONE, 7), (location::SZONE, 8)] {
            for sequence in 0..size {
                let number = unsafe { ygo_env_card_number(duel.handle(), player, u32::from(place), sequence) };
                numbers.push((player, u32::from(place), sequence, number));
            }
        }
    }
    numbers
}

/// Put the copies of each hidden card in the order of the engine's numbers for them, among the
/// places a world of `viewer`'s deals again.  A copy the engine does not let go of stays where it
/// is.
pub(crate) fn even_copies(
    duel: &mut Duel,
    viewer: u8,
    known: &[(u8, u32, u32)],
    monsters: &[u32],
    held: &[u32],
) -> Result<()> {
    for (player, mut hidden) in dealt(duel, viewer, known, monsters)? {
        // The cards of the hand the seat knows stay where they are in every world: their copies
        // come first, or which of them lies there would tell where the others are.
        let hand = u32::from(location::HAND);
        hidden.sort_by_key(|place| !(player != viewer && place.location == hand && held.contains(&place.sequence)));
        let mut copies: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for place in hidden {
            copies.entry(place.code).or_default().push((place.location, place.sequence));
        }
        for places in copies.into_values() {
            let number = |place: &(u32, u32)| unsafe { ygo_env_card_number(duel.handle(), player, place.0, place.1) };
            let mut numbers: Vec<u32> = places.iter().map(number).collect();
            for at in 0..places.len() {
                let least = (at..places.len()).min_by_key(|other| numbers[*other]).expect("a place at least");
                if least != at && duel.swap(player, places[at], places[least])? {
                    numbers.swap(at, least);
                }
            }
        }
    }
    Ok(())
}
