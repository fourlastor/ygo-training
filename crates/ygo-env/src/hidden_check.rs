//! The hidden cards' checks (experiments/2026-12-17-kept-cards-and-belief-head.md):
//! at every decision of both seats of some of the pool's duels, the cards a
//! decision tells as hidden ([`super::Event::hidden`]) are the other player's
//! cards its seat is not shown, each group's as many, each with its identity
//! in the duel with nothing hidden, whether the seat is shown the view as now
//! or what it keeps; and the seat's own decisions are the same with them or
//! without.

use std::collections::BTreeMap;

use ygo_policies::model::{CardView, Location, Observation};

use super::{Control, Hidden, Options, SeatSetup, Setup, HIDDEN_HAND, HIDDEN_MONSTERS, HIDDEN_SPELLS};

fn environment() -> super::Environment {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies");
    super::Environment::open(&root.join("vendor/BabelCdb/cards.cdb"), &root.join("vendor/CardScripts"), &root.join("decks")).unwrap()
}

fn theirs(observation: &Observation, them: u8, at: Location) -> Vec<&CardView> {
    observation.cards.iter().filter(|card| card.at.controller == them && card.at.location == at).collect()
}

fn counted(codes: impl Iterator<Item = u32>) -> BTreeMap<u32, usize> {
    let mut counted = BTreeMap::new();
    for code in codes {
        *counted.entry(code).or_default() += 1;
    }
    counted
}

/// What one decision's hidden cards get wrong, if anything.
fn wrong(shown: &Observation, whole: &Observation, hidden: &[Hidden]) -> Option<String> {
    let them = 1 - shown.me;
    for (at, group) in [(Location::Hand, HIDDEN_HAND), (Location::MonsterZone, HIDDEN_MONSTERS), (Location::SpellTrapZone, HIDDEN_SPELLS)] {
        let told: Vec<u32> = hidden.iter().filter(|card| card.group == group).map(|card| card.code).collect();
        let unnamed: Vec<&CardView> = theirs(shown, them, at).into_iter().filter(|card| card.code.is_none()).collect();
        if told.len() != unnamed.len() {
            return Some(format!("{at:?}: {} told hidden, {} not shown", told.len(), unnamed.len()));
        }
        // The identities of the cards not shown, as the duel names them: of
        // the hand, its cards less those the seat names, in any order; of a
        // zone, those at the places the seat is not told.
        let truth = match at {
            Location::Hand => {
                let mut held = counted(theirs(whole, them, at).iter().filter_map(|card| card.code));
                for code in theirs(shown, them, at).iter().filter_map(|card| card.code) {
                    match held.get_mut(&code) {
                        Some(count) if *count > 0 => *count -= 1,
                        _ => return Some(format!("the hand names {code}, which it does not hold")),
                    }
                }
                held.retain(|_, count| *count > 0);
                held
            }
            _ => counted(unnamed.iter().filter_map(|card| {
                theirs(whole, them, at).into_iter().find(|held| held.at == card.at).and_then(|held| held.code)
            })),
        };
        if counted(told.iter().copied()) != truth {
            return Some(format!("{at:?}: told {told:?}, the duel's {truth:?}"));
        }
    }
    None
}

/// Both seats callers, each shown the view as now or what it keeps, the
/// duels as the checks of the kept view deal them, each played twice, with
/// the hidden cards told and without: the problems found, and the hidden
/// cards told.
fn checks(duels: u64, kept: bool) -> (Vec<String>, usize) {
    let environment = environment();
    let ids: Vec<String> = environment.catalog().iter().map(|entry| entry.id.clone()).collect();
    let seat = SeatSetup {
        control: Control::Caller,
        policy: None,
        alone: false,
        observe: false,
        handover: false,
        chain_pass: false,
        chain_order: false,
        chain_withhold: 0,
        kept,
        full: false,
        sighted: false,
        count_kept: false,
        remembers: false,
        certain: false,
        cheat: None,
    };
    let (mut problems, mut told) = (Vec::new(), 0);
    for duel in 0..duels {
        let pick = |step: u64| ids[((duel * step + step / 2) as usize) % ids.len()].clone();
        let setup = |hidden: bool| Setup {
            seed: 12_017 + duel,
            decks: [pick(7), pick(11)],
            lists: [None, None],
            seats: [seat.clone(), seat.clone()],
            limit: 4096,
            life_points: None,
            record: None,
            keep_record: false,
            options: Options::default(),
            whole: false,
            whole_deck: 0,
            follow: false,
            hidden,
        };
        let mut episode = environment.start(&setup(true)).unwrap();
        let mut plain = environment.start(&setup(false)).unwrap();
        loop {
            let (event, alike) = (episode.advance().unwrap(), plain.advance().unwrap());
            if event.over.is_some() || alike.over.is_some() {
                if event.over.is_none() || alike.over.is_none() {
                    problems.push(format!("duel {duel}: one of the two ended"));
                }
                break;
            }
            let view = event.decision.expect("a duel of two callers stops at their decisions");
            let same = alike.decision.as_ref().map(|other| serde_json::to_value(other).unwrap()) == Some(serde_json::to_value(&view).unwrap());
            if !same || !alike.hidden.is_empty() {
                problems.push(format!("duel {duel}: the decision is another with the hidden cards told"));
                break;
            }
            let pending = episode.pending.as_ref().expect("a decision waits");
            let seat = &episode.seats[pending.player];
            let whole = seat.sight.as_ref().expect("a sight for the hidden cards").observation(pending.player as u8, &[Vec::new(), Vec::new()]);
            if let Some(problem) = wrong(&seat.table.observation(), &whole, &event.hidden) {
                problems.push(format!("duel {duel}, seat {}, turn {}: {problem}", pending.player, whole.turn));
            }
            told += event.hidden.len();
            let answer = view.label.unwrap_or(0);
            episode.choose(answer).unwrap();
            plain.choose(answer).unwrap();
        }
    }
    (problems, told)
}

#[test]
fn the_hidden_cards_told_are_those_the_seat_is_not_shown() {
    for kept in [false, true] {
        let (problems, told) = checks(4, kept);
        assert!(problems.is_empty(), "kept {kept}: {}", problems.join("\n"));
        assert!(told > 0);
    }
}

/// Some hundreds of the pool's duels: run on its own, in release.
#[test]
#[ignore = "some hundreds of duels: cargo test --release -p ygo-env hidden -- --ignored"]
fn the_hidden_cards_told_are_those_the_seat_is_not_shown_over_many_duels() {
    for kept in [false, true] {
        let (problems, told) = checks(200, kept);
        eprintln!("hidden cards, kept {kept}: {told} told over 200 duels");
        assert!(problems.is_empty(), "kept {kept}: {}", problems.join("\n"));
    }
}
