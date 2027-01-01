//! What a seat that remembers works out is held to the duel as it lies ([`crate::recall`]): every
//! card it names is the other player's card there, or in their hand; it names all the kept view
//! does; and what it is shown is the view as now.
use std::collections::BTreeMap;

use ygo_policies::model::{Location, Observation};

use super::{Control, Options, SeatSetup, Setup};
use super::tests::environment;

/// The other player's cards `observation` names: those in their zones by place, those of their
/// hand counted.
fn named(observation: &Observation) -> (BTreeMap<(u8, u32), u32>, BTreeMap<u32, usize>) {
    let (mut zones, mut hand) = (BTreeMap::new(), BTreeMap::new());
    for card in observation.cards.iter().filter(|card| card.at.controller != observation.me) {
        let Some(code) = card.code else { continue };
        match card.at.location {
            Location::Hand => *hand.entry(code).or_default() += 1,
            Location::MonsterZone => drop(zones.insert((0, card.at.sequence), code)),
            Location::SpellTrapZone => drop(zones.insert((1, card.at.sequence), code)),
            _ => {}
        }
    }
    (zones, hand)
}

/// Whether all `some` names is named by `all`.
fn within(some: &Observation, all: &Observation) -> bool {
    let ((zones, hand), (every_zone, every_hand)) = (named(some), named(all));
    zones.iter().all(|(at, code)| every_zone.get(at) == Some(code))
        && hand.iter().all(|(code, copies)| every_hand.get(code).is_some_and(|all| all >= copies))
}

/// The decisions of `duels` duels, those where the seat works out more than the kept view names,
/// and the cards more: in a hand, in a zone.
fn checks(duels: u64) -> [usize; 4] {
    let environment = environment();
    let ids: Vec<String> = environment.catalog().iter().map(|entry| entry.id.clone()).collect();
    let mut counts = [0; 4];
    for duel in 0..duels {
        let pick = |step: u64| ids[((duel * step + step / 2) as usize) % ids.len()].clone();
        let mut episode = environment.start(&setup(31_007 + duel, [pick(7), pick(11)])).unwrap();
        while let Some(view) = episode.advance().unwrap().decision {
            let player = episode.pending.as_ref().expect("a decision waits").player;
            let seat = &episode.seats[player];
            let whole = seat.sight.as_ref().expect("a sight for the hidden cards").observation(player as u8, &[Vec::new(), Vec::new()]);
            let kept = seat.table.projection().observation_kept(player as u8, &*environment.db);
            let recalled = seat.table.remembered();
            let at = format!("duel {duel}, seat {player}, turn {}, answer {}", view.turn, view.answer);
            assert!(within(&recalled, &whole), "{at}: {:?} of {:?}", named(&recalled), named(&whole));
            assert!(within(&kept, &recalled), "{at}: {:?} without some of {:?}", named(&recalled), named(&kept));
            assert_eq!(seat.table.observation(), seat.table.projection().observation(player as u8, &*environment.db));
            let ((zones, hand), (kept_zones, kept_hand)) = (named(&recalled), named(&kept));
            let more = [hand.values().sum::<usize>() - kept_hand.values().sum::<usize>(), zones.len() - kept_zones.len()];
            counts[0] += 1;
            counts[1] += usize::from(more != [0, 0]);
            counts[2] += more[0];
            counts[3] += more[1];
            episode.choose(view.label.unwrap_or(0)).unwrap();
        }
    }
    counts
}

fn setup(seed: u64, decks: [String; 2]) -> Setup {
    let seat = SeatSetup { remembers: true, ..caller() };
    Setup {
        seed,
        decks,
        lists: [None, None],
        seats: [seat.clone(), seat],
        limit: 4096,
        life_points: None,
        record: None,
        keep_record: false,
        options: Options::default(),
        whole: false,
        whole_deck: 0,
        follow: false,
        hidden: true,
    }
}

fn caller() -> SeatSetup {
    SeatSetup {
        control: Control::Caller,
        policy: None,
        alone: false,
        observe: false,
        handover: false,
        chain_pass: false,
        chain_order: false,
        chain_withhold: 0,
        kept: false,
        full: false,
        sighted: false,
        count_kept: false,
        remembers: false,
        certain: false,
        cheat: None,
    }
}

#[test]
fn what_a_seat_works_out_is_so() {
    let [decisions, more, hand, zones] = checks(120);
    println!("{decisions} decisions, {more} with more than the kept view: {hand} cards of a hand, {zones} Set");
    assert!(hand > 0 && zones > 0);
}

/// A certain seat ([`SeatSetup::certain`]) is shown what it works out, and a full one that only
/// remembers it is not: where the two lie in one duel, each is shown its own.
#[test]
fn a_certain_seat_is_shown_what_it_works_out() {
    let environment = environment();
    let ids: Vec<String> = environment.catalog().iter().map(|entry| entry.id.clone()).collect();
    let (mut told, mut alike) = (0, 0);
    for duel in 0..40 {
        let pick = |step: u64| ids[((duel * step + step / 2) as usize) % ids.len()].clone();
        let certain = (duel % 2) as usize;
        let mut seats = [0, 1].map(|_| SeatSetup { full: true, remembers: true, ..caller() });
        seats[certain].certain = true;
        let setup = Setup { decks: [pick(7), pick(11)], seats, hidden: false, ..setup(31_007 + duel, [String::new(), String::new()]) };
        let mut episode = environment.start(&setup).unwrap();
        while let Some(view) = episode.advance().unwrap().decision {
            let player = episode.pending.as_ref().expect("a decision waits").player;
            let table = &episode.seats[player].table;
            let (shown, kept) = (named(&table.observation()), named(&table.projection().observation_kept(player as u8, &*environment.db)));
            let recalled = named(&table.remembered());
            assert_eq!(shown, if player == certain { recalled.clone() } else { kept.clone() });
            assert_eq!(view.cards.len(), table.observation().cards.len());
            *(if player == certain && recalled != kept { &mut told } else { &mut alike }) += 1;
            // No pilot sits beside a full seat: one answer after another, and the last where none is left to try.
            episode.choose((view.answer + view.step) % view.choices.len()).unwrap();
        }
    }
    println!("{told} decisions with a card worked out shown, {alike} others");
    assert!(told > 0);
    let alone = SeatSetup { certain: true, ..caller() };
    assert!(environment.start(&Setup { seats: [alone, caller()], ..setup(1, [ids[0].clone(), ids[1].clone()]) }).is_err());
}

/// Two thousand of the pool's duels: run on its own, in release.
#[test]
#[ignore = "two thousand duels: cargo test --release -p ygo-env works_out -- --ignored"]
fn what_a_seat_works_out_is_so_over_many_duels() {
    let [decisions, more, hand, zones] = checks(2000);
    println!("{decisions} decisions, {more} with more than the kept view: {hand} cards of a hand, {zones} Set");
}
