//! Real duels on the policies' engine, cards, scripts and decks.
//!
//! The reference is the duel `policy-bench` plays: two policies seated in
//! `ygo_policies_ocgcore::Seat`, fed and answered as the bench does it,
//! with the bench's digest of every question and answer.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ygo_env::board::{End, Stands};
use ygo_env::{Control, Environment, Options, Over, SeatSetup, Setup, View};
use ygo_policies::{cards::{types, CardDatabase}, model::Location};
use ygo_policies_duel::{Core, Deck, Duel, DuelOptions, Recorded, State, Step};
use ygo_policies_ocgcore::message::{parse, Cards, Message, Offered};
use ygo_policies_ocgcore::{wire::{location, msg, position}, Seat, SqliteCards};
use ygo_policies_themes::create_seeded;

const IDLE: u8 = 1;
const BATTLE: u8 = 2;
const CHAIN: u8 = 3;
const YES_NO: u8 = 4;
const PLACE: u8 = 10;
const ATTACK_TARGET: u8 = 22;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies")
}

fn cards() -> PathBuf {
    root().join("vendor/BabelCdb/cards.cdb")
}

fn environment() -> Environment {
    Environment::open(&cards(), &root().join("vendor/CardScripts"), &root().join("decks")).unwrap()
}

/// What tells two duels apart: the digest, the winner, the turns and the answers.
type Played = (String, Option<u8>, u32, usize);

fn played(over: &Over) -> Played {
    (over.digest.clone(), over.winner, over.turns, over.decisions)
}

/// The duel of `policy-bench` with this seed, between the policies `ids`.
fn bench(environment: &Environment, seed: u64, ids: [&str; 2]) -> Played {
    bench_left(environment, seed, ids).0
}

/// The same, and the cards the engine counts in each player's hand and on their field at its end.
fn bench_left(environment: &Environment, seed: u64, ids: [&str; 2]) -> (Played, [u32; 2]) {
    let core = Core::open(None, &cards(), &root().join("vendor/CardScripts")).unwrap();
    let db: Arc<dyn CardDatabase> = Arc::new(SqliteCards::open(cards()).unwrap());
    let list = |id: &str| {
        let entry = environment.catalog().iter().find(|entry| entry.id == id).unwrap();
        Deck { main: entry.main.clone(), extra: entry.extra.clone() }
    };
    let mut duel = core.deal(&DuelOptions::seeded(seed), &[list(ids[0]), list(ids[1])]).unwrap();
    let mut seats = Vec::new();
    for (player, id) in ids.iter().enumerate() {
        let policy = create_seeded(id, db.clone(), seed + player as u64).unwrap();
        let mut seat = Seat::new(policy, db.clone(), Some(player as u8));
        seat.feed(&duel.start_message(player as u8)).unwrap();
        seats.push(seat);
    }
    let (mut decisions, mut turns, mut digest) = (0, 0u32, 0xcbf29ce484222325u64);
    loop {
        let step = duel.step().unwrap();
        let mut response = None;
        for sent in &step.messages {
            if !sent.refresh && sent.bytes[0] == msg::NEW_TURN {
                turns += 1;
            }
            for seat in seats.iter_mut() {
                if let Some(answer) = seat.feed(&sent.bytes).unwrap() {
                    for byte in sent.bytes.iter().chain(&answer) {
                        digest = (digest ^ *byte as u64).wrapping_mul(0x100000001b3);
                    }
                    response = Some(answer);
                }
            }
        }
        if let State::Over(outcome) = step.state {
            let places = [location::HAND, location::MZONE, location::SZONE];
            let left = [0, 1].map(|player| places.iter().map(|place| duel.count(player, u32::from(*place)).unwrap()).sum());
            return ((format!("{digest:016x}"), outcome.map(|outcome| outcome.winner), turns, decisions), left);
        }
        if let Some(answer) = response {
            duel.respond(&answer);
            decisions += 1;
        }
    }
}

fn seat(control: Control, alone: bool, observe: bool) -> SeatSetup {
    SeatSetup { control, policy: None, alone, observe, handover: false, chain_pass: false, chain_order: false, chain_withhold: 0, kept: false, full: false, sighted: false, count_kept: false, remembers: false, certain: false, cheat: None }
}

fn setup(seed: u64, ids: [&str; 2], seats: [SeatSetup; 2]) -> Setup {
    Setup {
        seed,
        decks: ids.map(str::to_owned),
        lists: [None, None],
        seats,
        limit: 4096,
        life_points: None,
        record: None,
        keep_record: false,
        options: Options::default(),
        whole: false,
        whole_deck: 0,
        follow: false,
        hidden: false,
    }
}

/// Run a duel to its end, answering the caller's decisions with `decide`:
/// the observed decisions, the caller's own, and how it ended.
fn play(environment: &Environment, setup: &Setup, mut decide: impl FnMut(&View) -> usize) -> (Vec<View>, Vec<View>, Over) {
    let mut episode = environment.start(setup).unwrap();
    let (mut samples, mut decisions) = (Vec::new(), Vec::new());
    loop {
        let event = episode.advance().unwrap();
        samples.extend(event.samples);
        if let Some(decision) = event.decision {
            episode.choose(decide(&decision)).unwrap();
            decisions.push(decision);
        }
        if let Some(over) = event.over {
            return (samples, decisions, over);
        }
    }
}

const DUELS: [(u64, [&str; 2]); 4] =
    [(7, ["blackwing", "monarch"]), (8, ["monarch", "blackwing"]), (11, ["heroes", "spellcaster"]), (12, ["lightsworn", "gladiator"])];

/// The pool's decks and the lists of `folder`.
fn with_lists(folder: &Path) -> Environment {
    let folders = std::env::join_paths([&root().join("decks"), folder]).unwrap();
    Environment::open(&cards(), &root().join("vendor/CardScripts"), folders.as_ref()).unwrap()
}

#[test]
fn a_themes_pilot_plays_its_lists_and_no_other_under_their_names() {
    let themes = root().join("themes");
    let environment = with_lists(&themes);
    let both = [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
    let mut generic = both.clone();
    generic.iter_mut().for_each(|seat| seat.policy = Some("generic".to_owned()));
    let ids = ["vylon-equip-beatdown", "about-turn-clowns"];
    for (seed, ids) in [(21, ids), (22, [ids[1], ids[0]]), (23, ["blackwing", ids[0]])] {
        let (_, _, over) = play(&environment, &setup(seed, ids, both.clone()), |_| unreachable!());
        assert_eq!(played(&over), bench(&environment, seed, ids), "seed {seed}, {ids:?}");
    }
    let (_, _, other) = play(&environment, &setup(21, ids, generic.clone()), |_| unreachable!());
    assert_ne!(other.digest, bench(&environment, 21, ids).0, "the theme's pilots play as the generic one does");

    // The lists of their names, each with a card less, and the one it had once more.
    let folder = std::env::temp_dir().join(format!("ygo-env-themes-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    for id in ids {
        let list = std::fs::read_to_string(themes.join(format!("{id}.ydk"))).unwrap();
        let mut lines: Vec<_> = list.lines().collect();
        let first = lines.iter().position(|line| *line == "#main").unwrap() + 1;
        let extra = lines.iter().position(|line| *line == "#extra").unwrap();
        lines[extra - 1] = lines[first];
        std::fs::write(folder.join(format!("{id}.ydk")), lines.join("\n")).unwrap();
    }
    let changed = with_lists(&folder);
    std::fs::remove_dir_all(&folder).unwrap();
    let (_, _, over) = play(&changed, &setup(21, ids, both), |_| unreachable!());
    let (_, _, same) = play(&changed, &setup(21, ids, generic), |_| unreachable!());
    assert_eq!(played(&over), played(&same));
}

#[test]
fn pilots_play_the_duel_of_the_bench() {
    let environment = environment();
    for (seed, ids) in DUELS {
        let pilots = [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
        let (samples, decisions, over) = play(&environment, &setup(seed, ids, pilots), |_| unreachable!());
        let (bench, left) = bench_left(&environment, seed, ids);
        assert_eq!(played(&over), bench, "seed {seed}, {ids:?}");
        assert_eq!(over.left, Some(left), "the cards left, seed {seed}, {ids:?}");
        assert!(samples.is_empty() && decisions.is_empty());
        assert!(over.winner.is_some());
    }
}

#[test]
fn a_caller_that_follows_its_pilot_plays_the_same_duel() {
    let environment = environment();
    let mut targets = 0;
    for (seed, ids) in DUELS {
        for caller in 0..2 {
            let mut seats = [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
            seats[caller] = seat(Control::Caller, false, false);
            let (_, decisions, over) = play(&environment, &setup(seed, ids, seats), |decision| {
                decision.label.expect("the pilot's answer is one a network may give")
            });
            assert_eq!(played(&over), bench(&environment, seed, ids), "seed {seed}, {ids:?}, caller {caller}");
            assert!(!decisions.is_empty());
            for decision in &decisions {
                assert_eq!(decision.player as usize, caller);
                assert!(decision.choices.len() > 1, "a decision with one answer is not asked");
                assert_ne!(decision.question.kind, PLACE, "the zone is the pilot's choice");
                assert!(decision.history.len() <= 32);
                // A command has no card before it; the target of an attack
                // is asked with the attacker named.
                if matches!(decision.question.kind, IDLE | BATTLE | CHAIN) {
                    assert!(decision.acting.is_none());
                }
                if decision.question.hint == ATTACK_TARGET {
                    let attacker = decision.acting.as_ref().expect("an attack target follows an attack");
                    assert!(attacker.code != 0 && attacker.card >= 0);
                    targets += 1;
                }
            }
            // Steps of one answer share its transaction, and a command opens one.
            for pair in decisions.windows(2) {
                if pair[0].answer == pair[1].answer {
                    assert_eq!(pair[0].transaction, pair[1].transaction);
                    assert_eq!(pair[0].step + 1, pair[1].step);
                } else if matches!(pair[1].question.kind, IDLE | BATTLE | CHAIN) {
                    assert!(pair[1].transaction > pair[0].transaction);
                }
            }
        }
    }
    assert!(targets > 0, "no duel asked for an attack target");
}

/// The file of the list the deck `id` plays.
fn list_file(environment: &Environment, id: &str) -> PathBuf {
    let entry = environment.catalog().iter().find(|entry| entry.id == id).unwrap();
    root().join("decks").join(format!("{}.ydk", entry.deck))
}

#[test]
fn a_list_read_from_a_file_is_played_by_its_decks_pilot() {
    let environment = environment();
    let pilots = || [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
    // Each seat's list read from its own file: the duel of the bench.
    for (seed, ids) in DUELS {
        let mut read = setup(seed, ids, pilots());
        read.lists = ids.map(|id| Some(list_file(&environment, id)));
        let (_, _, over) = play(&environment, &read, |_| unreachable!());
        assert_eq!(played(&over), bench(&environment, seed, ids), "seed {seed}, {ids:?}");
    }
    // A list no policy was written for, in Blackwing's seat: Blackwing's
    // pilot plays it, and is asked alongside a caller in the same seat.
    let variant = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/decks/darker-than-black.ydk");
    let (seed, ids) = DUELS[0];
    let mut piloted = setup(seed, ids, pilots());
    piloted.lists[0] = Some(variant.clone());
    let (_, _, over) = play(&environment, &piloted, |_| unreachable!());
    assert_ne!(over.digest, bench(&environment, seed, ids).0, "another list, another duel");
    let mut called = setup(seed, ids, [seat(Control::Caller, false, false), seat(Control::Pilot, false, false)]);
    called.lists[0] = Some(variant);
    let (_, decisions, followed) =
        play(&environment, &called, |decision| decision.label.expect("the pilot's answer is one a network may give"));
    assert_eq!(played(&followed), played(&over));
    assert!(!decisions.is_empty());
    // A list that cannot be read is told by its file.
    let mut missing = setup(seed, ids, pilots());
    missing.lists[1] = Some(root().join("decks/no such list.ydk"));
    let error = environment.start(&missing).err().expect("the list cannot be read");
    assert!(error.contains("no such list.ydk"), "{error}");
}

#[test]
fn a_folder_of_lists_adds_decks_that_the_generic_policy_pilots() {
    let folder = std::env::temp_dir().join(format!("ygo-env-lists-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let list = folder.join("game-test.ydk");
    let variant = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/decks/darker-than-black.ydk");
    std::fs::copy(variant, &list).unwrap();
    let decks = std::env::join_paths([root().join("decks"), folder.clone()]).unwrap();
    let scripts = root().join("vendor/CardScripts");
    let environment = Environment::open(&cards(), &scripts, Path::new(&decks)).unwrap();
    assert!(environment.catalog().iter().any(|entry| entry.id == "game-test"));
    let pilots = || [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
    let (seed, ids) = DUELS[0];
    // The deck by its name is its list with the generic policy in the seat.
    let by_name = setup(seed, ["game-test", ids[1]], pilots());
    let (_, _, named) = play(&environment, &by_name, |_| unreachable!());
    let mut by_list = setup(seed, ids, pilots());
    by_list.lists[0] = Some(list.clone());
    by_list.seats[0].policy = Some("generic".to_owned());
    let (_, _, listed) = play(&environment, &by_list, |_| unreachable!());
    assert_eq!(played(&named), played(&listed));
    // And the policies' decks are played as ever beside it.
    for (seed, ids) in DUELS {
        let (_, _, over) = play(&environment, &setup(seed, ids, pilots()), |_| unreachable!());
        assert_eq!(played(&over), bench(&environment, seed, ids), "seed {seed}, {ids:?}");
    }
    // A list by the name of a deck or a policy is refused.
    std::fs::copy(&list, folder.join("blackwing.ydk")).unwrap();
    let error = Environment::open(&cards(), &scripts, Path::new(&decks)).err().expect("a name taken");
    assert!(error.contains("blackwing.ydk"), "{error}");
    std::fs::remove_dir_all(&folder).unwrap();
}

/// What two reports of the same decisions have in common.
fn outline(views: &[View]) -> Vec<(usize, usize, u32, usize, Option<usize>, Option<usize>)> {
    views.iter().map(|view| (view.answer, view.step, view.transaction, view.choices.len(), view.label, view.chosen)).collect()
}

/// A turn that is watched is kept as it left the cards, before the next draw: as many in each hand
/// and on each side of the field as the episode counts at its end, and the winner where the duel
/// ended in it.
#[test]
fn a_watched_turn_is_kept_as_it_ends() {
    let (environment, cards) = (environment(), SqliteCards::open(cards()).unwrap());
    let alone = || seat(Control::Caller, true, false);
    let (mut watched, mut ended) = (0, 0);
    for seed in 1..=8 {
        let mut episode = environment.start(&setup(seed, ["blackwing", "monarch"], [alone(), alone()])).unwrap();
        let (mut kept, mut turn) = (Vec::new(), None);
        let over = loop {
            let event = episode.advance().unwrap();
            if let Some(end) = episode.turn_ended() {
                kept.push((turn.take().expect("no turn is told of unasked"), end));
            }
            let Some(view) = event.decision else { break event.over.unwrap() };
            if turn.is_none() {
                episode.watch_turn();
                assert_eq!(episode.turn_ended(), None);
                turn = Some(view.turn);
            }
            episode.choose(view.answer % view.choices.len()).unwrap();
        };
        for (turn, end) in &kept {
            let Some(counted) = over.ends.get(*turn as usize - 1) else {
                assert_eq!(*end, End::Over(over.winner));
                ended += 1;
                continue;
            };
            let told = serde_json::to_value(end).unwrap();
            for player in 0..2 {
                let side = &told["left"][player];
                // A token is no card of a Deck, and the episode does not count it.
                let token = |card: &serde_json::Value| cards.card(card[1].as_u64().unwrap() as u32).is_some_and(|card| card.kind & types::TOKEN != 0);
                let held = |places: &[u64]| side["held"].as_array().unwrap().iter().filter(|card| places.contains(&card[0].as_u64().unwrap()) && !token(card)).count() as u32;
                assert_eq!([held(&[2]), held(&[2, 4, 8])], [counted.1[player], counted.2[player]], "turn {turn} of seed {seed}, player {player}");
            }
            assert_eq!(end.stands(end, 0), Stands::Same);
            watched += 1;
        }
    }
    assert!(watched > 40 && ended > 1, "{watched} turns watched, {ended} duels ended in one");
}

#[test]
fn a_record_plays_again_with_the_same_decisions() {
    let environment = environment();
    for (seed, ids) in DUELS {
        let mut first = setup(seed, ids, [seat(Control::Pilot, false, true), seat(Control::Pilot, false, false)]);
        first.keep_record = true;
        let (samples, _, over) = play(&environment, &first, |_| unreachable!());
        assert!(!samples.is_empty());
        assert!(samples.iter().all(|sample| sample.player == 0 && sample.label == sample.chosen && sample.pilot == sample.label));

        let mut again = setup(seed, ids, [seat(Control::Record, false, true), seat(Control::Record, true, false)]);
        again.record = over.record.clone();
        let (replayed, _, end) = play(&environment, &again, |_| unreachable!());
        assert_eq!(played(&end), played(&over), "seed {seed}, {ids:?}");
        assert_eq!(end.departures, 0);
        assert_eq!(outline(&replayed), outline(&samples));
        // What the seat is shown is the same too.
        let shown = |views: &[View]| views.iter().map(|view| serde_json::to_string(view).unwrap()).collect::<Vec<_>>();
        assert_eq!(shown(&replayed), shown(&samples));
    }
}

#[test]
fn a_record_handed_over_to_a_caller_goes_on_as_the_caller_would() {
    let environment = environment();
    let follow = |decision: &View| decision.label.expect("the pilot's answer is one a network may give");
    for (seed, ids) in DUELS {
        // A caller that follows its pilot plays the duel.
        let mut first = setup(seed, ids, [seat(Control::Caller, false, false), seat(Control::Pilot, false, false)]);
        first.keep_record = true;
        let (_, asked, over) = play(&environment, &first, follow);
        // Its record without the seat's answers from its middle selection
        // on: the seat is a caller from there, and follows its pilot again.
        let middle = asked.len() / 2 + asked[asked.len() / 2..].iter().position(|decision| decision.step == 0).unwrap();
        let cut = asked[middle].answer;
        let mut record = over.record.clone().unwrap();
        let kept: Vec<serde_json::Value> = record["responses"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(at, answer)| answer[0] != 0 || *at < cut)
            .map(|(_, answer)| answer.clone())
            .collect();
        record["responses"] = kept.into();
        let mut handed = seat(Control::Record, false, false);
        handed.handover = true;
        let mut again = setup(seed, ids, [handed, seat(Control::Record, true, false)]);
        again.record = Some(record);
        let (_, later, end) = play(&environment, &again, follow);
        // The same duel, and the caller is shown from the handover on what
        // the caller was shown: its history, transactions and choices, the
        // commands it gave earlier in the turn left out as they were.
        assert_eq!(played(&end), played(&over), "seed {seed}, {ids:?}");
        let shown = |views: &[View]| views.iter().map(|view| serde_json::to_string(view).unwrap()).collect::<Vec<_>>();
        assert_eq!(shown(&later), shown(&asked[middle..]), "seed {seed}, {ids:?}");
    }
}

#[test]
fn only_a_recorded_seat_is_handed_over() {
    let environment = environment();
    let mut handed = seat(Control::Pilot, false, false);
    handed.handover = true;
    let refused = environment.start(&setup(7, ["blackwing", "monarch"], [handed, seat(Control::Pilot, false, false)]));
    assert!(refused.is_err_and(|error| error.contains("only a recorded seat")));
}

/// A card or sum selection answered as `Sequential` writes it (an `i32` 0
/// with indices of 32 bits, or 2 with indices of 8), written again as
/// EDOPro's own client writes one: an `i32` 3 and one bit a candidate.
fn as_a_client_writes_it(response: &str) -> Option<String> {
    let byte = |at: usize| u8::from_str_radix(&response[2 * at..2 * at + 2], 16).unwrap();
    let bytes: Vec<u8> = (0..response.len() / 2).map(byte).collect();
    if bytes.len() < 8 {
        return None;
    }
    let number = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let picked: Vec<usize> = match (number(0), number(4)) {
        (0, count) if bytes.len() == 8 + 4 * count => (0..count).map(|index| number(8 + 4 * index)).collect(),
        (2, count) if bytes.len() == 8 + count => bytes[8..].iter().map(|index| *index as usize).collect(),
        _ => return None,
    };
    let mut bits = vec![0u8; picked.iter().max().map_or(1, |last| last / 8 + 1)];
    for index in picked {
        bits[index / 8] |= 1 << (index % 8);
    }
    Some([3u8, 0, 0, 0].iter().chain(&bits).map(|byte| format!("{byte:02x}")).collect())
}

#[test]
fn a_record_with_a_persons_answers_plays_again() {
    // A duel a person played in EDOPro comes back with the cards of a
    // selection named by bits, where a policy names them by number.
    let environment = environment();
    let mut rewritten = 0;
    for (seed, ids) in DUELS {
        let mut first = setup(seed, ids, [seat(Control::Pilot, false, true), seat(Control::Pilot, false, true)]);
        first.keep_record = true;
        let (samples, _, over) = play(&environment, &first, |_| unreachable!());

        let mut record = over.record.clone().unwrap();
        for answer in record["responses"].as_array_mut().unwrap() {
            if let Some(written) = as_a_client_writes_it(answer[1].as_str().unwrap()) {
                answer[1] = written.into();
                rewritten += 1;
            }
        }
        let mut again = setup(seed, ids, [seat(Control::Record, false, true), seat(Control::Record, false, true)]);
        again.record = Some(record);
        let (replayed, _, end) = play(&environment, &again, |_| unreachable!());
        // The same duel, decision for decision, and the pilots beside the
        // seats find their own answers in it.  Its digest is another: it
        // holds the answers as they are written.
        assert_eq!((end.winner, end.turns, end.decisions), (over.winner, over.turns, over.decisions), "seed {seed}");
        assert_eq!(end.departures, 0);
        assert_eq!(outline(&replayed), outline(&samples));
    }
    assert!(rewritten > 20, "{rewritten} selections of cards in these duels");
}

/// An answer to `MSG_SELECT_UNSELECT_CARD` that toggles the card at
/// `index`: of the cards offered to pick, then of those already picked.
fn toggled(index: usize) -> Vec<u8> {
    [1i32.to_le_bytes(), (index as i32).to_le_bytes()].concat()
}

/// The selection the engine waits on after `step`, where it is one of
/// cards to pick and unpick.
fn unselect_prompt(step: &Step) -> Option<Cards> {
    match parse(&step.messages.last()?.bytes) {
        Ok(Message::SelectUnselect(cards)) => Some(cards),
        _ => None,
    }
}

/// The next step the engine waits on an answer at, or is over at.
fn awaited(duel: &mut Duel) -> Step {
    loop {
        let step = duel.step().unwrap();
        if !matches!(step.state, State::Running) {
            return step;
        }
    }
}

/// `record` with a person's change of mind written into it, played on the
/// engine alone: at the first selection of cards to pick and unpick where a
/// card just picked is offered back, it is unpicked and picked again, as a
/// person clicks a card twice in their client, and the duel goes on as
/// recorded.  The record so written and the place of the unpicking, or
/// `None` where the duel has no such selection.
fn changed_mind(record: &serde_json::Value) -> Option<(serde_json::Value, usize)> {
    let recorded = Recorded::from_json(record).unwrap();
    let core = Core::open(None, &cards(), &root().join("vendor/CardScripts")).unwrap();
    let mut duel = recorded.duel(&core).unwrap();
    let mut answers = recorded.responses.iter();
    let mut written: Vec<(u8, Vec<u8>)> = Vec::new();
    let (mut unpicked, mut picked) = (None, None);
    loop {
        let step = awaited(&mut duel);
        if matches!(step.state, State::Over(_)) {
            break;
        }
        let asked = unselect_prompt(&step);
        if let (None, Some((player, card)), Some(cards)) = (unpicked, picked, &asked) {
            let card: Offered = card;
            if let Some(back) = cards.fixed.iter().position(|other| *other == card) {
                let unpick = toggled(cards.cards.len() + back);
                duel.respond(&unpick);
                unpicked = Some(written.len());
                written.push((player, unpick));
                let again = unselect_prompt(&awaited(&mut duel)).expect("the selection is asked again");
                let index = again.cards.iter().position(|other| *other == card).expect("the card is offered again");
                let pick = toggled(index);
                duel.respond(&pick);
                written.push((player, pick));
                // The engine asks again what it asked after the first pick,
                // which the record answers.
                continue;
            }
        }
        let (player, answer) = answers.next().expect("the record answers every question");
        picked = match &asked {
            Some(cards) if unpicked.is_none() => (0..cards.cards.len())
                .find(|index| toggled(*index) == *answer)
                .map(|index| (*player, cards.cards[index])),
            _ => None,
        };
        duel.respond(answer);
        written.push((*player, answer.clone()));
    }
    let at = unpicked?;
    let mut changed = record.clone();
    changed["responses"] = written
        .iter()
        .map(|(player, answer)| {
            serde_json::json!([player, answer.iter().map(|byte| format!("{byte:02x}")).collect::<String>()])
        })
        .collect();
    Some((changed, at))
}

#[test]
fn a_record_with_a_card_a_person_unpicked_plays_again() {
    let environment = environment();
    let mut changed = 0;
    for (seed, ids) in DUELS {
        let mut first = setup(seed, ids, [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)]);
        first.keep_record = true;
        let (_, _, over) = play(&environment, &first, |_| unreachable!());
        let Some((record, at)) = changed_mind(over.record.as_ref().unwrap()) else { continue };
        changed += 1;
        // Recorded seats with no pilot beside them: the unpicking, which no
        // choice leads to, is given to the engine as recorded, and the duel
        // is the same, two answers longer.
        let mut again = setup(seed, ids, [seat(Control::Record, true, true), seat(Control::Record, true, true)]);
        again.record = Some(record.clone());
        let (_, _, end) = play(&environment, &again, |_| unreachable!());
        assert_eq!((end.winner, end.turns, end.decisions), (over.winner, over.turns, over.decisions + 2), "seed {seed}");
        // A seat with its pilot beside it, kept in step with every answer,
        // still refuses it.
        let player = record["responses"][at][0].as_u64().unwrap() as usize;
        let mut seats = [seat(Control::Record, true, false), seat(Control::Record, true, false)];
        seats[player] = seat(Control::Record, false, false);
        let mut piloted = setup(seed, ids, seats);
        piloted.record = Some(record);
        let mut episode = environment.start(&piloted).unwrap();
        let refused = loop {
            match episode.advance() {
                Err(error) => break error,
                Ok(event) => assert!(event.over.is_none(), "seed {seed}: a seat with a pilot took the unpicking"),
            }
        };
        assert!(refused.contains("does not fit"), "seed {seed}: {refused}");
    }
    assert!(changed > 0, "a selection of these duels offers a card picked back");
}

/// The flags of every field of a location's query, as the engine writes
/// one: a `u32` size, then each card's fields, each a `u16` size, a `u32`
/// flag and its value, closed by `QUERY_END`; an empty place a lone `u16` 0.
fn fields_of(zone: &[u8]) -> Vec<u32> {
    let (mut flags, mut at) = (Vec::new(), 4);
    while at + 2 <= zone.len() {
        let size = u16::from_le_bytes([zone[at], zone[at + 1]]) as usize;
        at += 2;
        if size == 0 {
            continue;
        }
        flags.push(u32::from_le_bytes(zone[at..at + 4].try_into().unwrap()));
        at += size;
    }
    flags
}

fn unhex(written: &str) -> Vec<u8> {
    (0..written.len()).step_by(2).map(|at| u8::from_str_radix(&written[at..at + 2], 16).unwrap()).collect()
}

/// The message a duel's server sends `player` before the duel begins, for
/// the deal of `policy-bench` with this seed.
fn start_message(environment: &Environment, seed: u64, ids: [&str; 2], player: u8) -> Vec<u8> {
    let core = Core::open(None, &cards(), &root().join("vendor/CardScripts")).unwrap();
    let list = |id: &str| {
        let entry = environment.catalog().iter().find(|entry| entry.id == id).unwrap();
        Deck { main: entry.main.clone(), extra: entry.extra.clone() }
    };
    let duel = core.deal(&DuelOptions::seeded(seed), &[list(ids[0]), list(ids[1])]).unwrap();
    duel.start_message(player)
}

#[test]
fn an_outside_seat_answered_by_its_pilot_plays_the_pilots_duel() {
    let environment = environment();
    let db: Arc<dyn CardDatabase> = Arc::new(SqliteCards::open(cards()).unwrap());
    for (seed, ids) in DUELS {
        let pilots = setup(seed, ids, [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)]);
        let (_, _, theirs) = play(&environment, &pilots, |_| unreachable!());
        for outside in 0..2usize {
            let mut seats = [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
            seats[outside] = seat(Control::Outside, true, false);
            let mut episode = environment.start(&setup(seed, ids, seats)).unwrap();
            // Outside the episode, the pilot of the seat's deck, seeded as the
            // episode seeds it, told only what the seat is handed: the
            // messages, the board before the prompt, as a client is sent it,
            // and the prompt.
            let policy = create_seeded(ids[outside], db.clone(), seed + outside as u64).unwrap();
            let mut pilot = Seat::new(policy, db.clone(), Some(outside as u8));
            pilot.feed(&start_message(&environment, seed, ids, outside as u8)).unwrap();
            let (mut prompts, mut redacted) = (0, 0);
            let over = loop {
                let event = episode.advance().unwrap();
                assert!(event.decision.is_none());
                if let Some(request) = event.outside {
                    prompts += 1;
                    assert_eq!(request.player as usize, outside);
                    let messages: Vec<Vec<u8>> = request.messages.iter().map(|message| unhex(message)).collect();
                    let (prompt, before) = messages.split_last().expect("a prompt ends what the seat is handed");
                    for message in before {
                        assert!(pilot.feed(message).unwrap().is_none(), "seed {seed}: one prompt at a time");
                    }
                    for (key, zone) in &request.zones {
                        let (player, place) = key.split_once(',').unwrap();
                        let (player, place) = (player.parse::<u8>().unwrap(), place.parse::<u8>().unwrap());
                        let bytes = unhex(zone);
                        if place == 1 {
                            // A Deck is shown by its size alone, even the seat's own.
                            redacted += 1;
                            assert!(!fields_of(&bytes).contains(&1), "seed {seed}: a card of a Deck named");
                            continue;
                        }
                        let mut update = vec![msg::UPDATE_DATA, player, place];
                        update.extend_from_slice(&bytes);
                        assert!(pilot.feed(&update).unwrap().is_none());
                    }
                    let answer = pilot.feed(prompt).unwrap().expect("the pilot answers its seat's prompt");
                    episode.answer(&answer).unwrap();
                }
                if let Some(over) = event.over {
                    break over;
                }
            };
            assert!(prompts > 20 && redacted == 2 * prompts, "seed {seed}: {prompts} prompts");
            assert_eq!(played(&over), played(&theirs), "seed {seed}, {ids:?}, outside seat {outside}");
        }
    }
}

#[test]
fn an_outside_seat_is_answered_only_at_its_prompt() {
    let environment = environment();
    let mut episode = environment
        .start(&setup(7, ["blackwing", "monarch"], [seat(Control::Outside, true, false), seat(Control::Pilot, false, false)]))
        .unwrap();
    let refused = episode.choose(0);
    assert!(refused.is_err());
    assert!(episode.answer(&[0, 0, 0, 0]).is_err_and(|error| error.contains("no outside seat's prompt")));
    let event = episode.advance().unwrap();
    assert!(event.outside.is_some() && event.decision.is_none());
    // A caller's choice is no answer to it, and the duel waits for one.
    assert!(episode.choose(0).is_err());
    assert!(episode.advance().is_err_and(|error| error.contains("not been answered")));
}

#[test]
fn a_record_shows_where_it_left_the_pilot() {
    let environment = environment();
    for (seed, ids) in DUELS {
        // A caller that follows its pilot, except at its tenth command.
        let mut first = setup(seed, ids, [seat(Control::Caller, false, false), seat(Control::Pilot, false, false)]);
        first.keep_record = true;
        let (mut commands, mut left) = (0, None);
        let (_, _, over) = play(&environment, &first, |decision| {
            let label = decision.label.expect("the pilot's answer is one a network may give");
            if matches!(decision.question.kind, IDLE | BATTLE | CHAIN) {
                commands += 1;
                if commands == 10 {
                    left = Some(decision.answer);
                    return (label + 1) % decision.choices.len();
                }
            }
            label
        });
        let left = left.expect("the duel has ten commands");

        let mut again = setup(seed, ids, [seat(Control::Record, false, true), seat(Control::Record, true, false)]);
        again.record = over.record.clone();
        let (samples, _, end) = play(&environment, &again, |_| unreachable!());
        assert_eq!(played(&end), played(&over), "seed {seed}, {ids:?}");
        assert_eq!(end.departures, 1);
        let departed: Vec<&View> = samples.iter().filter(|sample| sample.label != sample.pilot).collect();
        assert_eq!(departed.len(), 1);
        assert_eq!((departed[0].answer, departed[0].step), (left, 0));
        assert!(departed[0].pilot.is_some());
    }
}

/// The policies' scripts with that of Blackwing - Sirocco the Dawn made to
/// fail from the 20th call of any of its functions on: the card plays as
/// written until then, which comes at one point of a seeded duel.  A folder
/// of links under the tests' own, the failing script at its root, which the
/// engine reads before `official/`.
fn scripts_failing_at_sirocco() -> PathBuf {
    let scripts = root().join("vendor/CardScripts");
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("a-script-that-fails");
    if folder.exists() {
        std::fs::remove_dir_all(&folder).unwrap();
    }
    std::fs::create_dir_all(&folder).unwrap();
    for entry in std::fs::read_dir(&scripts).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "lua") {
            std::os::unix::fs::symlink(&path, folder.join(path.file_name().unwrap())).unwrap();
        }
    }
    for kept in ["official", "pre-errata"] {
        std::os::unix::fs::symlink(scripts.join(kept), folder.join(kept)).unwrap();
    }
    let script = std::fs::read_to_string(scripts.join("official/c75498415.lua")).unwrap();
    let failing = "
local calls = 0
for name, f in pairs(s) do
	if type(f) == \"function\" and name ~= \"initial_effect\" then
		s[name] = function(...)
			calls = calls + 1
			if calls >= 20 then error(\"a script that fails, for a test\") end
			return f(...)
		end
	end
end
";
    std::fs::write(folder.join("c75498415.lua"), script + failing).unwrap();
    folder
}

#[test]
fn a_duel_whose_card_script_fails_ends_cut_off_with_what_failed_and_its_record() {
    let pilots = [seat(Control::Pilot, false, false), seat(Control::Pilot, false, false)];
    let duel = setup(7, ["blackwing", "monarch"], pilots);
    // As written, the duel ends and reports nothing.
    let (_, _, over) = play(&environment(), &duel, |_| 0);
    assert!(over.failure.is_none() && over.record.is_none());
    // With Sirocco's script failing it is cut off, as the limit cuts a duel
    // off, with the engine's error and the record of the duel so far.
    let scripts = scripts_failing_at_sirocco();
    let failing = Environment::open(&cards(), &scripts, &root().join("decks")).unwrap();
    let (_, _, over) = play(&failing, &duel, |_| 0);
    assert!(over.limit && over.winner.is_none());
    let failure = over.failure.expect("what the engine reported");
    assert!(failure.contains("c75498415.lua") && failure.contains("a script that fails, for a test"), "{failure}");
    let record = Recorded::from_json(&over.record.expect("the duel's record")).unwrap();
    assert!(over.decisions > 0, "the script fails in the course of the duel");
    assert_eq!(record.responses.len(), over.decisions);
    // The record plays the duel again to the same failure, on the same scripts.
    let core = Core::open(None, &cards(), &scripts).unwrap();
    let mut answers = 0;
    let again = core.replay(&record, None, &mut |shown| {
        if let ygo_policies_duel::Replayed::Answer(..) = shown {
            answers += 1;
        }
    });
    assert_eq!(answers, over.decisions);
    assert_eq!(again, Err(failure));
}

/// A seat answering at random from a seed of its own.
fn at_random(seed: u64) -> impl FnMut(&View) -> usize {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |decision| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % decision.choices.len() as u64) as usize
    }
}

#[test]
fn a_card_worth_two_tributes_pays_them_alone() {
    // game-0379's Flame Ruler counts as two tributes for a FIRE monster, which
    // the engine takes alone. Counted one tribute a card, where it was the only
    // monster to tribute the selection had no answer, and this duel, at random
    // from seed 8, was cut off at it after 136 answers. Paid by the cards'
    // tribute values, it goes on past it to its end.
    let games = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/decks/games");
    let decks = std::env::join_paths([root().join("decks"), games]).unwrap();
    let scripts = root().join("vendor/CardScripts");
    let environment = Environment::open(&cards(), &scripts, Path::new(&decks)).unwrap();
    let callers = [seat(Control::Caller, true, false), seat(Control::Caller, true, false)];
    let duel = setup(8, ["game-0379", "game-0379"], callers);
    let (_, _, over) = play(&environment, &duel, at_random(8));
    assert_eq!(over.failure, None);
    assert!(over.decisions > 136, "{} answers", over.decisions);
}

/// Blackwing against Monarch between two callers, every decision answered at
/// random from one seed, a world dealt from `world` at seat 0's first Main
/// Phase command of the duel's third turn: whether it was dealt, and how the
/// duel ended, played on in it or, where it could not be dealt, there.
fn dealt_on_the_third_turn(environment: &Environment, world: u64) -> (bool, Over) {
    let caller = || seat(Control::Caller, false, false);
    let mut episode = environment.start(&setup(7, ["blackwing", "monarch"], [caller(), caller()])).unwrap();
    let mut decide = at_random(5);
    let mut dealt = false;
    loop {
        let event = episode.advance().unwrap();
        if let Some(over) = event.over {
            assert!(dealt, "the duel ended before its third turn");
            return (true, over);
        }
        let decision = event.decision.unwrap();
        if !dealt && decision.player == 0 && decision.question.kind == IDLE && decision.turn >= 3 {
            if !episode.deal(world).unwrap() {
                let over = episode.advance().unwrap().over.expect("a duel whose world cannot be dealt ends");
                return (false, over);
            }
            dealt = true;
        }
        episode.choose(decide(&decision)).unwrap();
    }
}

#[test]
fn a_world_dealt_from_a_seed_plays_the_same_duel_every_time_and_other_seeds_others() {
    let environment = environment();
    let (dealt, once) = dealt_on_the_third_turn(&environment, 3);
    assert!(dealt);
    assert_eq!(once.failure, None);
    assert_eq!(played(&dealt_on_the_third_turn(&environment, 3).1), played(&once));
    // Of the other worlds, those dealt play other duels; one the engine
    // cannot deal (here it refuses to move a card a world would move) ends
    // there, unanswered, with why as its failure.
    let (mut others, mut undealt) = (Vec::new(), 0);
    for world in 4..10 {
        match dealt_on_the_third_turn(&environment, world) {
            (true, over) => {
                assert_eq!(over.failure, None);
                others.push(played(&over));
            }
            (false, over) => {
                let failure = over.failure.expect("a world not dealt is a failure");
                assert!(failure.starts_with("a world cannot be dealt: "), "{failure}");
                undealt += 1;
            }
        }
    }
    assert!(others.len() >= 2, "{undealt} of six worlds not dealt");
    assert!(others.iter().any(|other| *other != played(&once)), "every world plays the same duel");
}

#[test]
fn a_world_dealt_takes_its_answer_where_a_card_outlives_its_own_destruction() {
    // Earthbound Immortal Ccarayhua, Tribute Summoned with Hardened Armed
    // Dragon, cannot be destroyed by card effects: with no face-up Field
    // Spell it outlives its own destruction, which the engine queues again at
    // every adjustment.  A world dealt while a decision waits must leave that
    // to the duel.  The exchange of hidden cards once made the adjustment
    // itself, and the destruction queued ran before the decision once it was
    // answered, writing over the answer: a Main or Battle Phase command was
    // taken for the first Normal Summon or activation it offers, or refused
    // where it offers none (a network search stopped there on 2026-12-12).
    // Seat 0 answers at random; each of its decisions of the kinds a search
    // deals from is answered first in a world dealt again, then played on in
    // the game's own.
    const CCARAYHUA: u32 = 79798060;
    const NEO_SPACE: u32 = 42015635;
    let (monsters, spells) = (ygo_env::view::location(Location::MonsterZone), ygo_env::view::location(Location::SpellTrapZone));
    let games = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/decks/games");
    let decks = std::env::join_paths([root().join("decks"), games]).unwrap();
    let environment = Environment::open(&cards(), &root().join("vendor/CardScripts"), Path::new(&decks)).unwrap();
    let caller = || seat(Control::Caller, false, false);
    let mut episode = environment.start(&setup(15, ["game-0104", "game-0292"], [caller(), caller()])).unwrap();
    let mut decide = at_random(15);
    let (mut decisions, mut outlived) = (0u64, 0);
    loop {
        let event = episode.advance().unwrap();
        if let Some(over) = event.over {
            assert_eq!(over.failure, None);
            break;
        }
        let decision = event.decision.unwrap();
        decisions += 1;
        let answer = decide(&decision);
        if decision.player == 0 && decision.step == 0 && [IDLE, BATTLE, CHAIN, YES_NO].contains(&decision.question.kind) {
            let saved = episode.save().unwrap();
            if episode.deal(15_000 + decisions).unwrap() {
                // Neo Space is the only Field Spell of either deck.
                let face_up = |code: u32, location: u8| {
                    decision.cards.iter().any(|card| {
                        card.code == code && card.location == location && u32::from(card.position) & position::FACEUP != 0
                    })
                };
                if face_up(CCARAYHUA, monsters) && !face_up(NEO_SPACE, spells) {
                    outlived += 1;
                }
                episode.choose(answer).unwrap();
                if let Err(error) = episode.advance() {
                    panic!("decision {decisions}, answer {answer} of {}, in a world dealt: {error}", decision.choices.len());
                }
            }
            episode.restore(&saved).unwrap();
        }
        episode.choose(answer).unwrap();
    }
    assert!(outlived > 0, "Ccarayhua never outlived its destruction at a decision dealt from");
}

#[test]
fn a_world_is_dealt_only_from_a_callers_decision_that_waits() {
    let environment = environment();
    let caller = || seat(Control::Caller, false, false);
    let mut episode = environment.start(&setup(7, ["blackwing", "monarch"], [caller(), caller()])).unwrap();
    assert!(episode.deal(3).is_err());
    assert!(episode.advance().unwrap().decision.is_some());
    episode.choose(0).unwrap();
    assert!(episode.deal(3).is_err());
}

/// Blackwing against Monarch between two callers with their pilots
/// alongside, as a search seats them, every decision answered at random
/// from one seed up to seat 0's first Main Phase command of the duel's third
/// turn: the episode there, and the answers that brought it there.
fn at_the_third_turn(environment: &Environment) -> (ygo_env::Episode<'_>, Vec<usize>, View) {
    let caller = || seat(Control::Caller, false, false);
    let mut episode = environment.start(&setup(7, ["blackwing", "monarch"], [caller(), caller()])).unwrap();
    let mut decide = at_random(5);
    let mut given = Vec::new();
    loop {
        let event = episode.advance().unwrap();
        assert!(event.over.is_none(), "the duel ended before its third turn");
        let decision = event.decision.unwrap();
        if decision.player == 0 && decision.question.kind == IDLE && decision.turn >= 3 {
            return (episode, given, decision);
        }
        let answer = decide(&decision);
        episode.choose(answer).unwrap();
        given.push(answer);
    }
}

/// From a decision that waits: `answer` given, in `world` dealt where there
/// is one, then every decision at random from `seed`, to the duel's end.
fn branch(episode: &mut ygo_env::Episode<'_>, answer: usize, world: Option<u64>, seed: u64) -> Played {
    if let Some(world) = world {
        if !episode.deal(world).unwrap() {
            return played(&episode.advance().unwrap().over.expect("a duel whose world cannot be dealt ends"));
        }
    }
    episode.choose(answer).unwrap();
    let mut decide = at_random(seed);
    loop {
        let event = episode.advance().unwrap();
        if let Some(over) = event.over {
            return played(&over);
        }
        episode.choose(decide(&event.decision.unwrap())).unwrap();
    }
}

#[test]
fn a_decision_saved_plays_on_as_the_duel_played_again_to_it() {
    // A search plays a decision's answers on from it one after another in
    // the one duel, going back to it each time (`Episode::save`,
    // `Episode::restore`), where it played each in a duel of its own, played
    // again to the decision by its answers. Each branch must end as there,
    // digest for digest, in the game's own world and in worlds dealt again.
    let environment = environment();
    let (mut episode, given, decision) = at_the_third_turn(&environment);
    let saved = episode.save().unwrap();
    let answers = decision.choices.len();
    let branches: Vec<(usize, Option<u64>, u64)> =
        (0..answers.min(3)).flat_map(|answer| [(answer, None, 11), (answer, Some(3), 12), (answer, Some(4), 13)]).collect();
    let mut ends = Vec::new();
    for (index, &(answer, world, seed)) in branches.iter().enumerate() {
        if index > 0 {
            episode.restore(&saved).unwrap();
        }
        ends.push(branch(&mut episode, answer, world, seed));
    }
    for (&(answer, world, seed), end) in branches.iter().zip(&ends) {
        let (mut again, again_given, _) = at_the_third_turn(&environment);
        assert_eq!(again_given, given);
        assert_eq!(&branch(&mut again, answer, world, seed), end, "answer {answer}, world {world:?}");
    }
    assert!(ends.iter().any(|end| *end != ends[0]), "every branch played the same duel");
    // Gone back once more, the duel goes on as the game itself does.
    episode.restore(&saved).unwrap();
    let (mut game, _, _) = at_the_third_turn(&environment);
    assert_eq!(branch(&mut episode, 0, None, 99), branch(&mut game, 0, None, 99));
}

#[test]
fn an_episode_is_saved_only_at_a_callers_decision_that_waits() {
    let environment = environment();
    let caller = || seat(Control::Caller, false, false);
    let mut episode = environment.start(&setup(7, ["blackwing", "monarch"], [caller(), caller()])).unwrap();
    assert!(episode.save().is_err());
    assert!(episode.advance().unwrap().decision.is_some());
    episode.choose(0).unwrap();
    assert!(episode.save().is_err());
}

/// A duel whose seats are both shown all a player can tell, each with the
/// same decision with nothing hidden beside.
fn full(seed: u64, ids: [&str; 2]) -> Setup {
    let caller = || SeatSetup { full: true, ..seat(Control::Caller, false, false) };
    Setup { whole: true, keep_record: true, ..setup(seed, ids, [caller(), caller()]) }
}

/// Play on from a decision that waits, `answer` given and every other at
/// random from `seed`: the decisions as they are shown, and the duel's end.
fn shown_from(episode: &mut ygo_env::Episode<'_>, answer: Option<usize>, seed: u64) -> (Vec<serde_json::Value>, Over) {
    let mut decide = at_random(seed);
    let mut shown = Vec::new();
    if let Some(answer) = answer {
        episode.choose(answer).unwrap();
    }
    loop {
        let event = episode.advance().unwrap();
        if let Some(over) = event.over {
            return (shown, over);
        }
        let (decision, whole) = (event.decision.unwrap(), event.whole.unwrap());
        episode.choose(decide(&decision)).unwrap();
        // No pilot is asked beside the seat, and what it is told is told of
        // the decision with nothing hidden as well.
        assert!(decision.told.is_some() && whole.told.is_some());
        assert_eq!((decision.label, decision.pilot), (None, None));
        shown.extend([&decision, &whole].map(|view| serde_json::to_value(view).unwrap()));
    }
}

/// The zones of their own field that a duel's record has the players' cards go
/// to: how many of them were the first free, and how many others.
fn zones(record: &serde_json::Value) -> [usize; 2] {
    let record = Recorded::from_json(record).unwrap();
    let core = Core::open(None, &cards(), &root().join("vendor/CardScripts")).unwrap();
    let mut duel = record.duel(&core).unwrap();
    let mut answers = record.responses.iter();
    let mut found = [0; 2];
    loop {
        let step = duel.step().unwrap();
        match step.state {
            State::Over(_) => return found,
            State::Running => continue,
            State::Awaiting => {}
        }
        let (responder, answer) = answers.next().unwrap();
        for sent in &step.messages {
            let Ok(Message::SelectPlace { blocked, .. }) = parse(&sent.bytes) else { continue };
            // The answer names a side, a row and a zone; a bit of the
            // question's mask is a zone no card can go to.
            if answer.len() == 3 && answer[0] == *responder {
                let row = if answer[1] == 4 { 0 } else { 8 };
                let first = (0..5).find(|zone| blocked & (1 << (row + zone)) == 0);
                found[usize::from(first != Some(u32::from(answer[2])))] += 1;
            }
        }
        duel.respond(answer);
    }
}

#[test]
fn a_seat_shown_all_a_player_can_tell_draws_its_own_zones_and_plays_the_same_again() {
    let environment = environment();
    let mut placed = [0; 2];
    for (seed, ids) in DUELS {
        let duel = full(seed, ids);
        let (shown, over) = shown_from(&mut environment.start(&duel).unwrap(), None, seed);
        assert_eq!(over.failure, None);
        assert!(shown.len() > 20, "{} decisions", shown.len() / 2);
        // The same again, and where a setup leaves the zones to its networks.
        let theirs = Setup { options: Options { delegate_placement: false, ..Options::default() }, ..duel };
        let (again, repeated) = shown_from(&mut environment.start(&theirs).unwrap(), None, seed);
        assert_eq!(played(&over), played(&repeated));
        assert_eq!(shown, again);
        // The record holds the zones drawn: played again, it is the duel.
        let record = over.record.clone().unwrap();
        let replay = Setup { record: Some(record.clone()), ..setup(seed, ids, [seat(Control::Record, true, false), seat(Control::Record, true, false)]) };
        assert_eq!(played(&play(&environment, &replay, |_| unreachable!()).2), played(&over));
        let found = zones(&record);
        placed = [placed[0] + found[0], placed[1] + found[1]];
    }
    // Drawn from all the free zones, most cards do not lie in the first.
    assert!(placed[1] > placed[0] && placed[0] > 0, "{placed:?} cards in the first free zone, and in others");
}

#[test]
fn a_seat_shown_all_a_player_can_tell_goes_back_to_a_saved_decision_with_what_it_kept() {
    let environment = environment();
    let mut episode = environment.start(&full(7, ["blackwing", "monarch"])).unwrap();
    let mut decide = at_random(5);
    // A decision of the duel's middle where a world can be dealt, which it
    // cannot of a monster that was Set and touched since.
    let mut taken = 0;
    let saved = loop {
        let decision = episode.advance().unwrap().decision.expect("a world can be dealt at one of the duel's decisions");
        taken += 1;
        if taken > 30 {
            let saved = episode.save().unwrap();
            let dealt = episode.deal(3).unwrap();
            episode.restore(&saved).unwrap();
            if dealt {
                break saved;
            }
        }
        episode.choose(decide(&decision)).unwrap();
    };
    let (first, over) = shown_from(&mut episode, Some(0), 11);
    assert!(first.len() > 20, "{} decisions", first.len() / 2);
    // Played on in another way, and in a world dealt again, in between.
    episode.restore(&saved).unwrap();
    let (other, _) = shown_from(&mut episode, Some(0), 12);
    assert_ne!(first, other);
    episode.restore(&saved).unwrap();
    assert!(episode.deal(3).unwrap());
    shown_from(&mut episode, Some(0), 11);
    episode.restore(&saved).unwrap();
    let (again, repeated) = shown_from(&mut episode, Some(0), 11);
    assert_eq!(first, again);
    assert_eq!(played(&over), played(&repeated));
}

#[test]
fn a_recorded_seat_shown_more_than_a_pilot_is_shown_what_the_caller_was_and_goes_on_as_it_would() {
    let environment = environment();
    // But for the answers a duel played again knows of.
    let shown = |views: &[View]| {
        let mut views: Vec<_> = views.iter().map(|view| serde_json::to_value(view).unwrap()).collect();
        views.iter_mut().for_each(|view| ["label", "chosen", "pilot"].iter().for_each(|own| view[*own] = serde_json::Value::Null));
        views
    };
    for ((seed, ids), full) in DUELS.into_iter().flat_map(|duel| [(duel, false), (duel, true)]) {
        let name = format!("seed {seed}, {ids:?}, full {full}");
        let more = |control, observe, handover| SeatSetup { kept: !full, full, handover, ..seat(control, true, observe) };
        let caller = more(Control::Caller, false, false);
        let mut first = setup(seed, ids, [caller.clone(), caller]);
        first.keep_record = true;
        let (_, _, over) = play(&environment, &first, at_random(seed));
        // Read whole: what each seat was shown, with the answer it gave.  A
        // record tells the cards picked for a sum and not in which order, so
        // the callers play the duel again by the answers it is read by.
        let recorded = more(Control::Record, true, true);
        let mut again = setup(seed, ids, [recorded.clone(), recorded]);
        again.record = over.record.clone();
        let (samples, _, end) = play(&environment, &again, |_| unreachable!());
        assert_eq!(played(&end), played(&over), "{name}");
        let given: Vec<usize> = samples.iter().map(|view| view.chosen.unwrap()).collect();
        let mut answers = given.iter();
        let (_, asked, end) = play(&environment, &first, |_| *answers.next().unwrap());
        assert_eq!(played(&end), played(&over), "{name}");
        assert_eq!(shown(&samples), shown(&asked), "{name}");
        // Its record cut at a selection of the middle: both seats are callers
        // from there, shown what they were, the zones they draw the same.
        let middle = asked.len() / 2 + asked[asked.len() / 2..].iter().position(|decision| decision.step == 0).unwrap();
        let record = again.record.as_mut().unwrap();
        record["responses"].as_array_mut().unwrap().truncate(asked[middle].answer);
        let mut left = given[middle..].iter();
        let (_, later, end) = play(&environment, &again, |_| *left.next().unwrap());
        assert_eq!(played(&end), played(&over), "{name}");
        assert_eq!(shown(&later), shown(&asked[middle..]), "{name}");
    }
}

#[test]
fn neither_a_pilots_seat_nor_an_outside_one_is_shown_more_than_a_pilot() {
    let environment = environment();
    for seat in [seat(Control::Pilot, false, false), seat(Control::Outside, true, false)] {
        for (kept, full) in [(true, false), (false, true)] {
            let refused = SeatSetup { kept, full, ..seat.clone() };
            let control = seat.control;
            let duel = setup(7, ["blackwing", "monarch"], [refused, at_a_pilots()]);
            assert!(environment.start(&duel).is_err(), "{control:?}, kept {kept}, full {full}");
        }
    }
}

fn at_a_pilots() -> SeatSetup {
    seat(Control::Pilot, false, false)
}

/// A seat that sees the hidden cards is shown its decisions as the critic
/// that does is told them beside a seat's own ([`Setup::whole`]), and nothing
/// else of the duel changes: the other seat is shown what it always is, and
/// the same answers end it with the same digest.
#[test]
fn a_sighted_seat_is_shown_the_duel_with_nothing_hidden_and_the_other_seat_is_not() {
    let environment = environment();
    let caller = || seat(Control::Caller, false, false);
    let mut told = 0;
    for seed in 0..4 {
        let sighted = (seed % 2) as usize;
        let mut seats = [caller(), caller()];
        seats[sighted].sighted = true;
        let ids = [["blackwing", "monarch"], ["monarch", "blackwing"]][(seed / 2) as usize];
        let mut plain = environment.start(&Setup { whole: true, ..setup(seed, ids, [caller(), caller()]) }).unwrap();
        let mut seeing = environment.start(&Setup { whole: true, ..setup(seed, ids, seats) }).unwrap();
        loop {
            let (was, is) = (plain.advance().unwrap(), seeing.advance().unwrap());
            if let (Some(was), Some(is)) = (&was.over, &is.over) {
                assert_eq!((was.winner, &was.digest), (is.winner, &is.digest), "duel {seed}");
                break;
            }
            let said = |view: &Option<_>| serde_json::to_value(view.as_ref().expect("a decision")).unwrap();
            let player = was.decision.as_ref().expect("a decision").player;
            assert_eq!(said(&was.whole), said(&is.whole), "duel {seed}");
            if player as usize == sighted {
                assert_eq!(said(&was.whole), said(&is.decision), "duel {seed}: the sighted seat");
                told += usize::from(said(&was.decision) != said(&is.decision));
            } else {
                assert_eq!(said(&was.decision), said(&is.decision), "duel {seed}: the other seat");
            }
            let answer = was.decision.unwrap().label.unwrap_or(0);
            plain.choose(answer).unwrap();
            seeing.choose(answer).unwrap();
        }
    }
    assert!(told > 50, "it was shown more at {told} decisions");
}

/// No seat but a caller's, or a recorded one, sees the hidden cards, and it
/// is shown nothing more besides.
#[test]
fn a_sighted_seat_is_a_callers_and_shown_nothing_more() {
    let environment = environment();
    let caller = || seat(Control::Caller, false, false);
    for refused in [
        SeatSetup { sighted: true, ..seat(Control::Pilot, false, false) },
        SeatSetup { sighted: true, kept: true, ..caller() },
        SeatSetup { sighted: true, full: true, ..caller() },
    ] {
        let failure = environment.start(&setup(1, ["blackwing", "monarch"], [refused, caller()])).err().expect("it is refused");
        assert!(failure.contains("sees the hidden cards"), "{failure}");
    }
    // Nor is a world dealt for it: it has no other to look into.
    let mut episode = environment.start(&setup(1, ["blackwing", "monarch"], [SeatSetup { sighted: true, ..caller() }, caller()])).unwrap();
    while episode.advance().unwrap().decision.expect("a decision").player != 0 {
        episode.choose(0).unwrap();
    }
    assert!(episode.deal(3).unwrap_err().contains("no other world"));
}
