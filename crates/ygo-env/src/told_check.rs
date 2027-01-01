//! The full view's checks (docs/gen-3-candidates.md, 22): at every decision
//! of both seats of some duels, what a seat's account tells of the cards
//! (`ygo_model_seat::account`) is what the engine keeps of them, asked of it
//! card by card: which came this turn and how, whose each is, what each is
//! equipped to or holds, what lies under each monster, how many counters each
//! has, what each is now, and the turn each came to its zone by a second count
//! of the messages.  The cards of a chain are marked where they lie.  A card of
//! the seat's own is marked as seen only where the other seat's own table names
//! it.  And the rest of the view is the kept view's.
//!
//! The duels are the pilots': each seat has its deck's pilot beside it here,
//! which a full seat of an episode has not, and plays its answers.

use std::collections::{BTreeMap, HashMap, HashSet};

use ygo_policies::model::{CardRef, Location};
use ygo_policies_ocgcore::projection::location_of;
use ygo_policies_ocgcore::query::read_record;
use ygo_policies_ocgcore::wire::{location, position, query, Loc, Reader};
use ygo_policies_ocgcore::Message;

use super::{Control, Options, Pending, Seat, SeatSetup, Setup};
use crate::seat::Table;
use crate::view::{self, came, Facts, Note, View};

/// The engine's status of a card (`QUERY_STATUS`).  A monster a player Set
/// it marks as one whose position was changed, a Spell or Trap, or a card
/// turned face-down, as one Set.
const SET_TURN: u32 = 0x10;
const FORM_CHANGED: u32 = 0x100;
/// Being Summoned: not marked as Summoned yet.
const SUMMONING: u32 = 0x80 | 0x200;
const SUMMON_TURN: u32 = 0x800;
const FLIP_SUMMON_TURN: u32 = 0x2000_0000;
const SPECIAL_SUMMON_TURN: u32 = 0x4000_0000;
const SUMMONED: u32 = SUMMON_TURN | FLIP_SUMMON_TURN | SPECIAL_SUMMON_TURN;

/// Black Garden's token, which its script makes the other player's of the
/// one it is Summoned to, whoever activated Black Garden.
const ROSE_TOKEN: u32 = 71645243;

const ASKED: u32 = query::CODE
    | query::POSITION
    | query::TYPE
    | query::ATTRIBUTE
    | query::RACE
    | query::EQUIP_CARD
    | query::TARGET_CARD
    | query::OVERLAY_CARD
    | query::COUNTERS
    | query::OWNER
    | query::STATUS;

type Place = (u8, u8, u32);

/// What the engine keeps of a card.
#[derive(Debug)]
struct Truth {
    code: u32,
    face_up: bool,
    status: u32,
    owner: u8,
    /// The places of the card it is equipped to and of those it holds to.
    equipped: Option<Place>,
    targets: Vec<Place>,
    under: Vec<u32>,
    /// Of every kind together, as a card is shown with them.
    counters: u32,
    kind: (u32, u32, u64),
}

fn truth(duel: &ygo_policies_duel::Duel, (controller, location, sequence): Place) -> Option<Truth> {
    let bytes = duel.card(ASKED, controller, u32::from(location), sequence).unwrap();
    if bytes.is_empty() {
        return None;
    }
    let record = read_record(&mut Reader::new(&bytes)).unwrap()?;
    let field = |flag| record.get(flag).unwrap_or_default();
    let whole = |bytes: &[u8]| u32::from_le_bytes(bytes[..4].try_into().unwrap());
    let place = |bytes: &[u8]| (bytes[1] != 0).then(|| (bytes[0], bytes[1], whole(&bytes[2..])));
    Some(Truth {
        code: whole(field(query::CODE)),
        face_up: whole(field(query::POSITION)) & position::FACEUP != 0,
        status: whole(field(query::STATUS)),
        owner: field(query::OWNER)[0],
        equipped: place(field(query::EQUIP_CARD)),
        targets: field(query::TARGET_CARD)[4..].chunks_exact(10).filter_map(place).collect(),
        under: field(query::OVERLAY_CARD)[4..].chunks_exact(4).map(whole).collect(),
        counters: field(query::COUNTERS)[4..].chunks_exact(4).map(|kind| whole(kind) >> 16).sum(),
        kind: (
            whole(field(query::TYPE)),
            whole(field(query::ATTRIBUTE)),
            u64::from_le_bytes(field(query::RACE)[..8].try_into().unwrap()),
        ),
    })
}

/// The turn each card of the field came to its zone, counted from the
/// messages a seat is given and apart from the account: none of one that
/// was shuffled among others.
#[derive(Default)]
struct Placed {
    turn: u32,
    zones: HashMap<Place, Option<u32>>,
}

fn zone(at: &Loc) -> Option<Place> {
    matches!(at.location, location::MZONE | location::SZONE).then_some((at.controller, at.location, at.sequence))
}

impl Placed {
    fn apply(&mut self, message: &Message) {
        match message {
            Message::NewTurn { .. } => self.turn += 1,
            Message::Move { from, to, .. } => {
                let was = zone(from).and_then(|from| self.zones.remove(&from));
                if let Some(to_zone) = zone(to) {
                    let stays = from.location == to.location;
                    self.zones.insert(to_zone, was.filter(|_| stays).unwrap_or(Some(self.turn)));
                }
            }
            Message::Swap { first, second } => {
                if let (Some(a), Some(b)) = (zone(&first.1), zone(&second.1)) {
                    let (of_a, of_b) = (self.zones.remove(&a), self.zones.remove(&b));
                    self.zones.extend(of_a.map(|turn| (b, turn)));
                    self.zones.extend(of_b.map(|turn| (a, turn)));
                }
            }
            // Which is which, no player can tell.
            Message::ShuffleSetCard { from, to, .. } => {
                for at in from.iter().filter_map(zone) {
                    self.zones.remove(&at);
                }
                self.zones.extend(to.iter().filter_map(zone).map(|at| (at, None)));
            }
            // Those Set together by one effect are only seen to lie there.
            Message::UpdateData { player, location, cards } if matches!(*location, location::MZONE | location::SZONE) => {
                for (sequence, card) in cards.iter().enumerate() {
                    let at = (*player, *location, sequence as u32);
                    match card {
                        Some(_) => {
                            self.zones.entry(at).or_insert(Some(self.turn));
                        }
                        None => {
                            self.zones.remove(&at);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct Tally {
    decisions: usize,
    /// Of each check, how many cards it was made of; of each problem, how
    /// often it was found, and the first of them.
    checked: BTreeMap<&'static str, usize>,
    problems: BTreeMap<&'static str, (usize, Vec<String>)>,
}

impl Tally {
    fn add(&mut self, other: Tally) {
        self.decisions += other.decisions;
        for (what, count) in other.checked {
            *self.checked.entry(what).or_default() += count;
        }
        for (what, (count, first)) in other.problems {
            let (counted, kept) = self.problems.entry(what).or_default();
            *counted += count;
            kept.extend(first.into_iter().take(6_usize.saturating_sub(kept.len())));
        }
    }

    fn check(&mut self, what: &'static str, holds: bool, told: impl FnOnce() -> String) {
        *self.checked.entry(what).or_default() += 1;
        if !holds {
            let (count, first) = self.problems.entry(what).or_default();
            *count += 1;
            if first.len() < 6 {
                first.push(told());
            }
        }
    }
}

fn bits(at: Location) -> u8 {
    match at {
        Location::Hand => location::HAND,
        Location::MonsterZone => location::MZONE,
        Location::SpellTrapZone => location::SZONE,
        Location::Graveyard => location::GRAVE,
        Location::Banished => location::REMOVED,
        Location::Extra => location::EXTRA,
        _ => 0,
    }
}

/// What `view`, a decision of the seat `me` in what `observation` shows,
/// tells of the cards, against what the engine keeps of them.
fn of_the_cards(tally: &mut Tally, duel: &ygo_policies_duel::Duel, view: &View, places: &[CardRef], placed: &Placed, me: u8, name: &str) {
    let told = view.told.as_ref().expect("a full view tells");
    assert_eq!(told.cards.len(), view.cards.len());
    let row = |at: Place| places.iter().position(|place| (place.controller, bits(place.location), place.sequence) == at);
    let mut under: HashMap<usize, Vec<u32>> = HashMap::new();
    for (card, facts) in view.cards.iter().zip(&told.cards).skip(places.len()) {
        under.entry(facts.holds as usize).or_default().push(card.code);
    }
    for (index, at) in places.iter().enumerate() {
        let (card, facts): (_, &Facts) = (&view.cards[index], &told.cards[index]);
        let place = (at.controller, bits(at.location), at.sequence);
        let Some(truth) = truth(duel, place) else {
            tally.check("a card lies there", false, || format!("{name}: {at:?} holds none"));
            continue;
        };
        let say = |what: &str| format!("{name}: {at:?} {} ({}): {what}: {facts:?}, the engine {truth:?}", card.code, truth.code);
        let on_field = matches!(at.location, Location::MonsterZone | Location::SpellTrapZone);
        let known = card.code != 0;
        // Whose it is, wherever the card is seen.
        if known && card.code != ROSE_TOKEN {
            tally.check("whose a card is", facts.foreign == (truth.owner != at.controller), || say("its owner"));
        }
        if !on_field {
            continue;
        }
        // On a face-down card none, whoever's it is: the engine takes them
        // off as it is turned, and off one that leaves its place.
        tally.check("the counters on a card", card.counters == truth.counters, || say(&format!("{} counters", card.counters)));
        *tally.checked.entry("(of them, with counters)").or_default() += usize::from(truth.counters > 0);
        let (now, turned) = (facts.turns == 0, facts.turned);
        let summoning = truth.status & SUMMONING != 0;
        if at.location == Location::MonsterZone && !summoning && truth.face_up {
            // Special Summoned face-down and shuffled with others, it cannot
            // be told from them, and is not as it is turned up (Needle Worm,
            // by Morphing Jar #2).
            let lost = turned && !facts.summoned && facts.came == came::OTHERWISE && truth.status & SUMMONED == SPECIAL_SUMMON_TURN;
            for (what, bit, account) in [
                ("Normal Summoned this turn", SUMMON_TURN, came::NORMAL_SUMMONED),
                ("Special Summoned this turn", SPECIAL_SUMMON_TURN, came::SPECIAL_SUMMONED),
                ("Flip Summoned this turn", FLIP_SUMMON_TURN, came::FLIP_SUMMONED),
            ] {
                // Summoned twice in a turn, a Gemini monster is told as it
                // was last; turned face-down since, as it was turned.
                let since = facts.summoned && truth.status & SUMMONED != bit;
                tally.check(what, since || lost || (facts.summoned && facts.came == account) == (truth.status & bit != 0), || say(what));
            }
            // The engine forgets the Summon of one turned face-down since.
            let summoned = truth.status & SUMMONED != 0;
            tally.check("Summoned this turn", facts.summoned == summoned || lost || (facts.summoned && turned), || say("Summoned this turn"));
        }
        if !truth.face_up {
            let set = facts.came == came::SET && (now || turned);
            // Special Summoned face-down, and perhaps shuffled since.
            let special = truth.status & SPECIAL_SUMMON_TURN != 0;
            let marks = if at.location == Location::MonsterZone { SET_TURN | FORM_CHANGED } else { SET_TURN };
            // One whose activation Malfunction negated is Set again, and the
            // engine takes its mark off, that it may be activated this turn.
            let again = at.location == Location::SpellTrapZone && set && turned && facts.used > 0;
            tally.check("Set this turn", special || again || set == (truth.status & marks != 0), || say("Set this turn"));
        }
        let since = placed.zones.get(&place).copied().flatten().map_or(-1, |since| (placed.turn - since) as i32);
        tally.check("turns in its zone", facts.turns == since, || say(&format!("{since} turns in its zone")));
        // What it is equipped to or holds, where both are on the table.
        let holds = truth.equipped.or(truth.targets.first().copied());
        let named = usize::try_from(facts.holds).ok().map(|index| (places[index].controller, bits(places[index].location), places[index].sequence));
        let agrees = match named {
            None => truth.equipped.is_none() && truth.targets.iter().all(|target| row(*target).is_none()),
            Some(named) => truth.equipped == Some(named) || truth.targets.contains(&named),
        };
        tally.check("what a card holds to", agrees, || say(&format!("holds {named:?}, not {holds:?}")));
        if facts.holds >= 0 {
            *tally.checked.entry("(of them, holding)").or_default() += 1;
        }
        let lying = under.remove(&index).unwrap_or_default();
        if at.location == Location::MonsterZone {
            tally.check("the cards under a monster", lying == truth.under, || say(&format!("under it {lying:?}")));
            if !lying.is_empty() {
                *tally.checked.entry("(of them, with cards)").or_default() += 1;
            }
        }
        if truth.face_up && known {
            let kind = (facts.kind, facts.attribute, facts.race);
            tally.check("what a card is now", kind == truth.kind, || say("what it is now"));
        } else {
            tally.check("what a card is now, unseen", (facts.kind, facts.attribute, facts.race) == (0, 0, 0), || say("what it is now"));
        }
        let _ = me;
    }
    tally.check("the cards under monsters have one", under.is_empty(), || format!("{name}: {under:?} lie under none"));
}

/// The cards of the chain are marked where they lie: a link's card is the
/// one of its name, where it is seen.  Counted beside: how often the view
/// that finds them by their places marks others.
fn of_the_chain(tally: &mut Tally, view: &View, plain: &View, name: &str) {
    for (index, (link, before)) in view.chain.iter().zip(&plain.chain).enumerate() {
        if let Ok(source) = usize::try_from(link.source) {
            let card = &view.cards[source];
            tally.check("a link's card is where it is marked", [0, link.code].contains(&card.code), || {
                format!("{name}: link {index} of {} marks {} at {}", link.code, card.code, card.location)
            });
            assert!(card.chained);
        }
        *tally.checked.entry("(links marked elsewhere before)").or_default() += usize::from(link.source != before.source);
        *tally.checked.entry("(links whose card is nowhere)").or_default() += usize::from(link.source < 0);
    }
}

/// The pool's decks and, where given, the lists of `YGO_EXTRA_DECKS`; those
/// alone where `YGO_EXTRA_CARDS` gives cards of a game or a format of its own
/// with them, whose rules `YGO_DUEL_RULES` may name.
pub(crate) fn environment() -> (super::Environment, Vec<String>) {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies");
    let mut decks = vec![root.join("decks")];
    // Lists from outside the pool, where given: those with Xyz Monsters.
    decks.extend(std::env::var_os("YGO_EXTRA_DECKS").iter().flat_map(std::env::split_paths));
    let decks = std::env::join_paths(decks).unwrap();
    let (mut cards, mut scripts) = (vec![root.join("vendor/BabelCdb/cards.cdb")], vec![root.join("vendor/CardScripts")]);
    let own = std::env::var_os("YGO_EXTRA_CARDS");
    for folder in own.iter().flat_map(std::env::split_paths) {
        cards.push(folder.join("cards.cdb"));
        scripts.push(folder);
    }
    let (cards, scripts) = (std::env::join_paths(cards).unwrap(), std::env::join_paths(scripts).unwrap());
    let environment = super::Environment::open(cards.as_ref(), scripts.as_ref(), decks.as_ref()).unwrap();
    let mut ids: Vec<String> = environment.catalog().iter().map(|entry| entry.id.clone()).collect();
    if own.is_some() {
        ids.retain(|id| environment.unwritten.contains(id));
    }
    (environment, ids)
}

fn setup(ids: &[String], duel: u64, seat: &SeatSetup) -> Setup {
    let pick = |step: u64| ids[((duel * step + step / 2) as usize) % ids.len()].clone();
    Setup {
        seed: 12_022 + duel,
        decks: [pick(7), pick(11)],
        lists: [None, None],
        seats: [seat.clone(), seat.clone()],
        limit: 4096,
        life_points: None,
        record: None,
        keep_record: false,
        options: Options::default(),
        whole: true,
        whole_deck: 2,
        follow: false,
        hidden: false,
    }
}

fn caller(kept: bool, full: bool) -> SeatSetup {
    SeatSetup {
        control: Control::Caller,
        policy: None,
        alone: false,
        observe: false,
        handover: false,
        chain_pass: false,
        chain_order: false,
        chain_withhold: 0,
        kept,
        full,
        sighted: false,
        count_kept: false,
        remembers: false,
        certain: false,
        cheat: None,
    }
}

/// The seat's own hidden cards the other seat's kept view names: at a place,
/// or for its hand, as many of each name.
fn seen_by_the_other(tally: &mut Tally, seats: &[Seat; 2], view: &View, places: &[CardRef], me: usize, name: &str) {
    let theirs = seats[1 - me].table.observation();
    let told = view.told.as_ref().expect("a full view tells");
    let mut held: BTreeMap<u32, usize> = BTreeMap::new();
    for card in theirs.cards.iter().filter(|card| card.at.controller == me as u8 && card.at.location == Location::Hand) {
        *held.entry(card.code.unwrap_or(0)).or_default() += 1;
    }
    for (index, at) in places.iter().enumerate().filter(|(_, at)| at.controller == me as u8) {
        let (card, seen) = (&view.cards[index], told.cards[index].seen);
        match at.location {
            Location::Hand if seen => {
                let count = held.entry(card.code).or_default();
                tally.check("a card seen is one the other names", *count > 0, || format!("{name}: {} in the hand", card.code));
                *count = count.saturating_sub(1);
            }
            Location::MonsterZone | Location::SpellTrapZone if card.position == 2 || card.position == 3 => {
                let named = theirs.cards.iter().find(|card| card.at == *at).and_then(|card| card.code);
                tally.check("a card seen is one the other names", !seen || named == Some(card.code), || format!("{name}: {} at {at:?}, named {named:?}", card.code));
                *tally.checked.entry("(face-down, named and not marked)").or_default() += usize::from(!seen && named.is_some());
            }
            _ => {}
        }
        *tally.checked.entry("(marked as seen)").or_default() += usize::from(seen);
    }
    held.remove(&0);
    *tally.checked.entry("(in the hand, named and not marked)").or_default() += held.values().sum::<usize>();
}

fn checks(duels: impl Iterator<Item = u64>) -> Tally {
    let (environment, ids) = environment();
    let mut tally = Tally::default();
    for duel in duels {
        let mut episode = environment.start(&setup(&ids, duel, &caller(true, false))).unwrap();
        // The seats' tables made full ones, their pilots still beside them.
        // The refresh leaves the counters out, as that of EDOPro's server
        // does: a table has them from the messages alone.
        episode.duel.refresh_with(query::CURRENT & !query::COUNTERS);
        let mut placed = [Placed::default(), Placed::default()];
        for player in 0..2u8 {
            let start = episode.duel.start_message(player);
            let table = &mut episode.seats[player as usize].table;
            *table = Table::full(environment.db.clone(), player);
            table.feed(&start, &mut []).unwrap();
            table.tap = Some(Vec::new());
        }
        loop {
            let event = episode.advance().unwrap();
            for (player, placed) in placed.iter_mut().enumerate() {
                for message in episode.seats[player].table.tap.as_mut().unwrap().drain(..) {
                    placed.apply(&message);
                }
            }
            if event.over.is_some() {
                break;
            }
            tally.decisions += 1;
            let view = event.decision.expect("a duel of two callers stops at their decisions");
            let whole = event.whole.expect("the whole view beside it");
            let pending: &Pending = episode.pending.as_ref().expect("a decision waits");
            let me = pending.player;
            let seat = &episode.seats[me];
            let name = format!("duel {duel} ({} {}), seat {me}, turn {}", ids[((duel * 7 + 3) as usize) % ids.len()], ids[((duel * 11 + 5) as usize) % ids.len()], view.turn);
            let observation = &pending.asked.observation;
            let sight = seat.sight.as_ref().unwrap();
            let decks = [view.piles[0][me], view.piles[0][1 - me]].map(|size| vec![0; size.min(2) as usize]);
            let beyond = sight.observation(me as u8, &decks);

            // The two projections number the cards alike.
            let numbers = |projection: &ygo_policies_ocgcore::Projection| {
                let of = |at: &CardRef| projection.card(at.controller, at.location, at.sequence).map(|card| card.id);
                observation.cards.iter().map(|card| of(&card.at)).collect::<Vec<_>>()
            };
            let (ours, theirs) = (numbers(seat.table.projection()), numbers(sight.projection()));
            tally.check("the cards are numbered alike", ours == theirs, || format!("{name}: {ours:?} and {theirs:?}"));
            let distinct: HashSet<_> = ours.iter().flatten().collect();
            tally.check("each card has its number", distinct.len() == ours.len(), || format!("{name}: {ours:?}"));

            // The rest is the kept view's, but for the marks and the cards under monsters.
            let open = pending.shown.as_ref().unwrap();
            let mut plain = view::view(observation, pending.asked.decision(), open);
            seat.trail.stamp(&mut plain, observation, pending.step, episode.decisions);
            plain.label = view.label;
            plain.pilot = view.pilot;
            let strip = |view: &View| {
                let mut view = view.clone();
                view.told = None;
                view.cards.truncate(observation.cards.len());
                for card in &mut view.cards {
                    (card.event, card.chained, card.targeted) = (false, false, false);
                }
                for link in &mut view.chain {
                    (link.source, link.targets) = (0, Vec::new());
                }
                for event in &mut view.events {
                    (event.card, event.controller, event.location) = (0, 0, 0);
                }
                for named in view.choices.iter_mut().flat_map(|choice| choice.card.iter_mut().chain(&mut choice.members)) {
                    // A card under a monster is found among the cards.
                    if named.location == 8 {
                        named.card = -1;
                    }
                }
                view.acting = None;
                serde_json::to_value(view).unwrap()
            };
            tally.check("the rest is the kept view", strip(&view) == strip(&plain), || format!("{name}: {} and {}", strip(&view), strip(&plain)));
            for (acting, before) in view.acting.iter().zip(&plain.acting) {
                tally.check("the card of the command is named", acting.code == before.code, || format!("{name}: {acting:?} and {before:?}"));
                *tally.checked.entry("(it lies elsewhere than it did)").or_default() += usize::from((acting.card, acting.location) != (before.card, before.location));
                if let Some(card) = view.cards.get(acting.card as usize) {
                    tally.check("the card of the command is marked where it lies", card.code == acting.code, || format!("{name}: {acting:?} is {card:?}"));
                }
            }
            for choice in &view.choices {
                for named in choice.card.iter().chain(&choice.members).filter(|named| named.location == 8) {
                    tally.check("an answer names a card under a monster", named.card as usize >= observation.cards.len(), || format!("{name}: {named:?}"));
                }
            }

            let places = |observation: &ygo_policies::model::Observation| observation.cards.iter().map(|card| card.at).collect::<Vec<_>>();
            of_the_cards(&mut tally, &episode.duel, &view, &places(observation), &placed[me], me as u8, &name);
            // With nothing hidden, the same facts of the same cards.
            let shown = places(&beyond);
            let in_decks = shown.iter().filter(|at| at.location == Location::Deck).count();
            of_the_cards_whole(&mut tally, &view, &whole, &places(observation), &shown, in_decks, &name);
            of_the_chain(&mut tally, &view, &plain, &name);
            seen_by_the_other(&mut tally, &episode.seats, &view, &places(observation), me, &name);
            let label = view.label.unwrap_or(0);
            episode.choose(label).unwrap();
        }
    }
    let _ = location_of;
    tally
}

/// The whole view tells of the cards what the seat's own does, but what a
/// card is now, which it tells of the face-down ones no more than it does.
fn of_the_cards_whole(tally: &mut Tally, view: &View, whole: &View, seen: &[CardRef], shown: &[CardRef], in_decks: usize, name: &str) {
    let (told, beyond) = (view.told.as_ref().unwrap(), whole.told.as_ref().unwrap());
    assert_eq!(beyond.cards.len(), whole.cards.len());
    let under = [view.cards.len() - seen.len(), whole.cards.len() - shown.len()];
    tally.check("as many cards under monsters with nothing hidden", under[0] == under[1], || format!("{name}: {under:?}"));
    let place = |index: i32, places: &[CardRef]| usize::try_from(index).ok().map(|index| places[index]);
    for (index, at) in seen.iter().enumerate() {
        let other = shown.iter().position(|place| place == at).expect("the whole view shows it");
        let (ours, theirs) = (&told.cards[index], &beyond.cards[other]);
        let holds = place(ours.holds, seen) == place(theirs.holds, shown);
        let same = Facts { holds: 0, ..ours.clone() } == Facts { holds: 0, ..theirs.clone() };
        tally.check("the same facts with nothing hidden", holds && same, || format!("{name}: {at:?} {ours:?} and {theirs:?}"));
    }
    let same = (&told.links, told.activated, told.words, told.sum, told.exact, told.declares)
        == (&beyond.links, beyond.activated, beyond.words, beyond.sum, beyond.exact, beyond.declares);
    // The whole view has those on the other player's Extra Deck as well, and
    // names the card the words are on where the seat does not see it.
    let mut left = beyond.notes.iter();
    let alike = |ours: &Note, theirs: &Note| Note { code: 0, ..ours.clone() } == Note { code: 0, ..theirs.clone() } && [0, theirs.code].contains(&ours.code);
    let within = told.notes.iter().all(|ours| left.any(|theirs| alike(ours, theirs)));
    let more = |notes: &[Note]| notes.iter().filter(|note| note.location != 7).count();
    tally.check("the same notes with nothing hidden", same && within && more(&told.notes) == more(&beyond.notes), || {
        format!("{name}: {:?} and {:?}", told.notes, beyond.notes)
    });
    let _ = in_decks;
}

fn report(tally: &Tally) {
    eprintln!("full view: {} decisions", tally.decisions);
    for (what, count) in &tally.checked {
        let (found, _) = tally.problems.get(what).map_or((0, &[][..]), |(count, first)| (*count, first.as_slice()));
        eprintln!("  {what}: {count}{}", if found > 0 { format!(", {found} WRONG") } else { String::new() });
    }
    let told: Vec<String> = tally.problems.iter().map(|(what, (count, first))| format!("{what}: {count}\n  {}", first.join("\n  "))).collect();
    assert!(told.is_empty(), "{}", told.join("\n"));
}

/// A few duels, every time the tests run: the last of two decks whose
/// monsters have counters and are turned face-down with them.
#[test]
fn the_full_view_tells_what_the_engine_keeps() {
    let tally = checks((0..6).chain([160]));
    report(&tally);
    assert!(tally.checked["(of them, with counters)"] > 50, "a card with counters is seen often");
}

/// Some hundreds of duels, of the lists of `YGO_EXTRA_DECKS` too where it is
/// given: run on its own, in release.
#[test]
#[ignore = "some hundreds of duels: cargo test --release -p ygo-env told -- --ignored"]
fn the_full_view_tells_what_the_engine_keeps_over_many_duels() {
    let mut tally = Tally::default();
    std::thread::scope(|scope| {
        let parts: Vec<_> = (0..8).map(|part| scope.spawn(move || checks((part..800).step_by(8)))).collect();
        parts.into_iter().for_each(|part| tally.add(part.join().unwrap()));
    });
    report(&tally);
}
