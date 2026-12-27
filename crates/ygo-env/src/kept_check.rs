//! The kept view's checks (experiments/2026-12-17-kept-cards-and-belief-head.md):
//! at every decision of both seats of some of the pool's duels, every
//! identity the kept view shows of the other player's cards is the card's,
//! as the duel with nothing hidden names it; it agrees with a second account
//! of the rules, kept here from the messages the seat is given alone and
//! written apart from the projection's; and everything else it shows is the
//! view as now.  Counted beside: how often it shows more, and how often an
//! answer picks a card of the other player's hand the seat is not shown.

use std::collections::BTreeMap;

use ygo_policies::model::{CardView, Decision, Location, Observation};
use ygo_policies_ocgcore::wire::{location, Loc};
use ygo_policies_ocgcore::Message;

use super::{Control, Options, Seat, SeatSetup, Setup};

/// What the seat can tell of one of the other player's cards.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Id {
    Unknown,
    Code(u32),
    /// A card of the seat's own, known to it, which the account does not follow.
    Own,
}

/// What a seat keeps of the other player's cards, told from the messages
/// it is given: their hand place by place, the codes known in it whose
/// places are not, their zones, and the public piles cards come back from.
#[derive(Default)]
struct Account {
    me: u8,
    hand: Vec<Id>,
    kept: Vec<u32>,
    monsters: [Option<Id>; 7],
    spells: [Option<Id>; 8],
    materials: [Vec<Id>; 7],
    grave: Vec<Id>,
    banished: Vec<Id>,
    /// A card of the seat's own went into their hand: which it is, the
    /// account cannot tell, so their hand is not compared from then on.
    vague: bool,
}

fn known(code: u32) -> Id {
    if code == 0 {
        Id::Unknown
    } else {
        Id::Code(code)
    }
}

fn take(pile: &mut Vec<Id>, at: usize) -> Id {
    if at < pile.len() {
        pile.remove(at)
    } else {
        pile.pop().unwrap_or(Id::Unknown)
    }
}

impl Account {
    fn new(me: u8) -> Self {
        Account { me, ..Account::default() }
    }

    fn theirs(&self, at: &Loc) -> bool {
        !at.is_none() && at.controller != self.me
    }

    fn pile(&mut self, at: u8) -> Option<&mut Vec<Id>> {
        match at {
            location::HAND => Some(&mut self.hand),
            location::GRAVE => Some(&mut self.grave),
            location::REMOVED => Some(&mut self.banished),
            _ => None,
        }
    }

    fn zone(&mut self, at: u8, sequence: u32) -> Option<&mut Option<Id>> {
        match at {
            location::MZONE => self.monsters.get_mut(sequence as usize),
            location::SZONE => self.spells.get_mut(sequence as usize),
            _ => None,
        }
    }

    fn keep_off(&mut self, code: u32) {
        if let Some(at) = self.kept.iter().position(|kept| *kept == code) {
            self.kept.remove(at);
        }
    }

    fn unknown(&self) -> usize {
        self.hand.iter().filter(|id| **id == Id::Unknown).count()
    }

    /// A card of theirs at `at` shown to be `code`.
    fn shown(&mut self, at: &Loc, code: u32) {
        if code == 0 || !self.theirs(at) {
            return;
        }
        if at.location == location::HAND {
            if let Some(id) = self.hand.get_mut(at.sequence as usize) {
                let was = *id;
                *id = Id::Code(code);
                if was == Id::Unknown {
                    self.keep_off(code);
                }
            }
        } else if let Some(pile) = self.pile(at.location) {
            if let Some(id) = pile.get_mut(at.sequence as usize) {
                *id = Id::Code(code);
            }
        } else if let Some(Some(id)) = self.zone(at.location, at.sequence) {
            *id = Id::Code(code);
        }
    }

    /// The card leaving `from`, as the seat can tell it, and its materials.
    fn leave(&mut self, code: u32, from: &Loc, to: &Loc) -> (Id, Vec<Id>) {
        if from.is_none() {
            return (Id::Unknown, Vec::new());
        }
        if !self.theirs(from) {
            // The seat's own cards are known to it, but for its Deck's.
            return (if from.location == location::DECK { Id::Unknown } else { Id::Own }, Vec::new());
        }
        if from.location & location::OVERLAY != 0 {
            let materials = &mut self.materials[(from.sequence as usize).min(6)];
            let at = from.position as usize;
            return (if at < materials.len() { materials.remove(at) } else { Id::Own }, Vec::new());
        }
        if from.location == location::HAND {
            let id = take(&mut self.hand, from.sequence as usize);
            if id == Id::Unknown && !self.kept.is_empty() {
                if code == 0 {
                    // It may have been any of the kept.
                    self.kept.clear();
                } else {
                    self.keep_off(code);
                }
            }
            return (id, Vec::new());
        }
        if let Some(pile) = self.pile(from.location) {
            return (take(pile, from.sequence as usize), Vec::new());
        }
        let sequence = from.sequence as usize;
        let id = self.zone(from.location, from.sequence).and_then(Option::take).unwrap_or(Id::Unknown);
        let mut materials = Vec::new();
        if from.location == location::MZONE && sequence < 7 {
            materials = std::mem::take(&mut self.materials[sequence]);
            // Leaving the Monster Zones, or its controller, a card leaves its materials behind.
            if to.location != location::MZONE || to.controller != from.controller {
                materials.clear();
            }
        }
        (id, materials)
    }

    fn arrive(&mut self, id: Id, materials: Vec<Id>, to: &Loc) {
        if !self.theirs(to) {
            return;
        }
        if to.location & location::OVERLAY != 0 {
            let materials = &mut self.materials[(to.sequence as usize).min(6)];
            let at = (to.position as usize).min(materials.len());
            materials.insert(at, id);
            return;
        }
        if to.location == location::HAND && id == Id::Own {
            self.vague = true;
        }
        if let Some(pile) = self.pile(to.location) {
            let at = (to.sequence as usize).min(pile.len());
            pile.insert(at, id);
        } else if let Some(slot) = self.zone(to.location, to.sequence) {
            *slot = Some(id);
            if to.location == location::MZONE && (to.sequence as usize) < 7 {
                self.materials[to.sequence as usize] = materials;
            }
        }
    }

    fn apply(&mut self, message: &Message) {
        match message {
            Message::Start { .. } => *self = Account::new(self.me),
            Message::Draw { player, cards } if *player != self.me => {
                self.hand.extend(cards.iter().map(|(code, _)| known(*code)));
            }
            Message::Move { code, from, to, .. } => {
                let (mut id, materials) = self.leave(*code, from, to);
                if *code != 0 {
                    id = Id::Code(*code);
                }
                self.arrive(id, materials, to);
            }
            Message::Swap { first, second } => {
                let (mut a, _) = self.leave(first.0, &first.1, &second.1);
                let (mut b, _) = self.leave(second.0, &second.1, &first.1);
                if first.0 != 0 {
                    a = Id::Code(first.0);
                }
                if second.0 != 0 {
                    b = Id::Code(second.0);
                }
                self.arrive(a, Vec::new(), &second.1);
                self.arrive(b, Vec::new(), &first.1);
            }
            Message::ShuffleHand { player, codes } if *player != self.me => {
                // Still in the hand, their places not.
                for id in std::mem::take(&mut self.hand) {
                    match id {
                        Id::Code(code) => self.kept.push(code),
                        Id::Own => self.vague = true,
                        Id::Unknown => {}
                    }
                }
                self.hand = codes.iter().map(|code| known(*code)).collect();
                for code in codes.iter().filter(|code| **code != 0) {
                    self.keep_off(*code);
                }
                if self.kept.len() > self.unknown() {
                    self.kept.clear();
                }
            }
            Message::ShuffleSetCard { from, to, .. } => {
                // Told only that they were shuffled: none can be told apart.
                let me = self.me;
                for at in from.iter().filter(|at| !at.is_none() && at.controller != me) {
                    if let Some(slot) = self.zone(at.location, at.sequence) {
                        *slot = None;
                    }
                }
                for at in to.iter().filter(|at| !at.is_none() && at.controller != me) {
                    if let Some(slot) = self.zone(at.location, at.sequence) {
                        *slot = Some(Id::Unknown);
                    }
                }
            }
            Message::ConfirmCards { cards, .. } => {
                for (code, at) in cards {
                    self.shown(at, *code);
                }
            }
            Message::Chaining { code, loc, .. }
            | Message::Summoning { code, loc }
            | Message::SpecialSummoning { code, loc }
            | Message::FlipSummoning { code, loc } => self.shown(loc, *code),
            Message::PosChange { code, controller, location, sequence, .. } => {
                let at = Loc { controller: *controller, location: *location, sequence: *sequence as u32, position: 0 };
                self.shown(&at, *code);
            }
            Message::UpdateData { player, location: at, cards } if *player != self.me => {
                if let Some(pile) = self.pile(*at) {
                    if pile.len() != cards.len() {
                        pile.resize(cards.len(), Id::Unknown);
                        if *at == location::HAND {
                            self.kept.clear();
                        }
                    }
                } else {
                    for sequence in 0..cards.len() as u32 {
                        if let Some(slot) = self.zone(*at, sequence) {
                            match &cards[sequence as usize] {
                                None => *slot = None,
                                Some(_) => {
                                    slot.get_or_insert(Id::Unknown);
                                }
                            }
                        }
                    }
                }
                for (sequence, card) in cards.iter().enumerate() {
                    if let Some(code) = card.as_ref().and_then(|card| card.code) {
                        let at = Loc { controller: *player, location: *at, sequence: sequence as u32, position: 0 };
                        self.shown(&at, code);
                    }
                }
            }
            Message::UpdateCard { player, location: at, sequence, card } if *player != self.me => match card {
                Some(card) => {
                    let at = Loc { controller: *player, location: *at, sequence: *sequence as u32, position: 0 };
                    self.shown(&at, card.code.unwrap_or(0));
                }
                None => {
                    if let Some(slot) = self.zone(*at, *sequence as u32) {
                        *slot = None;
                    }
                }
            },
            _ => {}
        }
    }
}

/// What the checks counted.
#[derive(Default, Debug)]
struct Tally {
    decisions: usize,
    /// Decisions at which the kept view shows the identity of one of the
    /// other player's cards the view as now does not: any, in the hand, on
    /// the field face-down.
    more: usize,
    more_hand: usize,
    more_field: usize,
    /// Decisions whose answers pick a card of the other player's hand the
    /// view as now does not name, and of those, where the kept view shows a
    /// kept identity at its place, a guess.
    picks: usize,
    picks_kept: usize,
    /// Decisions whose other player's hand the account could not follow.
    vague: usize,
    problems: Vec<String>,
}

fn codes<'a>(cards: impl Iterator<Item = &'a CardView>) -> BTreeMap<u32, usize> {
    let mut counted = BTreeMap::new();
    for code in cards.filter_map(|card| card.code) {
        *counted.entry(code).or_default() += 1;
    }
    counted
}

fn within(part: &BTreeMap<u32, usize>, whole: &BTreeMap<u32, usize>) -> bool {
    part.iter().all(|(code, count)| whole.get(code).copied().unwrap_or(0) >= *count)
}

impl Tally {
    fn problem(&mut self, duel: u64, me: u8, turn: u32, what: String) {
        if self.problems.len() < 20 {
            self.problems.push(format!("duel {duel}, seat {me}, turn {turn}: {what}"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Whether the kept view shows more than the view as now: in the hand, on the field.
    fn check(&mut self, duel: u64, me: u8, seat: &Seat, account: &Account, decision: &Decision, plain: &Observation) -> (bool, bool) {
        self.decisions += 1;
        let them = 1 - me;
        let kept = seat.table.observation();
        let whole = seat.sight.as_ref().expect("the duel's whole view").observation(me, &[Vec::new(), Vec::new()]);
        let turn = kept.turn;
        let theirs = |observation: &Observation, at: Location| -> Vec<CardView> {
            observation.cards.iter().filter(|card| card.at.controller == them && card.at.location == at).cloned().collect()
        };
        // Everything but the other player's cards is the view as now.
        let rest = |observation: &Observation| Observation { cards: Vec::new(), ..observation.clone() };
        if rest(&kept) != rest(plain) {
            self.problem(duel, me, turn, "the view's own fields differ".into());
        }
        let mine = |observation: &Observation| observation.cards.iter().filter(|card| card.at.controller == me).cloned().collect::<Vec<_>>();
        if mine(&kept) != mine(plain) {
            self.problem(duel, me, turn, "the seat's own cards differ".into());
        }
        for at in [Location::Graveyard, Location::Extra] {
            if theirs(&kept, at) != theirs(plain, at) {
                self.problem(duel, me, turn, format!("their {at:?} differs"));
            }
        }
        for (kept, plain) in theirs(&kept, Location::Banished).iter().zip(theirs(plain, Location::Banished)) {
            if kept.code.is_some() && kept.code != plain.code {
                self.problem(duel, me, turn, format!("their banished card {:?} shows more", kept.at));
            }
        }
        // Their field, slot by slot: the duel's card, and the account's.
        let mut more = (false, false);
        for (at, slots) in [(Location::MonsterZone, &account.monsters[..]), (Location::SpellTrapZone, &account.spells[..])] {
            let (kept, plain, whole) = (theirs(&kept, at), theirs(plain, at), theirs(&whole, at));
            for (sequence, slot) in slots.iter().enumerate() {
                let card = kept.iter().find(|card| card.at.sequence == sequence as u32);
                let truth = whole.iter().find(|card| card.at.sequence == sequence as u32);
                let now = plain.iter().find(|card| card.at.sequence == sequence as u32);
                let code = card.and_then(|card| card.code);
                let agrees = match (slot, card) {
                    (None, None) => true,
                    (Some(Id::Unknown), Some(_)) => code.is_none(),
                    (Some(Id::Code(known)), Some(_)) => code == Some(*known),
                    (Some(Id::Own), Some(_)) => code.is_some(),
                    _ => false,
                };
                if !agrees {
                    self.problem(duel, me, turn, format!("their {at:?} {sequence}: kept {code:?}, the account {slot:?}"));
                }
                if code.is_some() && code != truth.and_then(|card| card.code) {
                    self.problem(duel, me, turn, format!("their {at:?} {sequence}: kept {code:?}, the duel {:?}", truth.and_then(|card| card.code)));
                }
                if code.is_some() && now.and_then(|card| card.code).is_none() {
                    more.1 = true;
                }
            }
        }
        // Their hand, in no order: the duel's cards, and the account's.
        let (hand, hand_now, hand_truth) = (theirs(&kept, Location::Hand), theirs(plain, Location::Hand), theirs(&whole, Location::Hand));
        let shown = codes(hand.iter());
        if !within(&shown, &codes(hand_truth.iter())) {
            self.problem(duel, me, turn, format!("their hand: kept {shown:?} is not in the duel's {:?}", codes(hand_truth.iter())));
        }
        if account.vague {
            self.vague += 1;
        } else {
            let mut told = BTreeMap::new();
            for code in account.hand.iter().filter_map(|id| if let Id::Code(code) = id { Some(*code) } else { None }).chain(account.kept.iter().copied()) {
                *told.entry(code).or_insert(0usize) += 1;
            }
            if shown != told || hand.len() != account.hand.len() {
                self.problem(duel, me, turn, format!("their hand: kept {shown:?} of {}, the account {told:?} of {}", hand.len(), account.hand.len()));
            }
        }
        if shown.values().sum::<usize>() > hand_now.iter().filter(|card| card.code.is_some()).count() {
            more.0 = true;
        }
        self.more += usize::from(more.0 || more.1);
        self.more_hand += usize::from(more.0);
        self.more_field += usize::from(more.1);
        // An answer that picks a card of their hand the view as now does not name.
        let unseen = |at: &ygo_policies::model::CardRef| {
            at.controller == them && at.location == Location::Hand && plain.cards.iter().any(|card| card.at == *at && card.code.is_none())
        };
        let picked: Vec<_> = (decision.choices.iter())
            .flat_map(|choice| choice.card.iter().chain(choice.members.iter()))
            .filter(|member| unseen(&member.at))
            .collect();
        if !picked.is_empty() {
            self.picks += 1;
            if picked.iter().any(|member| hand.iter().any(|card| card.at == member.at && card.code.is_some())) {
                self.picks_kept += 1;
            }
        }
        more
    }
}

fn environment() -> super::Environment {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies");
    super::Environment::open(&root.join("vendor/BabelCdb/cards.cdb"), &root.join("vendor/CardScripts"), &root.join("decks")).unwrap()
}

fn checks(duels: u64) -> Tally {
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
        kept: true,
        full: false,
        count_kept: true,
        cheat: None,
    };
    let mut tally = Tally::default();
    for duel in 0..duels {
        let pick = |step: u64| ids[((duel * step + step / 2) as usize) % ids.len()].clone();
        let setup = Setup {
            seed: 12_017 + duel,
            decks: [pick(7), pick(11)],
            lists: [None, None],
            seats: [seat.clone(), seat.clone()],
            limit: 4096,
            life_points: None,
            record: None,
            keep_record: false,
            options: Options::default(),
            whole: true,
            whole_deck: 0,
            follow: false,
            hidden: false,
        };
        let mut episode = environment.start(&setup).unwrap();
        for player in 0..2 {
            episode.seats[player].table.tap = Some(Vec::new());
        }
        let mut accounts = [Account::new(0), Account::new(1)];
        // Of each seat, as the checks count them: its decisions, those at which
        // the kept view shows more, more in the hand.
        let mut counted = [[0u32; 3]; 2];
        loop {
            let event = episode.advance().unwrap();
            for (player, account) in accounts.iter_mut().enumerate() {
                for message in episode.seats[player].table.tap.as_mut().unwrap().drain(..) {
                    account.apply(&message);
                }
            }
            if let Some(over) = &event.over {
                // The episode's own count of a reading (`SeatSetup::count_kept`)
                // is the checks'.
                for (player, counted) in counted.iter().enumerate() {
                    let count = over.kept[player].as_ref().expect("each seat counts");
                    let summed = [&count.decisions, &count.more, &count.hand].map(|spans| spans.iter().sum::<u32>());
                    if summed != *counted {
                        tally.problem(duel, player as u8, over.turns, format!("the episode counted {summed:?}, the checks {counted:?}"));
                    }
                }
                break;
            }
            let view = event.decision.expect("a duel of two callers stops at their decisions");
            let pending = episode.pending.as_ref().expect("a decision waits");
            let me = pending.player as u8;
            let seat = &episode.seats[pending.player];
            let plain = seat.table.projection().observation(me, &*environment.db);
            let beyond = seat.table.beyond();
            let more = tally.check(duel, me, seat, &accounts[pending.player], pending.asked.decision(), &plain);
            if (beyond.hand > 0, beyond.monsters + beyond.spells > 0) != more {
                tally.problem(duel, me, plain.turn, format!("the seat counts {beyond:?} beyond, the checks {more:?}"));
            }
            counted[pending.player][0] += 1;
            counted[pending.player][1] += u32::from(more.0 || more.1);
            counted[pending.player][2] += u32::from(more.0);
            episode.choose(view.label.unwrap_or(0)).unwrap();
        }
    }
    tally
}

fn report(tally: &Tally) {
    eprintln!(
        "kept view: {} decisions; shows more at {} ({} hand, {} field); answers picking an unseen hand card {} ({} at a kept identity); hand not followed {}",
        tally.decisions, tally.more, tally.more_hand, tally.more_field, tally.picks, tally.picks_kept, tally.vague
    );
    assert!(tally.problems.is_empty(), "{}", tally.problems.join("\n"));
}

/// A few duels, every time the tests run.
#[test]
fn the_kept_view_keeps_only_what_the_seat_was_shown() {
    report(&checks(6));
}

/// Some hundreds of the pool's duels: run on its own, in release.
#[test]
#[ignore = "some hundreds of duels: cargo test --release -p ygo-env kept -- --ignored"]
fn the_kept_view_keeps_only_what_the_seat_was_shown_over_many_duels() {
    report(&checks(400));
}
