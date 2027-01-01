//! One duel, run for the trainer.
//!
//! The duel is the one `policy-bench` plays: the same deal from a seed, the
//! same messages to the same seats, pilots seeded the same way.  What this
//! adds is who answers each seat and what is reported:
//!
//! * a **pilot** plays its seat, as in the bench;
//! * the **caller** decides (a network): [`Episode::advance`] stops at each
//!   decision and [`Episode::choose`] answers it, while the deck's pilot,
//!   asked alongside, gives the answer to imitate;
//! * a **record** is played again, answer by answer;
//! * a program **outside** the episode plays its seat (another duel AI): it
//!   is given what an EDOPro client would be given, the engine's messages
//!   to that seat and the board, and answers with the engine's own bytes.
//!
//! Decisions that are not a network's to take never reach the caller: where
//! a card is placed is the pilot's choice, and a decision with one answer
//! takes it.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use ygo_policies::agent::Policy;
use ygo_policies::cards::{types, CardDatabase};
use ygo_policies::model::{CardView, ChoiceKind, Decision, DecisionKind, Location, Observation};
use ygo_policies::registry;
use ygo_policies_duel::{Core, Deck, Duel, DuelOptions, Recorded, Snapshot, State};
use ygo_policies_ocgcore::query::read_location;
use ygo_policies_ocgcore::redact::redact;
use ygo_policies_ocgcore::wire::{location, msg, query};
use ygo_policies_ocgcore::{message, Message, SqliteCards};
use ygo_policies_search::worlds::HiddenWorlds;
use ygo_policies_themes::THEMES;

use crate::board::{Board, End};
use crate::cheat::{Baited, Cheat, CheatSetup};
use crate::features::{self, Features};

use crate::follow::{counted, Follower, Label};
use crate::pack::{self, Batch, Packed};
use crate::relist::{self, relist};
use crate::seat::{Asked, Beyond, Sight, Table, NO_LEGAL_ANSWER};
use crate::trail::{standing, Trail};
use crate::view::View;
use crate::Result;

/// A deck of the pool, under the id of the policy written for it.
#[derive(Serialize, Clone, Debug)]
pub struct Entry {
    pub id: String,
    /// The name of its list.
    pub deck: String,
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
}

/// Who answers a seat.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Control {
    Pilot,
    Caller,
    Record,
    /// A program outside the episode, another duel AI: at each of the
    /// seat's prompts [`Episode::advance`] hands it what an EDOPro client
    /// would have been sent since its last ([`Request`]), and
    /// [`Episode::answer`] gives the engine its answer, in the engine's own
    /// bytes.  It is asked every prompt of its seat, those with one answer
    /// too, and has no pilot beside it.
    Outside,
}

/// What an outside seat is handed at one of its prompts: the engine's
/// messages to it since its last, the prompt last, redacted as a server
/// redacts them for a client (`ygo_policies_ocgcore::redact`), the field's
/// refreshes left out; and the board of both players as it stands, a
/// location at a time, as `OCG_DuelQueryLocation` writes it for
/// [`OUTSIDE_QUERY`] and redacted the same way, keyed `"player,location"`.
/// Bytes are written in hex, as a record writes answers.
#[derive(Serialize, Clone, Debug)]
pub struct Request {
    pub player: u8,
    pub messages: Vec<String>,
    pub zones: BTreeMap<String, String>,
}

/// What an outside seat's board is queried for: what an EDOPro front end
/// forwards to a duel AI (card, position, level, attribute, race, ATK, DEF,
/// equip target, counters, status and whether it is public).
pub const OUTSIDE_QUERY: u32 = query::CODE
    | query::POSITION
    | query::LEVEL
    | query::ATTRIBUTE
    | query::RACE
    | query::ATTACK
    | query::DEFENSE
    | query::EQUIP_CARD
    | query::COUNTERS
    | query::STATUS
    | query::IS_PUBLIC;

/// The locations an outside seat is shown the board of, both players'.
const OUTSIDE_LOCATIONS: [u8; 7] =
    [location::DECK, location::HAND, location::MZONE, location::SZONE, location::GRAVE, location::REMOVED, location::EXTRA];

#[derive(Deserialize, Clone, Debug)]
pub struct SeatSetup {
    pub control: Control,
    /// The policy that plays the seat, or is asked alongside it.  The one
    /// written for the seat's deck when left out.
    #[serde(default)]
    pub policy: Option<String>,
    /// For a caller's or a recorded seat: no pilot alongside.  A recorded
    /// seat with none gives the engine an answer of its record that no
    /// choice leads to as it was recorded: a person's, as a card they
    /// picked and unpicked again.  Where the zones of its cards are not its
    /// caller's to choose (`Options::delegate_placement`), it draws them
    /// ([`Trail::zone`]).
    #[serde(default)]
    pub alone: bool,
    /// Report the seat's decisions (a caller is shown its own anyway).
    #[serde(default)]
    pub observe: bool,
    /// For a recorded seat: a caller from the first question its record
    /// has no answer to, its trail kept all along as a caller's is.  A duel
    /// a person played goes on from one of their decisions with a network
    /// in their seat.
    #[serde(default)]
    pub handover: bool,
    /// For a caller's seat: a chain window that may be passed and holds no
    /// answer the engine counts as special (its `spe_count`: an answer to the
    /// event at hand, an optional trigger, or a card of free chain whose
    /// script names this timing) is passed without asking, as EDOPro's
    /// automatic chaining passes it ([`Lever::Pass`]).
    #[serde(default)]
    pub chain_pass: bool,
    /// For a caller's seat: a forced chain window of two effects or more
    /// takes the first in the engine's order without asking, as EDOPro's
    /// automatic chain order does ([`Lever::Order`]).
    #[serde(default)]
    pub chain_order: bool,
    /// For a caller's seat: the moments of a turn, as the engine marks them
    /// ([`moment`]), at which a chain window is passed without asking
    /// ([`withheld`]): one with no chain open and not a trigger's, opened at
    /// one of them with nothing else since, whose every answer but passing is
    /// a card's of the hand or the Spell & Trap Zones. A rule of ours, not
    /// EDOPro's, read in experiments (2026-12-12); 0 withholds none.
    #[serde(default)]
    pub chain_withhold: u32,
    /// For a caller's seat, or a recorded one whose decisions a network is
    /// asked at or that is handed over to one: shown what it keeps of the
    /// other player's cards, those it was shown and can still tell apart, as
    /// a network trained on it is ([`Table::kept`],
    /// experiments/2026-12-17-kept-cards-and-belief-head.md).  The pilot
    /// asked alongside it for a label is shown the same.
    #[serde(default)]
    pub kept: bool,
    /// For the same seats: shown all a player can tell of the duel, what it
    /// keeps of the other player's cards ([`SeatSetup::kept`]) and beyond
    /// what lies on the table (`ygo_model_seat::account`), as a network
    /// trained on it is ([`Table::full`]).  No pilot is asked beside it, and
    /// it draws the zones its cards go to ([`Trail::zone`]).
    #[serde(default)]
    pub full: bool,
    /// For the same seats: shown the duel with nothing hidden but the Decks'
    /// order, in the arrays every seat is shown ([`Sight`]): the other
    /// player's hand and their Set cards are named to it.  For a network that
    /// cheats, in training and its measures
    /// (experiments/2026-12-30-an-opponent-that-sees-the-cards.md): such a
    /// seat never plays a real duel.
    #[serde(default)]
    pub sighted: bool,
    /// For a caller's seat: at each decision it is shown, count what its kept
    /// view names of the other player's cards beyond what it is shown
    /// ([`KeptCount`], `Over::kept`): a reading's count, which shows the
    /// seat nothing.
    #[serde(default)]
    pub count_kept: bool,
    /// For a caller's seat, or a recorded one that is handed over: the worlds
    /// dealt from its decisions ([`Episode::deal`]) leave where they are the
    /// other player's cards it was shown and can still tell apart, as those
    /// of a seat that keeps them do ([`SeatSetup::kept`]), and those it can
    /// work out from them by elimination (`recall.rs`).  It is shown what
    /// it is without: a look ahead by a network trained on the plain view
    /// forgets nothing for that.
    #[serde(default)]
    pub remembers: bool,
    /// For a full seat ([`SeatSetup::full`]): shown as well the other player's
    /// cards it can work out from those it was shown, by elimination where
    /// that is certain (`recall.rs`), in the same arrays, as a network trained
    /// on it is ([`Table::certain`],
    /// experiments/2027-01-01-shown-what-elimination-tells.md).
    #[serde(default)]
    pub certain: bool,
    /// For a pilot's seat: it cheats, as [`crate::cheat`] has it, and what
    /// its duel held of baits is counted ([`Over::baited`]).  With nothing of
    /// it asked the pilot plays as it always does and is only counted.  For
    /// training and its measures: such a seat never plays a real duel.
    #[serde(default)]
    pub cheat: Option<CheatSetup>,
}

/// What is kept from a network: the zone a card goes to, a decision with a
/// single answer, and all but its last answers.
pub use ygo_model_seat::Options;

fn default_limit() -> usize {
    4096
}

/// A duel to run.
#[derive(Deserialize, Clone, Debug)]
pub struct Setup {
    /// The duel of `policy-bench` with this seed: the deal, the engine's
    /// random stream and the pilots' tie-breaking all come from it.
    pub seed: u64,
    /// The deck of seat 0, who goes first, and of seat 1, by policy id.  A
    /// recorded duel's seats may name none (""), and play the lists it was
    /// recorded with.
    pub decks: [String; 2],
    /// A deck list read from a `.ydk` file in place of a seat's deck's own:
    /// a list no policy was written for.  The seat's pilot, or the one asked
    /// alongside it, is still its deck's.
    #[serde(default)]
    pub lists: [Option<PathBuf>; 2],
    pub seats: [SeatSetup; 2],
    /// Engine answers after which the duel is stopped without a winner.
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub life_points: Option<[u32; 2]>,
    /// A recorded duel (the JSON form of `Recorded`) for its recorded seats.
    #[serde(default)]
    pub record: Option<serde_json::Value>,
    /// Return the record of the duel when it ends.  One the engine stops
    /// returns its record whatever this says.
    #[serde(default)]
    pub keep_record: bool,
    #[serde(default)]
    pub options: Options,
    /// Pack beside each of a caller's decisions the same decision with
    /// nothing hidden but the Decks' order ([`Event::whole`]): what a critic
    /// that sees the hidden cards reads in training.  The caller's own view
    /// is the same with it or without.
    #[serde(default)]
    pub whole: bool,
    /// With `whole`, the next so many cards of each player's Deck as well,
    /// top first: the draws to come, known.
    #[serde(default)]
    pub whole_deck: usize,
    /// Follow the cards of each of a caller's transactions, at its last
    /// decision, to the horizon ([`Event::labels`]): what a head that learns
    /// how cards work is taught in training.  Nothing of it reaches a view.
    #[serde(default)]
    pub follow: bool,
    /// Tell beside each of a caller's decisions the other player's cards it
    /// does not show, with their identities from the duel with nothing
    /// hidden ([`Event::hidden`]): what a head that guesses them is taught
    /// in training (experiments/2026-12-17-kept-cards-and-belief-head.md).
    /// The caller's own view is the same with it or without.
    #[serde(default)]
    pub hidden: bool,
}

/// One of the other player's cards a decision does not show its seat
/// ([`Setup::hidden`]): its identity, from the duel with nothing hidden, and
/// its group, [`HIDDEN_HAND`], [`HIDDEN_MONSTERS`] or [`HIDDEN_SPELLS`].
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hidden {
    pub code: u32,
    pub group: u8,
}

/// The other player's hand, their face-down monsters and their face-down
/// Spells and Traps: the groups of the cards a decision hides ([`Hidden`]).
pub const HIDDEN_HAND: u8 = 1;
pub const HIDDEN_MONSTERS: u8 = 2;
pub const HIDDEN_SPELLS: u8 = 3;

/// The other player's cards `shown` does not name, each with its identity in
/// `whole`, the same decision with nothing hidden: those of the hand in the
/// order of their codes, as the hand's are alike to a view that names them
/// in any order (a seat's kept view), then those of the zones face-down,
/// each by its place.
pub fn hidden_cards(shown: &Observation, whole: &Observation) -> Vec<Hidden> {
    let them = 1 - shown.me;
    fn theirs(observation: &Observation, them: u8, at: Location) -> Vec<&CardView> {
        observation.cards.iter().filter(|card| card.at.controller == them && card.at.location == at).collect()
    }
    let mut hand: Vec<u32> = theirs(whole, them, Location::Hand).iter().filter_map(|card| card.code).collect();
    for code in theirs(shown, them, Location::Hand).iter().filter_map(|card| card.code) {
        if let Some(place) = hand.iter().position(|held| *held == code) {
            hand.swap_remove(place);
        }
    }
    hand.sort_unstable();
    let mut hidden: Vec<Hidden> = hand.into_iter().map(|code| Hidden { code, group: HIDDEN_HAND }).collect();
    for (at, group) in [(Location::MonsterZone, HIDDEN_MONSTERS), (Location::SpellTrapZone, HIDDEN_SPELLS)] {
        let truth = theirs(whole, them, at);
        for card in theirs(shown, them, at).iter().filter(|card| card.code.is_none()) {
            if let Some(code) = truth.iter().find(|held| held.at == card.at).and_then(|held| held.code) {
                hidden.push(Hidden { code, group });
            }
        }
    }
    hidden
}

/// The cards at the end of a turn: whose turn it was, and each player's in the
/// hand and in the hand and on the field together, tokens not among them
/// ([`Episode::left`]).
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnEnd(pub u8, pub [u32; 2], pub [u32; 2]);

/// How a duel ended.
#[derive(Serialize, Clone, Debug)]
pub struct Over {
    /// The seat that won, 2 for a draw; `None` when the limit stopped the duel.
    pub winner: Option<u8>,
    /// The engine's reason: 1 Life Points, 2 deck-out, 16 and up a card's own.
    pub reason: Option<u8>,
    pub turns: u32,
    /// The cards each player has left, in the hand and on the field, tokens
    /// not among them ([`Episode::left`]); none told of a duel that was
    /// stopped.
    pub left: Option<[u32; 2]>,
    /// The cards as each turn that ended left them, in the order of the
    /// turns, the first turn's player first to end one.
    pub ends: Vec<TurnEnd>,
    /// Engine answers given by both seats.
    pub decisions: usize,
    pub limit: bool,
    /// `policy-bench`'s digest of every question and answer.
    pub digest: String,
    /// Selections of a recorded seat that its pilot would have answered otherwise.
    pub departures: usize,
    pub record: Option<serde_json::Value>,
    /// What stopped the duel: as the engine reported it, a card's script
    /// that failed or the duel's arena found full; or a selection the seat's
    /// rules leave no answer ([`crate::seat::NO_LEGAL_ANSWER`]).  Such a duel
    /// ends as one the limit stops, its record with it, to be played again.
    pub failure: Option<String>,
    /// Each seat's chain windows that a lever answered, or would have.
    pub levers: [Levers; 2],
    /// What each seat's kept view named beyond its own view, where its setup
    /// asked ([`SeatSetup::count_kept`]).
    pub kept: [Option<KeptCount>; 2],
    /// The baits of each pilot's seat that cheats, or is counted beside one
    /// that does ([`SeatSetup::cheat`]).
    pub baited: [Option<Baited>; 2],
}

/// The first turn of each span of turns a [`KeptCount`] is told by: the
/// first, the second, the third and fourth, the fifth and sixth, the seventh
/// to the tenth, the eleventh on.
pub const KEPT_TURNS: [u32; 6] = [1, 2, 3, 5, 7, 11];

/// What a seat's kept view named of the other player's cards beyond what
/// the seat is shown ([`Beyond`]), at the decisions it was shown, each by
/// the span of turns of [`KEPT_TURNS`] it was shown in.
#[derive(Serialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct KeptCount {
    /// The decisions shown.
    pub decisions: [u32; 6],
    /// Of them, those at which the kept view named one card or more beyond
    /// the seat's own; those at which it named one in the hand, among the
    /// face-down monsters, among the face-down Spells and Traps.
    pub more: [u32; 6],
    pub hand: [u32; 6],
    pub monsters: [u32; 6],
    pub spells: [u32; 6],
    /// The cards it named there, decision by decision.
    pub hand_cards: [u32; 6],
    pub monster_cards: [u32; 6],
    pub spell_cards: [u32; 6],
}

impl KeptCount {
    fn add(&mut self, turn: u32, beyond: Beyond) {
        let span = KEPT_TURNS.iter().rposition(|first| turn >= *first).unwrap_or(0);
        self.decisions[span] += 1;
        self.more[span] += u32::from(beyond.hand + beyond.monsters + beyond.spells > 0);
        self.hand[span] += u32::from(beyond.hand > 0);
        self.monsters[span] += u32::from(beyond.monsters > 0);
        self.spells[span] += u32::from(beyond.spells > 0);
        self.hand_cards[span] += beyond.hand;
        self.monster_cards[span] += beyond.monsters;
        self.spell_cards[span] += beyond.spells;
    }
}

/// A chain lever: one of EDOPro's ([`lever`]), or the withholding of a
/// seat's setup ([`withheld`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lever {
    /// A chain window that may be passed, with no special answer: passed.
    Pass,
    /// A forced chain window of two effects or more: its first taken.
    Order,
    /// A chain window at a moment the seat's setup withholds: passed.
    Withhold,
}

/// A caller's seat's chain windows where a lever answers ([`lever`]): those
/// its levers answered, and of those it was shown, how many it answered
/// otherwise than the lever would have.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Levers {
    pub passed: u32,
    pub ordered: u32,
    /// Chain windows the seat's setup withheld ([`withheld`]).
    pub withheld: u32,
    pub pass_shown: u32,
    pub pass_differed: u32,
    pub order_shown: u32,
    pub order_differed: u32,
}

impl Levers {
    fn answered(&mut self, lever: Lever) {
        match lever {
            Lever::Pass => self.passed += 1,
            Lever::Order => self.ordered += 1,
            Lever::Withhold => self.withheld += 1,
        }
    }

    fn shown(&mut self, lever: Lever, differed: bool) {
        let (shown, otherwise) = match lever {
            Lever::Pass => (&mut self.pass_shown, &mut self.pass_differed),
            Lever::Order => (&mut self.order_shown, &mut self.order_differed),
            // Never counted where shown: only a seat that withholds asks.
            Lever::Withhold => return,
        };
        *shown += 1;
        *otherwise += u32::from(differed);
    }
}

/// Which of EDOPro's chain levers answers a selection (`message`, as the
/// engine wrote it, and `decision`, as the seat reads it), and with which of
/// the choices its rules leave (`open`): a chain window that may be passed and
/// that holds no special answer by the engine's count is passed
/// ([`Lever::Pass`]); a forced one takes the first effect in the engine's
/// order ([`Lever::Order`]).  Only where two choices or more are left: one is
/// taken without asking anyway.
pub fn lever(decision: &Decision, message: &[u8], open: &[usize]) -> Option<(Lever, usize)> {
    if open.len() < 2 || message.first() != Some(&msg::SELECT_CHAIN) {
        return None;
    }
    let DecisionKind::Chain { forced, triggers } = decision.kind else {
        return None;
    };
    if forced {
        return Some((Lever::Order, open[0]));
    }
    // The engine's count of special answers, after the seat's player; 0x7f
    // where it asks which trigger goes on the chain.
    if triggers || message.get(2) != Some(&0) {
        return None;
    }
    let pass = open.iter().copied().find(|&index| decision.choices[index].kind == ChoiceKind::Pass)?;
    Some((Lever::Pass, pass))
}

/// The moments of a turn a seat may withhold its chain windows at
/// ([`SeatSetup::chain_withhold`]), as the engine marks the moment in a chain
/// window's question (its `TIMING_*` hint timings).
pub mod moment {
    pub const DRAW_PHASE: u32 = 0x1;
    pub const STANDBY_PHASE: u32 = 0x2;
    /// A Main Phase's end, asked of the player whose turn it is not.
    pub const MAIN_END: u32 = 0x4;
    pub const BATTLE_START: u32 = 0x8;
    pub const BATTLE_END: u32 = 0x10;
    pub const END_PHASE: u32 = 0x20;
}

/// Whether a seat that withholds the chain windows of `moments`
/// ([`SeatSetup::chain_withhold`]) passes this one, and with which of the
/// choices left (`open`): a chain window that may be passed, with no chain
/// open (`chain_open`) and not a trigger's, opened at one of those moments
/// with nothing else since (the engine's timing of the moment, both
/// players', holds none but theirs), whose every answer but passing is a
/// card's of the hand or the Spell & Trap Zones: a Set card's activation, a
/// face-up one's effect, a Quick-Play Spell's from the hand.  A window that
/// offers a monster's effect on the field, or a card's in the Graveyard (an
/// optional trigger of the Standby Phase among them, Treeborn Frog's), is
/// asked.  Only where two choices or more are left.
pub fn withheld(decision: &Decision, message: &[u8], open: &[usize], chain_open: bool, moments: u32) -> Option<usize> {
    if moments == 0 || chain_open || open.len() < 2 || message.first() != Some(&msg::SELECT_CHAIN) {
        return None;
    }
    let DecisionKind::Chain { forced: false, triggers: false } = decision.kind else {
        return None;
    };
    // After the player, the engine's count of special answers and whether it
    // is forced: the timing of the moment, the seat's player's and the other's.
    let timing = |at: usize| Some(u32::from_le_bytes(message.get(at..at + 4)?.try_into().ok()?));
    let now = timing(4)? | timing(8)?;
    if now == 0 || now & !moments != 0 {
        return None;
    }
    let mut pass = None;
    for &index in open {
        let choice = &decision.choices[index];
        match choice.kind {
            ChoiceKind::Pass => pass = Some(index),
            _ if choice.card.is_some_and(|card| matches!(card.at.location, Location::SpellTrapZone | Location::Hand)) => {}
            _ => return None,
        }
    }
    pass
}

/// What [`Episode::advance`] returns.
#[derive(Serialize, Debug)]
pub struct Event {
    /// Decisions of observed seats answered since the last call.
    pub samples: Vec<View>,
    /// For each of `samples`, whether EDOPro's pass lever would answer its
    /// window ([`lever`]): a chain window that may be passed and holds no
    /// special answer by the engine's count. Told to read the duels by, never
    /// a seat's to read: no lever answers an observed seat.
    pub levered: Vec<bool>,
    /// A decision for the caller: [`Episode::choose`] answers it.
    pub decision: Option<View>,
    /// The same decision with nothing hidden but the Decks' order, where the
    /// setup asks for it: never a seat's to read.
    pub whole: Option<View>,
    /// The other player's cards the decision does not show its seat, where
    /// the setup asks for them ([`Setup::hidden`]): never a seat's to read.
    pub hidden: Vec<Hidden>,
    /// What became of the cards of decisions shown before, where the setup
    /// asks to follow them ([`Setup::follow`]): each at its horizon, the
    /// seat's next decision of another transaction with no chain open, the
    /// end of the turn or of the duel, whichever came first.
    pub labels: Vec<Label>,
    /// A prompt of an outside seat: [`Episode::answer`] answers it.
    pub outside: Option<Request>,
    /// The end of the duel.
    pub over: Option<Over>,
}

/// The engine with its cards and scripts, and the decks of the pool.
/// One per thread, as the `Core` it holds.
pub struct Environment {
    pub(crate) core: Core,
    /// The card database, and where it was read from.
    pub(crate) db: Arc<dyn CardDatabase>,
    pub(crate) cards: PathBuf,
    pub(crate) decks: HashMap<String, Deck>,
    catalog: Vec<Entry>,
    /// The decks no policy was written for: neither the pool's nor a theme's.
    unwritten: HashSet<String>,
    /// The rule of a deck that has one, run for its seat before its duels
    /// start ([`Duel::rule`]).
    rules: HashMap<String, String>,
    /// Printed card data.
    features: Features,
    /// OCGCore's flags of its duels ([`duel_flags`]).
    flags: u64,
}

/// Names the rules every duel of an environment is played by, where they are
/// not the bench's: `goat`.
pub const DUEL_RULES: &str = "YGO_DUEL_RULES";
/// OCGCore's `DUEL_MODE_GOAT`: Master Rule 1 with the rulings of 2005, as a
/// room of EDOPro plays the format.
pub const GOAT_RULES: u64 = 0x7_f80d_072c;

/// The flags of the rules of that name, the bench's Master Rule 1 for none.
fn duel_flags(rules: Option<&str>) -> Result<u64> {
    match rules {
        None | Some("") => Ok(DuelOptions::MASTER_RULE_1),
        Some("goat") => Ok(GOAT_RULES),
        Some(other) => Err(format!("{DUEL_RULES} is goat or not set, not {other:?}")),
    }
}

impl Environment {
    /// `cards` is the card database, `scripts` the card scripts and `decks`
    /// the folder of the policies' deck lists, then, as a search path has
    /// them, any folders of further lists: each `.ydk` a deck named by its
    /// file, its pilot the generic policy, or its theme's where it is a list
    /// of the policies' `themes`, and the `.lua` of its name beside it,
    /// where there is one, its rule.  `cards` and
    /// `scripts` are search paths as well: a database or a folder after the
    /// first adds the cards or the scripts those before it lack, and never
    /// replaces one, so that the duels of their cards play as they did.
    pub fn open(cards: &Path, scripts: &Path, decks: &Path) -> Result<Self> {
        let flags = duel_flags(std::env::var(DUEL_RULES).ok().as_deref())?;
        let databases = std::env::split_paths(cards).collect::<Vec<_>>();
        let script_folders = std::env::split_paths(scripts).collect::<Vec<_>>();
        let (cards, scripts) = (&databases[0], &script_folders[0]);
        // Its duels keep their arenas, which make luna's updates a tenth faster
        // than duels without (2026-11-03): a duel that fills its arena ends
        // there, as one whose script fails does.
        let mut core = Core::open(None, cards, scripts)?;
        let mut read = SqliteCards::open(cards).map_err(|e| format!("{}: {e}", cards.display()))?;
        for database in &databases[1..] {
            core.add_cards(database)?;
            read.add(database).map_err(|e| format!("{}: {e}", database.display()))?;
        }
        for folder in &script_folders[1..] {
            core.add_scripts(folder)?;
        }
        let db: Arc<dyn CardDatabase> = Arc::new(read);
        let features = features::open(&databases)?;
        let mut lists = HashMap::new();
        let mut catalog = Vec::new();
        let mut folders = std::env::split_paths(decks);
        let policies = folders.next().ok_or("no folder of deck lists")?;
        for entry in registry::POLICIES {
            let deck = Deck::load(&policies.join(format!("{}.ydk", entry.deck)))?;
            catalog.push(Entry {
                id: entry.id.to_owned(),
                deck: entry.deck.to_owned(),
                main: deck.main.clone(),
                extra: deck.extra.clone(),
            });
            lists.insert(entry.id.to_owned(), deck);
        }
        let mut unwritten = HashSet::new();
        let mut rules = HashMap::new();
        for folder in folders {
            let found = std::fs::read_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
            let mut files = found.filter_map(|entry| Some(entry.ok()?.path())).collect::<Vec<_>>();
            files.retain(|file| file.extension().is_some_and(|extension| extension == "ydk"));
            files.sort();
            for file in files {
                let id = file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                if lists.contains_key(&id) || registry::create(&id, db.clone()).is_some() {
                    return Err(format!("{}: there is a deck or a policy of that name", file.display()));
                }
                let deck = Deck::load(&file)?;
                catalog.push(Entry { id: id.clone(), deck: id.clone(), main: deck.main.clone(), extra: deck.extra.clone() });
                lists.insert(id.clone(), deck);
                let rule = file.with_extension("lua");
                if rule.is_file() {
                    rules.insert(id.clone(), std::fs::read_to_string(&rule).map_err(|e| format!("{}: {e}", rule.display()))?);
                }
                // A theme's pilot knows what its Deck was made of: another
                // list under that name is not the one it plays.
                let list = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
                if !THEMES.iter().copied().flatten().any(|entry| entry.id == id && entry.list == list) {
                    unwritten.insert(id);
                }
            }
        }
        Ok(Environment { core, db, cards: cards.to_owned(), decks: lists, catalog, unwritten, rules, features, flags })
    }

    /// The engine with its cards and scripts and no deck: it plays recorded
    /// duels on from where they stand ([`Setup::record`]), by the rules each
    /// was recorded with.
    pub fn without_decks(cards: &Path, scripts: &Path) -> Result<Self> {
        let read = SqliteCards::open(cards).map_err(|e| format!("{}: {e}", cards.display()))?;
        Ok(Environment {
            core: Core::open(None, cards, scripts)?,
            db: Arc::new(read),
            cards: cards.to_owned(),
            decks: HashMap::new(),
            catalog: Vec::new(),
            unwritten: HashSet::new(),
            rules: HashMap::new(),
            features: features::open(&[cards.to_owned()])?,
            flags: DuelOptions::MASTER_RULE_1,
        })
    }

    /// The rules of `deck`'s seat: its own, if it has one.
    fn rules(&self, deck: &str) -> Vec<String> {
        self.rules.get(deck).cloned().into_iter().collect()
    }

    /// The policy that pilots `deck`, where a seat names none.
    pub(crate) fn pilot<'a>(&self, deck: &'a str) -> &'a str {
        if self.unwritten.contains(deck) {
            "generic"
        } else {
            deck
        }
    }

    /// A decision as the arrays the policy reads.
    pub fn pack(&self, view: &View) -> Result<Packed> {
        pack::pack(view, &self.features)
    }

    /// Packed decisions as one batch: the tensors the model is given.
    pub fn batch(&self, decisions: &[&Packed]) -> Result<Batch> {
        pack::batch(decisions)
    }

    /// The decks of the pool.
    pub fn catalog(&self) -> &[Entry] {
        &self.catalog
    }

    pub(crate) fn deck(&self, id: &str) -> Result<Deck> {
        self.decks.get(id).cloned().ok_or_else(|| format!("no deck {id:?} in the pool"))
    }

    /// The list seat `player` of `setup` plays: the one read from its file,
    /// or its deck's own; a recorded duel's where the seat names no deck.
    fn list(&self, setup: &Setup, record: Option<&Recorded>, player: usize) -> Result<Deck> {
        if let (Some(record), "") = (record, setup.decks[player].as_str()) {
            return Ok(record.decks[player].clone());
        }
        let own = self.deck(&setup.decks[player])?;
        match &setup.lists[player] {
            Some(path) => Deck::load(path),
            None => Ok(own),
        }
    }

    /// Start a duel.  Nothing is played until [`Episode::advance`].
    pub fn start(&self, setup: &Setup) -> Result<Episode<'_>> {
        let record = setup.record.as_ref().map(Recorded::from_json).transpose()?;
        let lists = [self.list(setup, record.as_ref(), 0)?, self.list(setup, record.as_ref(), 1)?];
        let options = DuelOptions {
            flags: self.flags,
            life_points: setup.life_points.unwrap_or([DuelOptions::LIFE_POINTS; 2]),
            ..DuelOptions::seeded(setup.seed)
        };
        // A recorded duel runs the rules it was recorded with.
        let rules = [self.rules(&setup.decks[0]), self.rules(&setup.decks[1])];
        let mut duel = match &record {
            Some(record) => record.duel(&self.core)?,
            None => self.core.deal_ruled(&options, &lists, &rules)?,
        };
        if setup.seats.iter().any(|seat| seat.full) {
            duel.refresh_with(query::CURRENT);
        }
        // Kept whatever the setup asks, for a duel the engine stops.
        let kept = match &record {
            Some(record) => Recorded { responses: Vec::new(), ..record.clone() },
            None => Recorded { rules, ..Recorded::dealt(&options, &lists) },
        };
        let mut answers = [VecDeque::new(), VecDeque::new()];
        for (player, answer) in record.into_iter().flat_map(|record| record.responses) {
            answers.get_mut(player as usize).ok_or("a recorded answer names no seat")?.push_back(answer);
        }
        let mut seats = Vec::new();
        for (player, seat) in setup.seats.iter().enumerate() {
            if seat.control == Control::Record && setup.record.is_none() {
                return Err(format!("seat {player} plays a record and none is given"));
            }
            if seat.handover && seat.control != Control::Record {
                return Err(format!("seat {player} is handed over to a caller, and only a recorded seat is"));
            }
            if (seat.kept || seat.full) && !matches!(seat.control, Control::Caller | Control::Record) {
                return Err(format!("seat {player} keeps what it saw, and only a caller's seat does, or a recorded one"));
            }
            if seat.sighted && (seat.kept || seat.full || !matches!(seat.control, Control::Caller | Control::Record)) {
                return Err(format!(
                    "seat {player} sees the hidden cards, and only a caller's seat does, or a recorded one, shown nothing more"
                ));
            }
            if seat.cheat.is_some_and(|cheat| cheat.swap > 0.0) && setup.keep_record {
                return Err(format!("seat {player} is dealt what it needs, and such a duel's record does not play again"));
            }
            if seat.cheat.is_some() && seat.control != Control::Pilot {
                return Err(format!("seat {player} cheats, and only a pilot's seat does"));
            }
            if seat.certain && !seat.full {
                return Err(format!("seat {player} is shown what it can work out, and only a full seat is"));
            }
            let id = seat.policy.as_deref().unwrap_or(self.pilot(&setup.decks[player]));
            let beside = !seat.alone && !seat.full && seat.control != Control::Outside;
            let pilot = if seat.control == Control::Pilot || beside {
                // The bench seeds seat `p` with `seed + p`.
                let seed = setup.seed.wrapping_add(player as u64);
                Some(ygo_policies_themes::create_seeded(id, self.db.clone(), seed).ok_or_else(|| format!("no policy {id:?}"))?)
            } else {
                None
            };
            let start = duel.start_message(player as u8);
            let table = match (seat.full, seat.kept) {
                (true, _) => Table::full,
                (false, true) => Table::kept,
                (false, false) => Table::new,
            };
            let mut table = table(self.db.clone(), player as u8);
            if seat.remembers || seat.certain {
                table = table.remembering();
            }
            if seat.certain {
                table = table.certain();
            }
            table.feed(&start, &mut [])?;
            let sees = (setup.whole || setup.hidden) && (seat.control == Control::Caller || seat.handover);
            let sight = if sees || seat.sighted || seat.cheat.is_some() {
                let mut sight = Sight::new(self.db.clone(), player as u8);
                sight.feed(&start)?;
                Some(sight)
            } else {
                None
            };
            seats.push(Seat {
                table,
                control: seat.control,
                options: Options {
                    delegate_placement: setup.options.delegate_placement || seat.full,
                    ..setup.options.clone()
                },
                pilot,
                observe: seat.observe,
                handover: seat.handover,
                trail: Trail::default(),
                sight,
                sighted: seat.sighted,
                followers: Vec::new(),
                heard: Vec::new(),
                chain_pass: seat.chain_pass,
                chain_order: seat.chain_order,
                chain_withhold: seat.chain_withhold,
                levers: Levers::default(),
                count_kept: seat.count_kept.then(KeptCount::default),
                remembers: seat.remembers || seat.kept || seat.full,
                cheat: seat.cheat.map(|cheat| Cheat::new(cheat, self.db.clone(), setup.seed)),
            });
        }
        let seats: [Seat; 2] = seats.try_into().map_err(|_| "a duel has two seats".to_owned())?;
        Ok(Episode {
            duel,
            lists,
            seats,
            limit: setup.limit,
            answers,
            kept,
            keep_record: setup.keep_record,
            pending: None,
            samples: Vec::new(),
            levered: Vec::new(),
            whole: None,
            whole_wanted: setup.whole,
            whole_deck: setup.whole_deck,
            hidden: Vec::new(),
            hidden_wanted: setup.hidden,
            follow: setup.follow,
            labels: Vec::new(),
            decisions: 0,
            turns: 0,
            turn_of: 0,
            ends: Vec::new(),
            watched: None,
            digest: 0xcbf29ce484222325,
            departures: 0,
            over: None,
            refreshes: Refreshes::default(),
            request: None,
        })
    }
}

struct Seat {
    table: Table,
    control: Control,
    /// What is kept from its network: the setup's, but that a seat that draws
    /// its zones ([`Table::draws_zones`]) is asked for none.
    options: Options,
    /// Plays a pilot's seat; is asked alongside a caller's or a recorded one.
    pilot: Option<Box<dyn Policy>>,
    observe: bool,
    /// A recorded seat that is a caller once its record runs out.
    handover: bool,
    /// Its own earlier answers and the transaction it is in.
    trail: Trail,
    /// The duel from its side with nothing hidden but the Decks' order, for
    /// a caller's seat whose setup asks for it.
    sight: Option<Sight>,
    /// Whether it is shown its decisions so ([`SeatSetup::sighted`]).
    sighted: bool,
    /// The cards of its decisions followed to their horizon, where the
    /// setup asks for it: of a transaction, its last decision's.
    followers: Vec<Follower>,
    /// An outside seat's messages since its last prompt, as the seat's
    /// client would receive them.
    heard: Vec<Vec<u8>>,
    /// The chain levers the setup turns on, and what they answered or would
    /// have answered.
    chain_pass: bool,
    chain_order: bool,
    chain_withhold: u32,
    levers: Levers,
    /// What its kept view named beyond its own, where its setup asks.
    count_kept: Option<KeptCount>,
    /// Whether its worlds leave the cards it can still tell apart where they
    /// are ([`SeatSetup::remembers`]).
    remembers: bool,
    /// What a pilot's seat that cheats does beyond its pilot.
    cheat: Option<Cheat>,
}

/// The field as it was last refreshed, a location at a time: the bytes of its
/// `MSG_UPDATE_DATA` and what they decode to.  A refresh is most often the
/// one before it byte for byte (84% of those before a selection in games
/// between pilots), and is then not decoded again.
#[derive(Default, Clone)]
struct Refreshes {
    last: Vec<(Vec<u8>, Message)>,
}

impl Refreshes {
    /// What a refresh decodes to, as `message::parse` decodes it.
    fn decode(&mut self, bytes: &[u8]) -> Result<Message> {
        // The refreshes of a location begin with the same three bytes: the
        // message's id, the player and the location.
        let location = |kept: &[u8]| kept.len() >= 3 && bytes.len() >= 3 && kept[..3] == bytes[..3];
        let at = self.last.iter().position(|(kept, _)| location(kept));
        if let Some(at) = at {
            if self.last[at].0 == bytes {
                return Ok(self.last[at].1.clone());
            }
        }
        let decoded = message::parse(bytes).map_err(|e| e.to_string())?;
        if bytes.first() == Some(&msg::UPDATE_DATA) && bytes.len() >= 3 {
            let kept = (bytes.to_vec(), decoded.clone());
            match at {
                Some(at) => self.last[at] = kept,
                None => self.last.push(kept),
            }
        }
        Ok(decoded)
    }
}

/// A selection being answered.
#[derive(Clone)]
struct Pending {
    player: usize,
    asked: Asked,
    /// The selection message, for the digest.
    message: Vec<u8>,
    step: usize,
    /// The choices of the step the caller was shown and has not answered.
    shown: Option<Vec<usize>>,
    /// The lever that would have answered the step shown, and its answer.
    lever: Option<(Lever, usize)>,
}

impl Seat {
    /// The step `pending` is at as this seat is shown it, `open` the choices
    /// it is offered: with nothing hidden but the Decks' order where it is
    /// sighted ([`SeatSetup::sighted`]).
    fn shown(&self, pending: &Pending, open: &[usize], at: (usize, usize)) -> View {
        match &self.sight {
            Some(sight) if self.sighted => {
                let observation = sight.observation(pending.player as u8, &Default::default());
                self.table.show_whole(sight, &observation, &pending.asked, open, &self.trail, at)
            }
            _ => self.table.show(&pending.asked, open, &self.trail, at),
        }
    }

    /// A copy that goes on as this seat would, its pilot's memory and
    /// chance with it.
    fn fork(&self) -> Result<Seat> {
        let pilot = match &self.pilot {
            Some(pilot) => Some(pilot.fork().ok_or("a seat's pilot cannot be copied")?),
            None => None,
        };
        Ok(Seat {
            table: self.table.clone(),
            control: self.control,
            options: self.options.clone(),
            pilot,
            observe: self.observe,
            handover: self.handover,
            trail: self.trail.clone(),
            sight: self.sight.clone(),
            sighted: self.sighted,
            followers: self.followers.clone(),
            heard: self.heard.clone(),
            chain_pass: self.chain_pass,
            chain_order: self.chain_order,
            chain_withhold: self.chain_withhold,
            levers: self.levers,
            count_kept: self.count_kept.clone(),
            remembers: self.remembers,
            cheat: self.cheat.clone(),
        })
    }
}

/// An episode at a caller's decision that waits for its answer: the
/// engine's snapshot of the duel and all the episode keeps beside it
/// ([`Episode::save`]).  [`Episode::restore`] takes the episode back to it as
/// often as it is asked, so that a search plays a decision's answers on
/// from it one after another in the one duel, none played again from the
/// deal.
pub struct Saved {
    snapshot: Snapshot,
    seats: [Seat; 2],
    answers: [VecDeque<Vec<u8>>; 2],
    kept: Recorded,
    pending: Option<Pending>,
    samples: Vec<View>,
    levered: Vec<bool>,
    whole: Option<View>,
    hidden: Vec<Hidden>,
    labels: Vec<Label>,
    decisions: usize,
    turns: u32,
    /// Whose turn it is, and the cards as every turn before it left them.
    turn_of: u8,
    ends: Vec<TurnEnd>,
    digest: u64,
    departures: usize,
    refreshes: Refreshes,
}

impl Saved {
    /// The bytes of the engine's image of the duel it holds, where the
    /// engine tells them.
    pub fn bytes(&self) -> Option<u64> {
        self.snapshot.byte_len()
    }
}

/// One duel.  [`Episode::advance`] runs it until the caller has to decide or
/// the duel ends.
pub struct Episode<'a> {
    duel: Duel<'a>,
    /// The list each seat plays.
    lists: [Deck; 2],
    seats: [Seat; 2],
    limit: usize,
    /// The recorded answers each seat has yet to give.
    answers: [VecDeque<Vec<u8>>; 2],
    kept: Recorded,
    keep_record: bool,
    pending: Option<Pending>,
    samples: Vec<View>,
    /// Beside each of `samples`, whether the pass lever would answer it.
    levered: Vec<bool>,
    /// The decision the caller is shown, with nothing hidden, where the
    /// setup asks for it, and how many of each Deck's next cards that shows.
    whole: Option<View>,
    whole_wanted: bool,
    whole_deck: usize,
    /// The other player's cards the decision does not show, where the setup
    /// asks for them.
    hidden: Vec<Hidden>,
    hidden_wanted: bool,
    /// Whether the cards of a caller's decisions are followed, and the
    /// labels of those that reached their horizon, to hand out.
    follow: bool,
    labels: Vec<Label>,
    decisions: usize,
    turns: u32,
    /// Whose turn it is, and the cards as every turn before it left them.
    turn_of: u8,
    ends: Vec<TurnEnd>,
    /// The turn a caller asked to be told the end of, and that end once it came.
    watched: Option<Option<End>>,
    digest: u64,
    departures: usize,
    over: Option<Over>,
    refreshes: Refreshes,
    /// An outside seat's prompt to hand out.
    request: Option<Request>,
}

impl Episode<'_> {
    /// Run the duel until the caller has to decide, or to its end.  The
    /// decisions of observed seats answered on the way come with it.
    pub fn advance(&mut self) -> Result<Event> {
        loop {
            if let Some(over) = &self.over {
                let samples = std::mem::take(&mut self.samples);
                let levered = std::mem::take(&mut self.levered);
                let labels = std::mem::take(&mut self.labels);
                return Ok(Event {
                    samples,
                    levered,
                    decision: None,
                    whole: None,
                    hidden: Vec::new(),
                    labels,
                    outside: None,
                    over: Some(over.clone()),
                });
            }
            if self.pending.is_none() {
                self.run()?;
                continue;
            }
            if let Some(decision) = self.settle()? {
                let samples = std::mem::take(&mut self.samples);
                let levered = std::mem::take(&mut self.levered);
                let labels = std::mem::take(&mut self.labels);
                return Ok(Event {
                    samples,
                    levered,
                    decision: Some(decision),
                    whole: self.whole.take(),
                    hidden: std::mem::take(&mut self.hidden),
                    labels,
                    outside: None,
                    over: None,
                });
            }
            if let Some(request) = self.request.take() {
                let samples = std::mem::take(&mut self.samples);
                let levered = std::mem::take(&mut self.levered);
                let labels = std::mem::take(&mut self.labels);
                return Ok(Event {
                    samples,
                    levered,
                    decision: None,
                    whole: None,
                    hidden: Vec::new(),
                    labels,
                    outside: Some(request),
                    over: None,
                });
            }
        }
    }

    /// Answer the decision [`Episode::advance`] returned with one of its choices.
    pub fn choose(&mut self, index: usize) -> Result<()> {
        let pending = self.pending.as_mut().ok_or("no decision is waiting for an answer")?;
        let open = pending.shown.take().ok_or("no decision is waiting for an answer")?;
        let Some(&choice) = open.get(index) else {
            let offered = open.len();
            pending.shown = Some(open);
            return Err(format!("choice {index} of a decision that offers {offered}"));
        };
        if let Some((lever, would)) = pending.lever.take() {
            self.seats[pending.player].levers.shown(lever, choice != would);
        }
        let seat = &mut self.seats[pending.player];
        let decision = pending.asked.decision();
        let decision_ends = decision.choices[choice].kind == ChoiceKind::EndTurn;
        seat.trail.remember(&decision.choices[choice], seat.options.history);
        seat.trail.note(decision, choice);
        seat.table.answered(&pending.asked, choice);
        pending.step += 1;
        let (player, ends) = (pending.player, decision_ends);
        if let Some(response) = pending.asked.answer(choice) {
            if ends {
                self.stack(1 - player)?;
            }
            self.respond(response);
        }
        Ok(())
    }

    /// Where `player`'s seat cheats, its next draw made the card it needs, as
    /// the other seat ends its turn.  The engine exchanges two cards of the
    /// Deck without a message: neither seat is told.
    fn stack(&mut self, player: usize) -> Result<()> {
        let seat = &mut self.seats[player];
        let (Some(cheat), Some(sight)) = (&mut seat.cheat, &seat.sight) else { return Ok(()) };
        let Some(needs) = cheat.needs(&sight.observation(player as u8, &Default::default())) else { return Ok(()) };
        let deck = u32::from(location::DECK);
        let count = self.duel.count(player as u8, deck)?;
        let next = next_cards(&self.duel, player as u8, count as usize)?;
        let Some(found) = needs.iter().find_map(|code| next.iter().position(|card| card == code)) else { return Ok(()) };
        if found > 0 && self.duel.swap(player as u8, (deck, count - 1), (deck, count - 1 - found as u32))? {
            cheat.dealt();
        }
        Ok(())
    }

    /// Answer the prompt of an outside seat that [`Episode::advance`] handed
    /// out, with the engine's own bytes.  An answer the engine does not take
    /// stops the duel at the next [`Episode::advance`]: the engine rejects it.
    pub fn answer(&mut self, response: &[u8]) -> Result<()> {
        let waiting = self.pending.as_ref().is_some_and(|pending| {
            self.seats[pending.player].control == Control::Outside && pending.shown.is_some()
        });
        if !waiting {
            return Err("no outside seat's prompt is waiting for an answer".into());
        }
        self.respond(response.to_vec());
        Ok(())
    }

    /// Keep the episode as it stands at the caller's decision that waits
    /// for its answer, to go back to with [`Episode::restore`].
    pub fn save(&mut self) -> Result<Saved> {
        let pending = self.pending.as_ref().ok_or("no decision waits to be saved")?;
        if pending.shown.is_none() || self.seats[pending.player].control != Control::Caller {
            return Err("an episode is saved at a caller's decision that waits for its answer".into());
        }
        let snapshot = self.duel.snapshot()?;
        Ok(Saved {
            snapshot,
            seats: [self.seats[0].fork()?, self.seats[1].fork()?],
            answers: self.answers.clone(),
            kept: self.kept.clone(),
            pending: self.pending.clone(),
            samples: self.samples.clone(),
            levered: self.levered.clone(),
            whole: self.whole.clone(),
            hidden: self.hidden.clone(),
            labels: self.labels.clone(),
            decisions: self.decisions,
            turns: self.turns,
            turn_of: self.turn_of,
            ends: self.ends.clone(),
            digest: self.digest,
            departures: self.departures,
            refreshes: self.refreshes.clone(),
        })
    }

    /// Go back to `saved`, which this episode kept ([`Episode::save`]): the
    /// duel and all the episode keeps beside it as they were at that
    /// decision, which waits for its answer again, whatever was played
    /// since, to the duel's end or not.
    pub fn restore(&mut self, saved: &Saved) -> Result<()> {
        self.duel.restore(&saved.snapshot)?;
        self.seats = [saved.seats[0].fork()?, saved.seats[1].fork()?];
        self.answers = saved.answers.clone();
        self.kept = saved.kept.clone();
        self.pending = saved.pending.clone();
        self.samples = saved.samples.clone();
        self.levered = saved.levered.clone();
        self.whole = saved.whole.clone();
        self.hidden = saved.hidden.clone();
        self.labels = saved.labels.clone();
        self.decisions = saved.decisions;
        self.turns = saved.turns;
        self.turn_of = saved.turn_of;
        self.ends.clone_from(&saved.ends);
        self.digest = saved.digest;
        self.departures = saved.departures;
        self.refreshes = saved.refreshes.clone();
        self.over = None;
        self.watched = None;
        self.request = None;
        Ok(())
    }

    /// Keep how the turn under way ends, until the duel is restored: the cards
    /// as it leaves them, before the next draw ([`crate::board`]).
    pub fn watch_turn(&mut self) {
        self.watched = Some(None);
    }

    /// How the turn [`Episode::watch_turn`] was called in ended: `None` while
    /// it goes on, and where the duel stopped in it without having ended.
    pub fn turn_ended(&self) -> Option<End> {
        let over = || self.over.as_ref().filter(|over| over.failure.is_none() && !over.limit).map(|over| End::Over(over.winner.filter(|winner| *winner < 2)));
        self.watched.as_ref().and_then(|end| end.clone().or_else(over))
    }

    /// The record of the duel so far, which plays again up to here.
    pub fn record(&self) -> serde_json::Value {
        self.kept.to_json()
    }

    /// The answers given so far, each with the seat that gave it, as the
    /// engine took them.
    pub fn responses(&self) -> &[(u8, Vec<u8>)] {
        &self.kept.responses
    }

    /// Go on with a recorded duel whose seats were handed over: `answers`,
    /// each with the seat that gave it, are the ones it was given since, from
    /// the decision that waits on.  The seats follow them as they did the
    /// record's own, and are handed over again where these end.
    pub fn follow(&mut self, answers: impl IntoIterator<Item = (u8, Vec<u8>)>) -> Result<()> {
        if !self.seats.iter().all(|seat| seat.handover) {
            return Err("only a recorded duel handed over goes on by a record".into());
        }
        let pending = self.pending.as_mut().ok_or("no decision waits to go on from")?;
        if pending.step > 0 {
            return Err("a duel goes on by a record from a decision not yet begun".into());
        }
        pending.shown = None;
        for (player, answer) in answers {
            self.answers.get_mut(player as usize).ok_or("a recorded answer names no seat")?.push_back(answer);
        }
        for seat in &mut self.seats {
            seat.control = Control::Record;
        }
        Ok(())
    }

    /// Deal again what the seat whose decision waits cannot see, as the
    /// policies' staged search deals a world of a decision
    /// (`ygo_policies_search::worlds::HiddenWorlds`): the order of its own
    /// Deck, and the other player's Deck, hand, Set Spells and Traps and the
    /// Set monsters the seat does not know, each from the cards that can be
    /// there; a card the seat's view knows stays where it is, and the cards it
    /// keeps of a hand shuffled since ([`Table::kept`]) stay in that hand.
    /// The engine's chance from here is drawn again as well, both from `seed`.
    /// Both seats are shown the field as it is dealt, which shows the deciding
    /// seat the same, its decision waiting as it was.
    ///
    /// Only a duel played on from one of its decisions to look ahead is
    /// dealt: it is no longer the duel of its seed and answers, and its
    /// record does not play again.  `false` where the world cannot be dealt
    /// (a face-down banished card the seat does not know, which a world
    /// leaves where it is; too few cards to deal; a card the seat keeps of a
    /// hand that does not hold it; a swap the engine refuses):
    /// the duel ends there unanswered, as one the engine stops, with that as
    /// its failure.
    pub fn deal(&mut self, seed: u64) -> Result<bool> {
        self.deal_from(seed, None, false)
    }

    /// Whether [`Episode::deal`] can deal any world here.  Where it cannot, a
    /// world it does deal happens to leave a card where it truly lies, one a
    /// chain holds or a Set monster that was attacked: the worlds that could
    /// be dealt would tell the deciding seat which card that is, so a search
    /// made where people play leaves such a decision alone.
    pub fn dealable(&self) -> Result<bool> {
        let viewer = self.pending.as_ref().ok_or("no decision waits to deal a world from")?.player;
        let observation = &*self.known_to(viewer);
        let (viewer, other) = (viewer as u8, 1 - viewer as u8);
        // The cards a seat remembers of a hand lie anywhere in it.
        let known = without_hand(known_slots(observation), other);
        Ok(!unknown_banished(observation)
            && held_slots(&self.duel, observation, other).is_ok()
            && relist::lets_go(&self.duel, viewer, &known, &unknown_set_monsters(observation, viewer))?)
    }

    /// What `viewer`, whose decision waits, knows of the duel, by which a
    /// world is dealt: what it is shown, or what it remembers of it.
    fn known_to(&self, viewer: usize) -> Cow<'_, Observation> {
        match &self.pending {
            Some(pending) if !self.seats[viewer].remembers => Cow::Borrowed(&pending.asked.observation),
            _ => Cow::Owned(self.seats[viewer].table.remembered()),
        }
    }

    /// Put the copies of every card the seat whose decision waits cannot see
    /// in the engine's own order, each card staying what it is where it is.
    /// The engine tells two copies of a card apart, and draws a card at
    /// random by it; a world says which cards lie where, not which copies.
    /// After this the worlds of a decision are the same to the last step
    /// whatever the hidden cards truly are ([`Episode::deal`]): a search made
    /// where people play is held to that.  So are the cards the seat
    /// remembers of a hand that was shuffled put where it thinks of them, for
    /// it cannot tell where in the hand they are.  An error where the engine
    /// holds one of them in its place, which only a decision no world is to be
    /// dealt at does ([`Episode::dealable`]).
    pub fn even_copies(&mut self) -> Result<()> {
        let viewer = self.pending.as_ref().ok_or("no decision waits to put copies in order at")?.player;
        let observation = self.known_to(viewer).into_owned();
        let (viewer, other) = (viewer as u8, 1 - viewer as u8);
        put_held(&mut self.duel, &observation, other)?;
        let known = without_hand(known_slots(&observation), other);
        let held: Vec<u32> = shown_in_hand(&observation, other).into_iter().map(|(place, _)| place).collect();
        relist::even_copies(&mut self.duel, viewer, &known, &unknown_set_monsters(&observation, viewer), &held)
    }

    /// Of a world just dealt, let the engine list what its cards may do in an
    /// order that tells nothing of how they lay before ([`Episode::deal`]).
    /// It offers two copies of a card in that order, and else a play could
    /// turn out otherwise by the hidden cards as they truly are.
    pub fn even_effects(&mut self) -> Result<()> {
        let viewer = self.pending.as_ref().ok_or("no decision waits to put effects in order at")?.player;
        let observation = self.known_to(viewer).into_owned();
        let (viewer, other) = (viewer as u8, 1 - viewer as u8);
        let known = without_hand(known_slots(&observation), other);
        relist::even_effects(&mut self.duel, viewer, &known, &unknown_set_monsters(&observation, viewer))
    }

    /// Leave the other seat, of its own earlier answers, those the seat whose
    /// decision waits saw it give ([`Trail::keep_what_was_seen`]).  Its network
    /// reads them at every decision, and the others name the cards it truly
    /// Set and tell the windows at which it truly had something to activate: a
    /// world would be played on by what lies hidden ([`Episode::deal`]).
    pub fn even_trail(&mut self) -> Result<()> {
        let viewer = self.pending.as_ref().ok_or("no decision waits to leave a trail at")?.player;
        self.seats[1 - viewer].trail.keep_what_was_seen();
        Ok(())
    }

    /// Put the cards of the other player's hand in another order, drawn from
    /// `seed`, and tell nobody: what a test of a look ahead's fairness does to
    /// the duel ([`Episode::even_copies`]).
    pub fn stir_hand(&mut self, seed: u64) -> Result<()> {
        let viewer = self.pending.as_ref().ok_or("no decision waits to stir a hand at")?.player;
        let (other, hand) = (1 - viewer as u8, u32::from(location::HAND));
        let mut seed = seed;
        for last in (1..self.duel.count(other, hand)?).rev() {
            seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            let with = ((seed >> 33) % u64::from(last + 1)) as u32;
            if with != last {
                self.duel.swap(other, (hand, last), (hand, with))?;
            }
        }
        Ok(())
    }

    /// Draw the engine's chance from here again from `seed`, as
    /// [`Episode::deal`] does, and leave every card where it truly lies: what
    /// a duel is played on from by one who sees the hidden cards.
    pub fn redraw(&mut self, seed: u64) -> Result<()> {
        self.duel.reseed(seed ^ RESEEDED)
    }

    /// Deal a world as [`Episode::deal`] does, but from another list than
    /// the other player's own where one is given: their hidden cards, those
    /// of their Extra Deck among them, are first replaced by the ones that
    /// list would hide there, the list less every card of theirs the seat
    /// knows where it is.  With `anew` every one of them is replaced, those
    /// both lists hold too: the player's own list so dealt is the world
    /// [`Episode::deal`] deals.
    ///
    /// Nor can a world be dealt from a list that is not theirs by what is
    /// known: of another size, or without a card known to be theirs, or
    /// with none left for a card they have Set.
    pub fn deal_from(&mut self, seed: u64, list: Option<&Deck>, anew: bool) -> Result<bool> {
        let pending = self.pending.as_ref().ok_or("no decision waits to deal a world from")?;
        if pending.shown.is_none() || self.seats[pending.player].control != Control::Caller {
            return Err("a world is dealt from a caller's decision that waits for its answer".into());
        }
        let viewer = pending.player;
        if self.seats[viewer].sighted {
            return Err("a seat that sees the hidden cards has no other world to deal: redraw the chance".into());
        }
        let observation = &self.known_to(viewer).into_owned();
        let (mut known, monsters) = (known_slots(observation), unknown_set_monsters(observation, viewer as u8));
        if unknown_banished(observation) {
            self.cut_off("a world cannot be dealt: a face-down banished card the seat does not know".into());
            return Ok(false);
        }
        let other = 1 - viewer;
        if self.seats[viewer].remembers {
            let hand = match held_slots(&self.duel, observation, other as u8) {
                Ok(hand) => hand,
                Err(failure) => {
                    self.cut_off(format!("a world cannot be dealt: {failure}"));
                    return Ok(false);
                }
            };
            known = without_hand(known, other as u8);
            known.extend(hand.into_iter().map(|sequence| (other as u8, u32::from(location::HAND), sequence)));
        }
        let listed = match list {
            Some(list) => relist(&mut self.duel, other as u8, &self.lists[other], list, &known, &monsters, anew).map(|_| ()),
            None => Ok(()),
        };
        let dealt = listed.and_then(|()| self.duel.snapshot()).and_then(|root| {
            HiddenWorlds::with_known(known).with_monsters(monsters).restore(&mut self.duel, &root, viewer as u8, seed)
        });
        if let Err(failure) = dealt.and_then(|()| self.duel.reseed(seed ^ RESEEDED)) {
            self.cut_off(format!("a world cannot be dealt: {failure}"));
            return Ok(false);
        }
        // The field refreshed, as before every selection: the other seat sees
        // its cards as dealt, and what moved is hidden from the deciding one.
        for update in self.duel.field() {
            let decoded = self.refreshes.decode(&update)?;
            for seat in &mut self.seats {
                if let Some(sight) = &mut seat.sight {
                    sight.update(&decoded);
                }
                seat.table.update(decoded.clone(), &mut seat.followers)?;
            }
        }
        Ok(true)
    }

    /// Let the engine run until it asks a seat or the duel ends.
    fn run(&mut self) -> Result<()> {
        let stepped = self.duel.step();
        let step = match stepped {
            Ok(step) => step,
            // An error the engine reported: a card's script failed, or the
            // duel's arena is full.  The duel cannot go on, and ends there.
            // Any other error is of the messages read, and stops the caller.
            Err(message) if !self.duel.errors().is_empty() => {
                self.cut_off(message);
                return Ok(());
            }
            Err(message) => return Err(message),
        };
        let mut pending = None;
        let mut unanswered = None;
        'messages: for sent in &step.messages {
            if !sent.refresh {
                for (player, seat) in self.seats.iter_mut().enumerate() {
                    if seat.control == Control::Outside {
                        if let Some(heard) = redact(&sent.bytes, Some(player as u8)).map_err(|e| e.to_string())? {
                            seat.heard.push(heard.into_owned());
                        }
                    }
                }
            }
            if !sent.refresh {
                match sent.bytes.first() {
                    Some(&msg::RETRY) => return Err("the engine rejected an answer".into()),
                    Some(&msg::NEW_TURN) => {
                        // The end of a turn is the horizon of every decision
                        // still followed: seen as the turn ended.
                        self.finish_followers();
                        if self.turns > 0 {
                            self.ends.push(self.turn_end());
                        }
                        if let Some(end @ None) = &mut self.watched {
                            let life = self.seats[0].table.observation().life_points;
                            *end = Some(End::Left(Board::of(&self.duel, life.map(|points| points.max(0) as u32))?));
                        }
                        self.turns += 1;
                        self.turn_of = sent.bytes.get(1).copied().unwrap_or(0) & 1;
                    }
                    _ => {}
                }
            }
            if matches!(sent.bytes.first(), Some(&msg::UPDATE_DATA) | Some(&msg::UPDATE_CARD)) {
                // Most of what a seat is fed is the field's refresh, which a
                // seat on its own would redact and decode for itself: it is
                // decoded once, or not at all when it is the refresh of its
                // location before it, and each seat shown its part of it.
                let update = self.refreshes.decode(&sent.bytes)?;
                let [first, second] = &mut self.seats;
                for sight in [&mut first.sight, &mut second.sight].into_iter().flatten() {
                    sight.update(&update);
                }
                first.table.update(update.clone(), &mut first.followers)?;
                second.table.update(update, &mut second.followers)?;
                continue;
            }
            for (player, seat) in self.seats.iter_mut().enumerate() {
                if let Some(sight) = &mut seat.sight {
                    sight.feed(&sent.bytes)?;
                }
                let asked = match seat.table.feed(&sent.bytes, &mut seat.followers) {
                    // A selection the seat's rules leave no answer: the duel
                    // cannot go on either, and ends there.
                    Err(message) if message == NO_LEGAL_ANSWER => {
                        unanswered = Some(message);
                        break 'messages;
                    }
                    fed => fed?,
                };
                if let Some(asked) = asked {
                    if pending.is_some() {
                        return Err("two seats are asked in one batch of messages".into());
                    }
                    pending = Some(Pending { player, asked, message: sent.bytes.clone(), step: 0, shown: None, lever: None });
                }
            }
        }
        if let Some(message) = unanswered {
            self.cut_off(message);
            return Ok(());
        }
        if matches!(step.state, State::Over(_)) || self.decisions >= self.limit {
            self.finish_followers();
            let (winner, reason) = match step.state {
                State::Over(Some(outcome)) => (Some(outcome.winner), Some(outcome.reason)),
                State::Over(None) => return Err("the engine stopped without naming a winner".into()),
                _ => (None, None),
            };
            self.over = Some(Over {
                winner,
                reason,
                turns: self.turns,
                left: winner.map(|_| self.left()),
                ends: std::mem::take(&mut self.ends),
                decisions: self.decisions,
                limit: winner.is_none(),
                digest: format!("{:016x}", self.digest),
                departures: self.departures,
                record: self.keep_record.then(|| self.kept.to_json()),
                failure: None,
                levers: [self.seats[0].levers, self.seats[1].levers],
                kept: [self.seats[0].count_kept.clone(), self.seats[1].count_kept.clone()],
                baited: [0, 1].map(|player: usize| self.seats[player].cheat.as_ref().map(Cheat::counts)),
            });
            return Ok(());
        }
        match pending {
            None if step.state == State::Awaiting => Err("the engine waits and no seat was asked".into()),
            None => Ok(()),
            Some(pending) => {
                self.seats[pending.player].trail.asked(pending.asked.decision());
                self.pending = Some(pending);
                Ok(())
            }
        }
    }

    /// Answer the pending selection as far as it goes without the caller.
    /// The decision comes back when the caller has to take it.
    fn settle(&mut self) -> Result<Option<View>> {
        let pending = self.pending.as_mut().expect("a selection is pending");
        if pending.shown.is_some() {
            return Err("the decision has not been answered".into());
        }
        let seat = &mut self.seats[pending.player];
        if seat.handover && seat.control == Control::Record && self.answers[pending.player].is_empty() {
            seat.control = Control::Caller;
        }
        let response = match seat.control {
            Control::Outside => {
                let heard = std::mem::take(&mut seat.heard);
                self.request = Some(outside_request(&self.duel, pending.player as u8, heard)?);
                // Waiting for its answer: nothing for a caller to choose.
                pending.shown = Some(Vec::new());
                return Ok(None);
            }
            Control::Pilot => loop {
                let pilot = seat.pilot.as_mut().expect("a pilot's seat has its pilot");
                let choice = match (&mut seat.cheat, &seat.sight) {
                    (Some(cheat), Some(sight)) => {
                        let whole = sight.observation(pending.player as u8, &Default::default());
                        cheat.ask(pilot.as_mut(), &pending.asked.observation, pending.asked.decision(), &whole)
                    }
                    _ => ask(pilot.as_mut(), &pending.asked),
                };
                report(seat, pending, self.decisions, choice, Some(choice), &mut self.samples, &mut self.levered);
                if let Some(response) = pending.asked.answer(choice) {
                    break response;
                }
            },
            // An answer that no choice of the selection leads to, recorded of a
            // seat with no pilot beside it: a person's, which their client let
            // them give and no seat offers, as a card they picked unselected
            // again.  The engine is given it as it was given then, and nothing
            // of it is reported or remembered: the engine asks again, or goes
            // on, and the record with it.  An answer that fits no question of
            // the duel is still found out: the engine rejects it.  A pilot
            // beside the seat is kept in step with every answer, so a seat
            // with one still refuses it.
            Control::Record
                if seat.pilot.is_none()
                    && self.answers[pending.player]
                        .front()
                        .is_some_and(|recorded| pending.asked.toward(recorded).is_none()) =>
            {
                self.answers[pending.player].pop_front().expect("the recorded answer looked at")
            }
            Control::Record => {
                let player = pending.player;
                let recorded = self.answers[player].pop_front().ok_or("the record ends before the duel does")?;
                // The pilot answers the selection its own way first, as it
                // did when the duel was played: it stays in step with the
                // recorded one, and a selection it answers as recorded is
                // walked through in its own order of picks.
                let own = seat.pilot.as_mut().map(|pilot| {
                    let mut asked = pending.asked.clone();
                    let mut path = Vec::new();
                    loop {
                        let choice = ask(pilot.as_mut(), &asked);
                        path.push(choice);
                        if let Some(response) = asked.answer(choice) {
                            break (path, response);
                        }
                    }
                });
                let followed = own.as_ref().is_some_and(|(_, response)| pending.asked.same(response, &recorded));
                if own.is_some() && !followed {
                    self.departures += 1;
                }
                let mut walked = 0;
                loop {
                    let choice = match &own {
                        Some((path, _)) if followed => path[walked],
                        _ => pending
                            .asked
                            .toward(&recorded)
                            .ok_or("a recorded answer does not fit the selection it answers")?,
                    };
                    // Where the record leaves the pilot, its own answer is
                    // known for the step both were asked: the first.
                    let pilot = match &own {
                        Some(_) if followed => Some(choice),
                        Some((path, _)) if walked == 0 => Some(path[0]),
                        _ => None,
                    };
                    report(seat, pending, self.decisions, choice, pilot, &mut self.samples, &mut self.levered);
                    walked += 1;
                    if let Some(response) = pending.asked.answer(choice) {
                        if !pending.asked.same(&response, &recorded) {
                            return Err("a recorded answer cannot be rebuilt from its selection".into());
                        }
                        // The engine is given the answer as it was given
                        // then: the same cards may be written otherwise.
                        break recorded;
                    }
                }
            }
            Control::Caller => loop {
                let decision = pending.asked.decision();
                let standing = seat.trail.offered(&pending.asked.observation, decision, &seat.options);
                let label = seat.pilot.as_mut().map(|pilot| ask(pilot.as_mut(), &pending.asked));
                // A chain window a lever answers: answered by the lever where
                // the seat's setup turns it on, otherwise shown and the
                // caller's answer set beside the lever's.
                let lever = if standing.real { lever(decision, &pending.message, &standing.open) } else { None };
                let levered = lever
                    .filter(|(kind, _)| match kind {
                        Lever::Pass => seat.chain_pass,
                        Lever::Order => seat.chain_order,
                        Lever::Withhold => false,
                    })
                    .or_else(|| {
                        let chain_open = !pending.asked.observation.chain.is_empty();
                        let pass = withheld(decision, &pending.message, &standing.open, chain_open, seat.chain_withhold);
                        pass.filter(|_| standing.real).map(|pass| (Lever::Withhold, pass))
                    });
                if standing.real && levered.is_none() {
                    if let Some(count) = &mut seat.count_kept {
                        count.add(pending.asked.observation.turn, seat.table.beyond());
                    }
                    pending.lever = lever;
                    let at = (pending.step, self.decisions);
                    let mut shown = seat.shown(pending, &standing.open, at);
                    shown.label = label.and_then(|label| standing.open.iter().position(|index| *index == label));
                    shown.pilot = shown.label;
                    if self.follow {
                        let observation = &pending.asked.observation;
                        // A decision of a later transaction with no chain
                        // open is the horizon of those followed before it.
                        if observation.chain.is_empty() {
                            let (reached, going): (Vec<_>, Vec<_>) = std::mem::take(&mut seat.followers)
                                .into_iter()
                                .partition(|follower| follower.transaction != shown.transaction);
                            self.labels.extend(reached.iter().map(|follower| follower.finish(observation)));
                            seat.followers = going;
                        }
                        // Of a transaction, its last decision is followed.
                        seat.followers.retain(|follower| follower.transaction != shown.transaction);
                        seat.followers.push(Follower::new(observation, shown.answer, shown.step, shown.transaction));
                    }
                    // The same decision with nothing hidden, stamped with the
                    // seat's own trail: its cards are found where the
                    // observation with nothing hidden has them. And the other
                    // player's cards it does not show, with their identities.
                    (self.whole, self.hidden) = match &seat.sight {
                        None => (None, Vec::new()),
                        Some(sight) => {
                            let decks = match self.whole_deck {
                                0 => Default::default(),
                                count if self.whole_wanted => {
                                    [next_cards(&self.duel, 0, count)?, next_cards(&self.duel, 1, count)?]
                                }
                                _ => Default::default(),
                            };
                            let observation = sight.observation(pending.player as u8, &decks);
                            let hidden = if self.hidden_wanted {
                                hidden_cards(&pending.asked.observation, &observation)
                            } else {
                                Vec::new()
                            };
                            let whole = self.whole_wanted.then(|| {
                                let (asked, open) = (&pending.asked, &standing.open);
                                let mut whole = seat.table.show_whole(sight, &observation, asked, open, &seat.trail, at);
                                whole.label = shown.label;
                                whole.pilot = shown.pilot;
                                whole
                            });
                            (whole, hidden)
                        }
                    };
                    pending.shown = Some(standing.open);
                    return Ok(Some(shown));
                }
                let choice = match (levered, label) {
                    (Some((kind, choice)), _) => {
                        seat.levers.answered(kind);
                        choice
                    }
                    (None, Some(label)) if standing.placement => label,
                    _ if standing.placement && (seat.pilot.is_none() || seat.table.draws_zones()) => {
                        seat.trail.zone(&pending.asked.observation, decision)
                    }
                    _ => standing.open.first().copied().unwrap_or(0),
                };
                seat.trail.note(decision, choice);
                seat.table.answered(&pending.asked, choice);
                pending.step += 1;
                if let Some(response) = pending.asked.answer(choice) {
                    break response;
                }
            },
        };
        self.respond(response);
        Ok(None)
    }

    /// End the duel where it stands, as one the limit stops, with what
    /// stopped it and its record so far (`Over::failure`).
    fn cut_off(&mut self, failure: String) {
        self.finish_followers();
        self.over = Some(Over {
            winner: None,
            reason: None,
            turns: self.turns,
            left: None,
            ends: std::mem::take(&mut self.ends),
            decisions: self.decisions,
            limit: true,
            digest: format!("{:016x}", self.digest),
            departures: self.departures,
            record: Some(self.kept.to_json()),
            failure: Some(failure),
            levers: [self.seats[0].levers, self.seats[1].levers],
            kept: [self.seats[0].count_kept.clone(), self.seats[1].count_kept.clone()],
            baited: [0, 1].map(|player: usize| self.seats[player].cheat.as_ref().map(Cheat::counts)),
        });
    }

    /// The cards as the turn that ends now leaves them.
    fn turn_end(&self) -> TurnEnd {
        let observation = self.seats[0].table.observation();
        let counts = counted(&observation, 0);
        TurnEnd(self.turn_of, [0, 1].map(|player: usize| counts[player][1].max(0) as u32), self.left())
    }

    /// The cards each player has now in the hand and on the field, as both
    /// players count them. A token is no card of a Deck and is not counted.
    fn left(&self) -> [u32; 2] {
        let observation = self.seats[0].table.observation();
        let counts = counted(&observation, 0);
        let mut left = [0, 1].map(|player: usize| counts[player][1] + counts[player][2] + counts[player][3]);
        for card in &observation.cards {
            let token = |code| self.duel.printed(code).is_some_and(|card| card.kind & types::TOKEN != 0);
            if card.at.location == Location::MonsterZone && card.code.is_some_and(token) {
                left[usize::from(card.at.controller)] -= 1;
            }
        }
        left.map(|cards| cards.max(0) as u32)
    }

    /// Every decision still followed has its horizon here: its label, as
    /// its seat sees the duel now.
    fn finish_followers(&mut self) {
        for seat in &mut self.seats {
            if seat.followers.is_empty() {
                continue;
            }
            let observation = seat.table.observation();
            self.labels.extend(seat.followers.drain(..).map(|follower| follower.finish(&observation)));
        }
    }

    /// Give the engine the answer to the pending selection.
    fn respond(&mut self, response: Vec<u8>) {
        let pending = self.pending.take().expect("a selection is pending");
        for byte in pending.message.iter().chain(&response) {
            self.digest = (self.digest ^ *byte as u64).wrapping_mul(0x100000001b3);
        }
        self.duel.respond(&response);
        self.kept.responses.push((pending.player as u8, response));
        self.decisions += 1;
        self.seats[1 - pending.player].trail.interrupt();
    }
}

/// What an outside seat is handed at its prompt: what it heard since its
/// last, and both players' board as an EDOPro front end queries it for a
/// duel AI, redacted for the seat.
fn outside_request(duel: &Duel, viewer: u8, heard: Vec<Vec<u8>>) -> Result<Request> {
    // The engine's own refresh says which places of each location hold a
    // card; each is queried again for what an outside AI reads.
    let mut places: HashMap<(u8, u8), Vec<bool>> = HashMap::new();
    for refresh in duel.field() {
        let records = read_location(refresh.get(3..).unwrap_or_default()).map_err(|e| e.to_string())?;
        places.insert((refresh[1], refresh[2]), records.iter().map(Option::is_some).collect());
    }
    let mut zones = BTreeMap::new();
    for player in 0..2u8 {
        for place in OUTSIDE_LOCATIONS {
            let held = match places.get(&(player, place)) {
                Some(held) => held.clone(),
                None => vec![true; duel.count(player, u32::from(place))? as usize],
            };
            let mut payload = Vec::new();
            for (sequence, held) in held.iter().enumerate() {
                let card = if *held { duel.card(OUTSIDE_QUERY, player, u32::from(place), sequence as u32)? } else { Vec::new() };
                if card.is_empty() {
                    payload.extend_from_slice(&0u16.to_le_bytes());
                } else {
                    payload.extend_from_slice(&card);
                }
            }
            let mut update = vec![msg::UPDATE_DATA, player, place];
            update.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            update.extend_from_slice(&payload);
            let shown = redact(&update, Some(viewer))
                .map_err(|e| e.to_string())?
                .ok_or("a board's update is not delivered to its seat")?;
            zones.insert(format!("{player},{place}"), hex(&shown[3..]));
        }
    }
    Ok(Request { player: viewer, messages: heard.iter().map(|message| hex(message)).collect(), zones })
}

/// What sets the engine's chance in a world dealt from a seed apart from the
/// dealing, as the policies' staged search reseeds its worlds.
const RESEEDED: u64 = 0x94D0_49BB_1331_11EB;

/// The cards a world would deal again that a seat's view knows, each by its
/// controller, location and place, as the policies' search reads them from
/// a seat's observation (`ygo_policies_search::known_slots`): a card once
/// revealed that went back face-down.  A world leaves them where they are.
fn known_slots(observation: &Observation) -> Vec<(u8, u32, u32)> {
    observation
        .cards
        .iter()
        .filter(|card| card.code.is_some())
        .filter_map(|card| {
            let place = match card.at.location {
                Location::Deck => location::DECK,
                Location::Hand => location::HAND,
                Location::SpellTrapZone => location::SZONE,
                _ => return None,
            };
            Some((card.at.controller, u32::from(place), card.at.sequence))
        })
        .collect()
}

/// Where the cards of `player`'s hand lie that a seat keeping what it was
/// shown knows.  Of a hand shuffled since, it cannot tell which is which: it
/// is shown them on any of the hand's cards
/// (`Projection::observation_kept`), and what a world leaves where it is are
/// the cards themselves.  One shown where it lies is that one.
fn held_slots(duel: &Duel, observation: &Observation, player: u8) -> Result<Vec<u32>> {
    let shown = shown_in_hand(observation, player);
    if shown.is_empty() {
        return Ok(Vec::new());
    }
    let mut lie = hand_codes(duel, player)?;
    let (there, elsewhere): (Vec<_>, Vec<_>) =
        shown.into_iter().partition(|(sequence, code)| lie.get(*sequence as usize) == Some(&Some(*code)));
    let mut slots: Vec<u32> = there.into_iter().map(|(sequence, _)| sequence).collect();
    for sequence in &slots {
        lie[*sequence as usize] = None;
    }
    for (_, code) in elsewhere {
        let at = lie.iter().position(|card| *card == Some(code));
        let at = at.ok_or_else(|| format!("the seat keeps {code} of a hand that does not hold it"))?;
        lie[at] = None;
        slots.push(at as u32);
    }
    Ok(slots)
}

/// The slots of `known` but for those of `player`'s hand.
fn without_hand(mut known: Vec<(u8, u32, u32)>, player: u8) -> Vec<(u8, u32, u32)> {
    known.retain(|(controller, place, _)| (*controller, *place) != (player, u32::from(location::HAND)));
    known
}

/// Exchange the cards of `player`'s hand until each one the observation names
/// lies where it shows it ([`held_slots`]).
fn put_held(duel: &mut Duel, observation: &Observation, player: u8) -> Result<()> {
    let hand = u32::from(location::HAND);
    let shown = shown_in_hand(observation, player);
    let mut lie = if shown.is_empty() { Vec::new() } else { hand_codes(duel, player)? };
    let mut settled: Vec<bool> = (0..lie.len()).map(|slot| shown.contains(&(slot as u32, lie[slot].unwrap_or(0)))).collect();
    for (place, code) in shown {
        // An exchange before this one may have put it there.
        if lie.get(place as usize) == Some(&Some(code)) {
            settled[place as usize] = true;
            continue;
        }
        let from = (0..lie.len()).find(|slot| !settled[*slot] && lie[*slot] == Some(code));
        let from = from.ok_or_else(|| format!("the seat keeps {code} of a hand that does not hold it"))?;
        if !duel.swap(player, (hand, place), (hand, from as u32))? {
            return Err("a card of the hand cannot be moved".into());
        }
        lie.swap(place as usize, from);
        settled[place as usize] = true;
    }
    Ok(())
}

/// The cards of `player`'s hand the observation names, each by the slot it
/// shows it at and its code.
fn shown_in_hand(observation: &Observation, player: u8) -> Vec<(u32, u32)> {
    (observation.cards.iter())
        .filter(|card| card.at.location == Location::Hand && card.at.controller == player)
        .filter_map(|card| Some((card.at.sequence, card.code?)))
        .collect()
}

/// The codes of the cards of `player`'s hand, as they lie.
fn hand_codes(duel: &Duel, player: u8) -> Result<Vec<Option<u32>>> {
    let hand = u32::from(location::HAND);
    (0..duel.count(player, hand)?)
        .map(|sequence| Ok(queried_code(&duel.card(query::CODE, player, hand, sequence)?)))
        .collect()
}

/// Whether a card lies banished face-down that the seat does not know.
fn unknown_banished(observation: &Observation) -> bool {
    observation.cards.iter().any(|card| {
        card.at.location == Location::Banished && !card.position.face_up && card.code.is_none()
    })
}

/// The other player's face-down monsters a seat's view does not know, by
/// zone: a world deals each again from the monsters that could be Set there.
fn unknown_set_monsters(observation: &Observation, viewer: u8) -> Vec<u32> {
    observation
        .cards
        .iter()
        .filter(|card| {
            card.at.location == Location::MonsterZone
                && card.at.controller != viewer
                && !card.position.face_up
                && card.code.is_none()
        })
        .map(|card| card.at.sequence)
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The codes of the next `count` cards of `player`'s Deck, top first: the
/// engine's own, never a seat's to read.
fn next_cards(duel: &Duel, player: u8, count: usize) -> Result<Vec<u32>> {
    let deck = u32::from(location::DECK);
    let size = duel.count(player, deck)?;
    (0..size.min(count as u32))
        .map(|from_top| {
            let bytes = duel.card(query::CODE, player, deck, size - 1 - from_top)?;
            queried_code(&bytes).ok_or_else(|| format!("the engine names no card at {from_top} from the top of a Deck"))
        })
        .collect()
}

/// The code a card query of the engine holds: fields of a `u16` size, a
/// `u32` flag and the value.
fn queried_code(bytes: &[u8]) -> Option<u32> {
    let mut at = 0;
    while at + 6 <= bytes.len() {
        let size = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
        if size < 4 || at + 2 + size > bytes.len() {
            return None;
        }
        let flag = u32::from_le_bytes(bytes[at + 2..at + 6].try_into().ok()?);
        if flag == query::CODE && size >= 8 {
            return Some(u32::from_le_bytes(bytes[at + 6..at + 10].try_into().ok()?));
        }
        at += 2 + size;
    }
    None
}

/// What `pilot` answers to the current step of `asked`.
fn ask(pilot: &mut dyn Policy, asked: &Asked) -> usize {
    pilot.choose(&asked.observation, asked.decision()).min(asked.decision().choices.len() - 1)
}

/// A step of a pilot's or a recorded seat, answered with `choice`: report
/// it when the seat is observed, and remember it.  Steps a network would
/// not be asked are passed over, as is an answer a network could not give
/// (a cancelled selection).
fn report(
    seat: &mut Seat,
    pending: &mut Pending,
    decisions: usize,
    choice: usize,
    pilot: Option<usize>,
    samples: &mut Vec<View>,
    levered: &mut Vec<bool>,
) {
    let decision = pending.asked.decision();
    // A seat to be handed over keeps its trail as a caller's: the positions
    // it gave commands at, only what a caller would be asked remembered, and
    // how many zones were drawn.
    let standing = if seat.handover {
        seat.trail.offered(&pending.asked.observation, decision, &seat.options)
    } else {
        standing(decision, &seat.options)
    };
    if standing.real {
        if let Some(chosen) = standing.open.iter().position(|index| *index == choice) {
            if seat.observe {
                let mut shown = seat.shown(pending, &standing.open, (pending.step, decisions));
                shown.label = Some(chosen);
                shown.chosen = Some(chosen);
                shown.pilot = pilot.and_then(|pilot| standing.open.iter().position(|index| *index == pilot));
                samples.push(shown);
                levered.push(matches!(lever(decision, &pending.message, &standing.open), Some((Lever::Pass, _))));
            }
            seat.trail.remember(&decision.choices[choice], seat.options.history);
        }
    }
    if seat.handover && standing.placement && (seat.pilot.is_none() || seat.table.draws_zones()) {
        seat.trail.zone(&pending.asked.observation, decision);
    }
    seat.trail.note(decision, choice);
    seat.table.answered(&pending.asked, choice);
    pending.step += 1;
}

#[cfg(test)]
#[path = "kept_check.rs"]
mod kept_check;
#[cfg(test)]
#[path = "hidden_check.rs"]
mod hidden_check;
#[cfg(test)]
#[path = "recall_check.rs"]
mod recall_check;
#[cfg(test)]
#[path = "told_check.rs"]
mod told_check;

#[cfg(test)]
mod tests {
    use super::{lever, moment, withheld, Lever, Refreshes};
    use ygo_policies::model::{CardRef, Choice, ChoiceKind, Decision, DecisionKind, Hint, Location, Member};
    use ygo_policies_ocgcore::message;
    use ygo_policies_ocgcore::wire::{msg, query};

    /// A chain window of two effects, and a pass where it may be passed.
    fn window(forced: bool, triggers: bool) -> Decision {
        let choice = |kind| Choice { kind, card: None, members: vec![], description: 0, place: None };
        let mut choices = vec![choice(ChoiceKind::Activate), choice(ChoiceKind::Activate)];
        if !forced {
            choices.push(choice(ChoiceKind::Pass));
        }
        Decision {
            kind: DecisionKind::Chain { forced, triggers },
            hint: Hint::None,
            minimum: 0,
            maximum: 0,
            selected: vec![],
            subject: None,
            choices,
        }
    }

    /// The head of a chain window's message: its player, the engine's count
    /// of special answers, and whether it is forced.
    fn chain_message(special: u8, forced: bool) -> Vec<u8> {
        vec![msg::SELECT_CHAIN, 0, special, u8::from(forced)]
    }

    #[test]
    fn a_lever_answers_a_chain_window_as_edopro_does() {
        let free = window(false, false);
        let all = [0, 1, 2];
        // No special answer: passed; one or more: asked.
        assert_eq!(lever(&free, &chain_message(0, false), &all), Some((Lever::Pass, 2)));
        assert_eq!(lever(&free, &chain_message(1, false), &all), None);
        assert_eq!(lever(&free, &chain_message(2, false), &all), None);
        // The pass among the choices the seat's rules leave, wherever it is.
        assert_eq!(lever(&free, &chain_message(0, false), &[1, 2]), Some((Lever::Pass, 2)));
        // A forced window takes its first effect, special or not.
        let forced = window(true, false);
        assert_eq!(lever(&forced, &chain_message(1, true), &[0, 1]), Some((Lever::Order, 0)));
        assert_eq!(lever(&forced, &chain_message(0, true), &[1, 0]), Some((Lever::Order, 1)));
        // Which trigger goes on the chain: ordered where forced, else asked.
        assert_eq!(lever(&window(true, true), &chain_message(0x7f, true), &[0, 1]), Some((Lever::Order, 0)));
        assert_eq!(lever(&window(false, true), &chain_message(0x7f, false), &all), None);
        // A single choice left, or another selection: no lever.
        assert_eq!(lever(&free, &chain_message(0, false), &[2]), None);
        assert_eq!(lever(&free, &[msg::SELECT_IDLECMD, 0, 0, 0], &all), None);
    }

    /// A chain window's message with the timings of its moment: the seat's
    /// player's and the other's.
    fn timed(special: u8, own: u32, other: u32) -> Vec<u8> {
        let mut message = vec![msg::SELECT_CHAIN, 0, special, 0];
        message.extend(own.to_le_bytes());
        message.extend(other.to_le_bytes());
        message
    }

    /// A chain window of two cards' effects, from where they lie, and a pass.
    fn offering(first: Location, second: Location) -> Decision {
        let card = |location| Member {
            at: CardRef { controller: 0, location, sequence: 1 },
            code: Some(5318639),
            value: 0,
            required: false,
        };
        let choice = |kind, location: Option<Location>| Choice {
            kind,
            card: location.map(card),
            members: vec![],
            description: 0,
            place: None,
        };
        let mut decision = window(false, false);
        decision.choices = vec![
            choice(ChoiceKind::Activate, Some(first)),
            choice(ChoiceKind::Activate, Some(second)),
            choice(ChoiceKind::Pass, None),
        ];
        decision
    }

    #[test]
    fn a_seat_withholds_the_windows_of_the_moments_it_names() {
        let set = offering(Location::SpellTrapZone, Location::SpellTrapZone);
        let all = [0, 1, 2];
        let named = moment::DRAW_PHASE | moment::STANDBY_PHASE | moment::MAIN_END;
        // A moment named, special answers or not, the other player's as the seat's: passed.
        assert_eq!(withheld(&set, &timed(0, moment::DRAW_PHASE, 0), &all, false, named), Some(2));
        assert_eq!(withheld(&set, &timed(2, moment::STANDBY_PHASE, 0), &all, false, named), Some(2));
        assert_eq!(withheld(&set, &timed(1, 0, moment::MAIN_END), &all, false, named), Some(2));
        assert_eq!(withheld(&set, &timed(0, moment::DRAW_PHASE, 0), &[1, 2], false, named), Some(2));
        // Another moment, something since (a summon), no moment at all, a chain open, none named: asked.
        assert_eq!(withheld(&set, &timed(0, moment::END_PHASE, 0), &all, false, named), None);
        assert_eq!(withheld(&set, &timed(0, moment::DRAW_PHASE | 0x40, 0), &all, false, named), None);
        assert_eq!(withheld(&set, &timed(0, 0, 0), &all, false, named), None);
        assert_eq!(withheld(&set, &timed(0, moment::DRAW_PHASE, 0), &all, true, named), None);
        assert_eq!(withheld(&set, &timed(0, moment::DRAW_PHASE, 0), &all, false, 0), None);
        // A card in the hand as one Set: passed.
        let hand = offering(Location::SpellTrapZone, Location::Hand);
        assert_eq!(withheld(&hand, &timed(0, moment::DRAW_PHASE, 0), &all, false, named), Some(2));
        // A monster's effect on the field, or a card's in the Graveyard, among the answers: asked.
        for other in [Location::MonsterZone, Location::Graveyard] {
            let mixed = offering(Location::SpellTrapZone, other);
            assert_eq!(withheld(&mixed, &timed(0, moment::STANDBY_PHASE, 0), &all, false, named), None);
            // Unless the seat's rules leave only the Set card and the pass.
            assert_eq!(withheld(&mixed, &timed(0, moment::STANDBY_PHASE, 0), &[0, 2], false, named), Some(2));
        }
        // A forced window, a trigger's, a single choice left, another selection: asked.
        let mut forced = set.clone();
        forced.kind = DecisionKind::Chain { forced: true, triggers: false };
        assert_eq!(withheld(&forced, &timed(0, moment::DRAW_PHASE, 0), &[0, 1], false, named), None);
        let mut triggers = set.clone();
        triggers.kind = DecisionKind::Chain { forced: false, triggers: true };
        assert_eq!(withheld(&triggers, &timed(0x7f, moment::DRAW_PHASE, 0), &all, false, named), None);
        assert_eq!(withheld(&set, &timed(0, moment::DRAW_PHASE, 0), &[2], false, named), None);
        let mut idle = timed(0, moment::DRAW_PHASE, 0);
        idle[0] = msg::SELECT_IDLECMD;
        assert_eq!(withheld(&set, &idle, &all, false, named), None);
    }

    /// A location's refresh: the cards' codes, face-up in Attack Position.
    fn refresh(player: u8, location: u8, codes: &[u32]) -> Vec<u8> {
        let mut records = Vec::new();
        for code in codes {
            for (flag, value) in [(query::CODE, *code), (query::POSITION, 1)] {
                records.extend_from_slice(&8u16.to_le_bytes());
                records.extend_from_slice(&flag.to_le_bytes());
                records.extend_from_slice(&value.to_le_bytes());
            }
            records.extend_from_slice(&4u16.to_le_bytes());
            records.extend_from_slice(&query::END.to_le_bytes());
        }
        let mut bytes = vec![msg::UPDATE_DATA, player, location];
        bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&records);
        bytes
    }

    #[test]
    fn a_refresh_kept_decodes_as_the_parser_decodes_it() {
        let mut refreshes = Refreshes::default();
        for bytes in [
            refresh(0, 2, &[1, 2]),
            refresh(0, 2, &[1, 2]),
            refresh(1, 2, &[1, 2]),
            refresh(0, 2, &[2]),
            refresh(0, 16, &[]),
            refresh(0, 2, &[2]),
            refresh(1, 2, &[1, 2]),
            refresh(0, 2, &[1, 2]),
        ] {
            assert_eq!(refreshes.decode(&bytes).unwrap(), message::parse(&bytes).unwrap());
        }
        // One kept a location: each player's hand and a Graveyard.
        assert_eq!(refreshes.last.len(), 3);
    }

    #[test]
    fn a_duel_is_played_by_the_rules_named() {
        assert_eq!(super::duel_flags(None), Ok(super::DuelOptions::MASTER_RULE_1));
        assert_eq!(super::duel_flags(Some("")), Ok(super::DuelOptions::MASTER_RULE_1));
        // Goat is Master Rule 1 and more, some of it beyond 32 bits.
        let goat = super::duel_flags(Some("goat")).unwrap();
        assert_eq!(goat & super::DuelOptions::MASTER_RULE_1, super::DuelOptions::MASTER_RULE_1);
        assert!(goat > u64::from(u32::MAX));
        assert!(super::duel_flags(Some("edison")).is_err());
    }

    pub(super) fn environment() -> super::Environment {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies");
        super::Environment::open(&root.join("vendor/BabelCdb/cards.cdb"), &root.join("vendor/CardScripts"), &root.join("decks"))
            .unwrap()
    }

    /// The cards `player` holds in hand as `seat`'s table shows them.
    fn hand(episode: &super::Episode, seat: usize, player: u8) -> Vec<Option<u32>> {
        let mut codes: Vec<_> = (episode.seats[seat].table.observation().cards.into_iter())
            .filter(|card| card.at.location == super::Location::Hand && card.at.controller == player)
            .map(|card| card.code)
            .collect();
        codes.sort_unstable();
        codes
    }

    #[test]
    fn a_world_is_dealt_where_the_deciding_seat_cannot_see() {
        let environment = environment();
        let caller = super::SeatSetup { control: super::Control::Caller, policy: None, alone: false, observe: false, handover: false, chain_pass: false, chain_order: false, chain_withhold: 0, kept: false, full: false, sighted: false, count_kept: false, remembers: false, certain: false, cheat: None };
        let setup = super::Setup {
            seed: 7,
            decks: ["blackwing".to_owned(), "monarch".to_owned()],
            lists: [None, None],
            seats: [caller.clone(), caller],
            limit: 4096,
            life_points: None,
            record: None,
            keep_record: false,
            options: super::Options::default(),
            whole: false,
            whole_deck: 0,
            follow: false,
            hidden: false,
        };
        let mut changed = 0;
        for seed in 1..=6 {
            // Seat 0's first Main Phase command of the duel's third turn, every
            // answer before it the first offered.
            let mut episode = environment.start(&setup).unwrap();
            loop {
                let event = episode.advance().unwrap();
                assert!(event.over.is_none(), "the duel ended before its third turn");
                let decision = event.decision.expect("a duel of two callers stops at their decisions");
                if decision.player == 0 && decision.question.kind == 1 && decision.turn >= 3 {
                    break;
                }
                episode.choose(0).unwrap();
            }
            let (seen, theirs) = (episode.seats[0].table.observation(), hand(&episode, 1, 1));
            assert!(episode.deal(seed).unwrap());
            // The deciding seat is shown the same, the field refreshed as dealt;
            // the other player holds as many cards, in some worlds others.
            assert_eq!(episode.seats[0].table.observation(), seen);
            let dealt = hand(&episode, 1, 1);
            assert_eq!(dealt.len(), theirs.len());
            assert!(dealt.iter().all(Option::is_some));
            changed += usize::from(dealt != theirs);
            // The decision waits as it was, and the duel plays on to its end.
            episode.choose(0).unwrap();
            let over = loop {
                let event = episode.advance().unwrap();
                if let Some(over) = event.over {
                    break over;
                }
                episode.choose(0).unwrap();
            };
            assert_eq!(over.failure, None);
        }
        assert!(changed > 0, "no world dealt the other player another hand");
    }

    /// A duel of `decks` between two callers, dealt from `seed`.
    fn callers(seed: u64, decks: [&str; 2], whole: bool) -> super::Setup {
        let caller = super::SeatSetup { control: super::Control::Caller, policy: None, alone: true, observe: false, handover: false, chain_pass: false, chain_order: false, chain_withhold: 0, kept: false, full: false, sighted: false, count_kept: false, remembers: false, certain: false, cheat: None };
        super::Setup {
            seed,
            decks: decks.map(str::to_owned),
            lists: [None, None],
            seats: [caller.clone(), caller],
            limit: 4096,
            life_points: None,
            record: None,
            keep_record: false,
            options: super::Options::default(),
            whole,
            whole_deck: if whole { 60 } else { 0 },
            follow: false,
            hidden: false,
        }
    }

    /// The duel of `record` between two seats handed over where its answers end.
    fn handed_over(record: serde_json::Value) -> super::Setup {
        let mut setup = callers(0, ["", ""], false);
        for seat in &mut setup.seats {
            (seat.control, seat.handover) = (super::Control::Record, true);
        }
        setup.record = Some(record);
        setup
    }

    #[test]
    fn a_recorded_duel_goes_on_by_its_record() {
        let environment = environment();
        // What a page has: the cards and the scripts, and no deck.
        let vendor = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies/vendor");
        let bare = super::Environment::without_decks(&vendor.join("BabelCdb/cards.cdb"), &vendor.join("CardScripts")).unwrap();
        let mut episode = environment.start(&callers(11, ["blackwing", "monarch"], false)).unwrap();
        let mut state = 5;
        // Every decision not begun yet, with the record it comes after.
        let mut met = Vec::new();
        while met.len() < 60 {
            let decision = episode.advance().unwrap().decision.expect("the duel lasts");
            if decision.step == 0 {
                met.push((serde_json::to_string(&decision).unwrap(), episode.record()));
            }
            let answer = drawn(&mut state, &decision);
            episode.choose(answer).unwrap();
        }
        let first = met[4].1.clone();
        let mut followed = first["responses"].as_array().unwrap().len();
        let mut duel = bare.start(&handed_over(first)).unwrap();
        assert_eq!(serde_json::to_string(&duel.advance().unwrap().decision.unwrap()).unwrap(), met[4].0);
        for (decision, record) in met[5..].iter().step_by(3) {
            let answers = record["responses"].as_array().unwrap();
            let since = answers[followed..].iter().map(|told| {
                let hex = told[1].as_str().unwrap();
                let bytes = (0..hex.len() / 2).map(|at| u8::from_str_radix(&hex[2 * at..2 * at + 2], 16).unwrap()).collect();
                (told[0].as_u64().unwrap() as u8, bytes)
            });
            duel.follow(since.collect::<Vec<(u8, Vec<u8>)>>()).unwrap();
            assert_eq!(&serde_json::to_string(&duel.advance().unwrap().decision.unwrap()).unwrap(), decision);
            followed = answers.len();
        }
        assert!(episode.follow([]).is_err(), "a caller's duel has no record to follow");
    }

    #[test]
    fn a_world_is_the_same_whatever_lies_hidden() {
        same_whatever_lies_hidden(false, false);
    }

    /// So it is of a seat that remembers what it was shown, wherever in the
    /// other player's hand the cards it remembers lie.
    #[test]
    fn a_world_of_a_seat_that_remembers_is_the_same_whatever_lies_hidden() {
        same_whatever_lies_hidden(true, false);
    }

    /// And of a seat shown all a player can tell: neither seat's account of the duel tells, in a
    /// world, of the cards that truly lay there.
    #[test]
    fn a_world_of_a_full_seat_is_the_same_whatever_lies_hidden() {
        same_whatever_lies_hidden(true, true);
    }

    /// Down to which copy of a card lies where: the network's pick among copies, or the order the
    /// engine offers them in, would tell the worlds apart.  A card the seat was shown stays in
    /// its place while its copies are dealt again.
    #[test]
    fn a_world_has_each_copy_in_its_place_whatever_lies_hidden() {
        let environment = environment();
        let mut state = 9;
        let (mut compared, mut shown) = (0, 0);
        for seed in 0..12 {
            let mut setup = callers(23 + seed, ["lightsworn", "blackwing"], false);
            setup.seats.iter_mut().for_each(|seat| seat.remembers = true);
            let mut episode = environment.start(&setup).unwrap();
            while let Some(decision) = episode.advance().unwrap().decision {
                let beyond = episode.seats[decision.player as usize].table.beyond();
                if decision.step == 0 && beyond.hand > 0 && episode.dealable().unwrap() {
                    let truth = episode.save().unwrap();
                    let worlds = [None, Some(1), Some(2), Some(3)].map(|other| {
                        episode.restore(&truth).unwrap();
                        if let Some(seed) = other {
                            assert!(episode.deal(seed).unwrap());
                            episode.stir_hand(seed).unwrap();
                        }
                        episode.even_copies().unwrap();
                        assert!(episode.deal(77).unwrap());
                        crate::relist::numbers(&episode.duel)
                    });
                    assert!(worlds.iter().all(|world| *world == worlds[0]), "answer {} of duel {seed}", decision.answer);
                    compared += 1;
                    shown += beyond.hand;
                    episode.restore(&truth).unwrap();
                }
                episode.choose(drawn(&mut state, &decision)).unwrap();
            }
        }
        println!("{compared} decisions, {shown} cards of a hand shown before");
        assert!(compared >= 100, "{compared}");
    }

    fn same_whatever_lies_hidden(remembers: bool, full: bool) {
        let environment = environment();
        let mut setup = callers(23, ["lightsworn", "blackwing"], false);
        setup.seats.iter_mut().for_each(|seat| (seat.remembers, seat.full) = (remembers, full));
        let mut episode = environment.start(&setup).unwrap();
        let mut state = 9;
        let (mut compared, mut held) = (0, 0);
        while compared < 12 || (remembers && held < 6) {
            let Some(decision) = episode.advance().unwrap().decision else { break };
            let beyond = episode.seats[decision.player as usize].table.beyond();
            if decision.step == 0 && decision.turn >= 2 && (decision.answer % 9 == 0 || (remembers && beyond.hand > 0))
                && (!remembers || episode.dealable().unwrap())
            {
                held += usize::from(beyond.hand > 0);
                let truth = episode.save().unwrap();
                // The duel as it is and with two other worlds in its place, each played on from
                // in the same world by the same draws.
                let ends: Vec<_> = [None, Some(1), Some(2)]
                    .into_iter()
                    .map(|other| {
                        episode.restore(&truth).unwrap();
                        if let Some(seed) = other {
                            assert!(episode.deal(seed).unwrap());
                            if remembers {
                                episode.stir_hand(seed).unwrap();
                                episode.even_trail().unwrap();
                            }
                        }
                        episode.even_copies().unwrap();
                        if remembers {
                            episode.even_trail().unwrap();
                        }
                        assert!(episode.deal(77).unwrap());
                        if remembers {
                            episode.even_effects().unwrap();
                        }
                        episode.choose(drawn(&mut 13, &decision)).unwrap();
                        // All either seat is shown on the way, and how it ends.
                        let (mut state, mut shown) = (31, Vec::new());
                        let over = loop {
                            let event = episode.advance().unwrap();
                            if let Some(over) = event.over {
                                break over;
                            }
                            let decision = event.decision.unwrap();
                            shown.push(serde_json::to_value(&decision).unwrap());
                            episode.choose(drawn(&mut state, &decision)).unwrap();
                        };
                        (shown, over.winner, over.turns, over.digest)
                    })
                    .collect();
                for other in &ends[1..] {
                    for (at, (one, other)) in ends[0].0.iter().zip(&other.0).enumerate() {
                        for (part, value) in one.as_object().unwrap() {
                            assert_eq!(value, &other[part], "{part} of question {at} after decision {} (full: {full})", decision.answer);
                        }
                    }
                    assert_eq!((ends[0].1, ends[0].2, &ends[0].3), (other.1, other.2, &other.3));
                }
                compared += 1;
                episode.restore(&truth).unwrap();
            }
            episode.choose(drawn(&mut state, &decision)).unwrap();
        }
        println!("{compared} decisions, {held} with a card of the hand shown before");
        assert!(compared >= 8 && (!remembers || held >= 6), "{compared} {held}");
    }

    #[test]
    fn every_world_is_dealt_where_any_can_be() {
        let environment = environment();
        // Decisions told apart as not dealable, those where a world was refused, and dealable ones.
        let (mut held, mut refused, mut free) = (0, 0, 0);
        for seed in 40..52 {
            let mut setup = callers(seed, ["monarch", "blackwing"], false);
            setup.seats.iter_mut().for_each(|seat| seat.remembers = seed % 2 == 0);
            let mut episode = environment.start(&setup).unwrap();
            let mut state = seed;
            while let Some(decision) = episode.advance().unwrap().decision {
                if decision.step == 0 && decision.turn >= 2 {
                    let (truth, dealable) = (episode.save().unwrap(), episode.dealable().unwrap());
                    let dealt = (1..=6).filter(|world| {
                        episode.restore(&truth).unwrap();
                        episode.deal(*world).unwrap()
                    });
                    let all = dealt.count() == 6;
                    // Where the engine holds a card a world is dealt only by leaving it there.
                    assert!(all || !dealable, "seed {seed}, answer {}", decision.answer);
                    held += usize::from(!dealable);
                    refused += usize::from(!all);
                    free += usize::from(dealable);
                    episode.restore(&truth).unwrap();
                }
                if decision.turn > 12 {
                    break;
                }
                episode.choose(drawn(&mut state, &decision)).unwrap();
            }
        }
        println!("{held} decisions where no world is to be dealt, {refused} where one was refused, {free} others");
        assert!(refused > 0 && held < 2 * refused && free > held);
    }

    #[test]
    fn a_seat_alone_has_its_zones_drawn() {
        let environment = environment();
        let mut zones = std::collections::BTreeSet::new();
        for seed in 0..12 {
            let mut episode = environment.start(&callers(seed, ["monarch", "blackwing"], false)).unwrap();
            let mut state = seed;
            while let Some(decision) = episode.advance().unwrap().decision {
                assert_ne!(decision.question.kind, 10, "a zone is no decision of the caller's");
                if decision.turn > 4 {
                    break;
                }
                episode.choose(drawn(&mut state, &decision)).unwrap();
                let shown = episode.seats[0].table.observation();
                let monsters = shown.cards.iter().filter(|card| card.at.location == super::Location::MonsterZone && card.at.controller == 0);
                zones.extend(monsters.map(|card| card.at.sequence));
            }
        }
        // The first free zone each time would fill them from the left.
        assert!(zones.len() >= 5, "{zones:?}");
    }

    /// One of a decision's answers, drawn from `state` by what each does: in
    /// whatever order the engine offers them.
    fn drawn(state: &mut u64, decision: &super::View) -> usize {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut offered: Vec<(String, usize)> =
            decision.choices.iter().enumerate().map(|(at, choice)| (serde_json::to_string(choice).unwrap(), at)).collect();
        offered.sort();
        offered[(*state >> 33) as usize % offered.len()].1
    }

    /// Whether a decision is of the kinds a search deals worlds from: a Main
    /// or Battle Phase command, a chain window or a yes-or-no question.
    fn searched(decision: &super::View) -> bool {
        decision.step == 0 && (1..=4).contains(&decision.question.kind)
    }

    #[test]
    fn a_world_leaves_a_hand_the_cards_the_deciding_seat_keeps_of_it() {
        // A seat that keeps what it was shown is shown the cards it knows of
        // a hand shuffled since on any of its cards: the hand of a world holds
        // those cards all the same, wherever they lie in it.
        let environment = environment();
        let pairs = [["blackwing", "monarch"], ["monarch", "blackwing"], ["blackwing", "blackwing"]];
        let (mut kept, mut elsewhere, mut changed) = (0, 0, 0);
        for (seed, decks) in (1..=18).zip(pairs.into_iter().cycle()) {
            let mut setup = callers(seed, decks, false);
            for seat in &mut setup.seats {
                (seat.kept, seat.full) = (seed % 2 == 0, seed % 2 == 1);
            }
            let mut episode = environment.start(&setup).unwrap();
            let (mut state, mut asked) = (seed, 0u64);
            while let Some(decision) = episode.advance().unwrap().decision {
                asked += 1;
                let (viewer, other) = (decision.player as usize, 1 - decision.player);
                let seen = episode.seats[viewer].table.observation();
                let known: Vec<(usize, u32)> = (seen.cards.iter())
                    .filter(|card| card.at.location == super::Location::Hand && card.at.controller == other)
                    .filter_map(|card| Some((card.at.sequence as usize, card.code?)))
                    .collect();
                if searched(&decision) && !known.is_empty() && asked % 3 == 0 {
                    kept += 1;
                    let theirs = in_hand(&episode, other);
                    elsewhere += usize::from(known.iter().any(|(at, code)| theirs[*at] != *code));
                    let saved = episode.save().unwrap();
                    if episode.deal(1000 * seed + asked).unwrap() {
                        let mut dealt = in_hand(&episode, other);
                        assert_eq!(dealt.len(), theirs.len());
                        changed += usize::from(dealt != theirs);
                        for (_, code) in &known {
                            let at = dealt.iter().position(|card| card == code);
                            dealt.swap_remove(at.unwrap_or_else(|| panic!("duel {seed}, decision {asked}: {code} is not in the hand dealt")));
                        }
                        assert_eq!(episode.seats[viewer].table.observation(), seen, "duel {seed}, decision {asked}");
                        assert_eq!(played_on(&mut episode, &decision, asked).3, None);
                    } else {
                        let failure = episode.advance().unwrap().over.and_then(|over| over.failure).unwrap();
                        assert!(!failure.contains("of a hand that does not hold it"), "duel {seed}, decision {asked}: {failure}");
                    }
                    episode.restore(&saved).unwrap();
                }
                episode.choose(drawn(&mut state, &decision)).unwrap();
            }
        }
        assert!(kept > 50 && elsewhere > 10 && changed > 20, "{kept} hands of known cards, {elsewhere} shuffled since, {changed} dealt anew");
    }

    /// The cards of `player`'s hand as the engine holds them, by their places.
    fn in_hand(episode: &super::Episode, player: u8) -> Vec<u32> {
        let hand = u32::from(super::location::HAND);
        (0..episode.duel.count(player, hand).unwrap())
            .map(|at| super::queried_code(&episode.duel.card(super::query::CODE, player, hand, at).unwrap()).unwrap())
            .collect()
    }

    /// Every answer drawn from `state` from the decision that waits on, a
    /// world dealt there or not: how the duel ends, but for its digest, which
    /// tells the order the answers were offered in.
    fn played_on(episode: &mut super::Episode, decision: &super::View, mut state: u64) -> (Option<u8>, u32, usize, Option<String>) {
        if episode.over.is_none() {
            episode.choose(drawn(&mut state, decision)).unwrap();
        }
        loop {
            let event = episode.advance().unwrap();
            if let Some(over) = event.over {
                return (over.winner, over.turns, over.decisions, over.failure);
            }
            episode.choose(drawn(&mut state, &event.decision.unwrap())).unwrap();
        }
    }

    #[test]
    fn a_world_of_the_other_players_own_list_is_the_world_dealt() {
        // From the player's own list, and with every hidden card of theirs
        // made anew: the same worlds, the duels played on in them the same to
        // their ends.
        let environment = environment();
        let pairs = [["blackwing", "monarch"], ["monarch", "blackwing"]];
        let (mut dealt, mut refused) = (0, 0);
        for (seed, decks) in (1..=8).zip(pairs.into_iter().cycle()) {
            let mut episode = environment.start(&callers(seed, decks, false)).unwrap();
            let (mut state, mut asked) = (seed, 0u64);
            while let Some(decision) = episode.advance().unwrap().decision {
                asked += 1;
                if asked % 13 == 0 && searched(&decision) {
                    let saved = episode.save().unwrap();
                    let own = episode.lists[1 - decision.player as usize].clone();
                    let [plain, its_own, anew] = [(None, false), (Some(&own), false), (Some(&own), true)].map(|(list, anew)| {
                        let could = episode.deal_from(1000 * seed + asked, list, anew).unwrap();
                        let end = played_on(&mut episode, &decision, asked);
                        episode.restore(&saved).unwrap();
                        (could, end)
                    });
                    assert_eq!(its_own, plain, "duel {seed}, decision {asked}: its own list");
                    if anew.0 {
                        assert_eq!(anew, plain, "duel {seed}, decision {asked}: its own list made anew");
                        dealt += 1;
                    } else if plain.0 {
                        // A card the engine will not move, it will not
                        // replace; the world left it where it was.
                        let failure = anew.1 .3.unwrap();
                        assert!(failure.contains("would not replace"), "{failure}");
                        refused += 1;
                    }
                }
                episode.choose(drawn(&mut state, &decision)).unwrap();
            }
        }
        println!("{dealt} dealt, {refused} not");
        assert!(dealt > 5 * refused, "{dealt} worlds dealt anew, {refused} not");
    }

    #[test]
    fn a_world_of_another_list_holds_its_cards() {
        // Of the pool's decks of the same size, those that could be the other
        // player's by what is known: the deciding seat is shown the same, the
        // other player's cards are the list's, and the duel plays on to its
        // end.
        let environment = environment();
        let sizes = |deck: &super::Deck| (deck.main.len(), deck.extra.len());
        let name = |code: u32| environment.core.printed(code).map_or(code, |card| if card.alias == 0 { code } else { card.alias });
        // The cards of `these` that are not among `those`, by name.
        let less = |these: Vec<u32>, those: Vec<u32>| {
            let mut those: Vec<u32> = those.into_iter().map(name).collect();
            these.into_iter().filter(|code| those.iter().position(|other| *other == name(*code)).map(|at| those.swap_remove(at)).is_none()).collect::<Vec<_>>()
        };
        // The decks of the commonest size, each seat playing some of them.
        let decks: Vec<_> = environment.catalog().iter()
            .map(|entry| (entry.id.as_str(), super::Deck { main: entry.main.clone(), extra: entry.extra.clone() })).collect();
        let alike = decks.iter().map(|(_, deck)| decks.iter().filter(|(_, other)| sizes(other) == sizes(deck)).collect::<Vec<_>>())
            .max_by_key(|alike| alike.len()).unwrap();
        assert!(alike.len() > 5, "{} decks of one size", alike.len());
        let (mut dealt, mut other_hands, mut whole_seen) = (0, 0, 0);
        let mut refused = std::collections::BTreeMap::new();
        for seed in 1..=6 {
            let decks = [alike[seed as usize % alike.len()].0, alike[(2 * seed as usize + 1) % alike.len()].0];
            let mut episode = environment.start(&callers(seed, decks, true)).unwrap();
            let (mut state, mut asked) = (seed, 0u64);
            while let Some(decision) = episode.advance().unwrap().decision {
                asked += 1;
                if asked > 40 {
                    break;
                }
                if asked % 5 == 1 && searched(&decision) {
                    let saved = episode.save().unwrap();
                    let (viewer, other) = (decision.player as usize, 1 - decision.player as usize);
                    for (_, list) in &alike {
                        let (seen, held) = (episode.seats[viewer].table.observation(), hand(&episode, other, other as u8));
                        if !episode.deal_from(100 * seed + asked, Some(list), false).unwrap() {
                            // Not theirs by what is known, or a card the engine will not
                            // replace, or will not move, as in a world of their own list.
                            let failure = episode.over.as_ref().unwrap().failure.clone().unwrap();
                            let why = ["does not hold the card", "has no card left for the Set card", "would not replace", "refused to swap"]
                                .into_iter().find(|why| failure.contains(why));
                            *refused.entry(why.unwrap_or_else(|| panic!("{failure}"))).or_insert(0) += 1;
                            episode.restore(&saved).unwrap();
                            continue;
                        }
                        assert_eq!(episode.seats[viewer].table.observation(), seen);
                        let dealt_hand = hand(&episode, other, other as u8);
                        assert_eq!(dealt_hand.len(), held.len());
                        other_hands += usize::from(dealt_hand != held);
                        // Every card of theirs, by the next decision of the seat with nothing hidden.
                        episode.choose(drawn(&mut state.clone(), &decision)).unwrap();
                        let event = episode.advance().unwrap();
                        if let (Some(next), Some(whole)) = (&event.decision, &event.whole) {
                            if next.player as usize == viewer {
                                let of = |player: u8| whole.cards.iter().filter(|card| card.controller == player).map(|card| card.code).collect::<Vec<_>>();
                                let listed = |deck: &super::Deck| deck.main.iter().chain(&deck.extra).copied().collect::<Vec<_>>();
                                // But for those either player controls of the other's, and tokens.
                                let (theirs, own) = (listed(list), listed(&episode.lists[viewer]));
                                assert_eq!(less(less(theirs.clone(), of(1)), less(of(0), own.clone())), [0; 0]);
                                let token = |code: &u32| environment.core.printed(*code).unwrap().kind & 0x4000 != 0;
                                assert!(less(less(of(1), theirs), less(own, of(0))).iter().all(token));
                                whole_seen += 1;
                            }
                        }
                        dealt += 1;
                        episode.restore(&saved).unwrap();
                        assert!(episode.deal_from(100 * seed + asked, Some(list), false).unwrap());
                        assert_eq!(played_on(&mut episode, &decision, asked).3, None);
                        episode.restore(&saved).unwrap();
                    }
                }
                episode.choose(drawn(&mut state, &decision)).unwrap();
            }
        }
        println!("{dealt} dealt, {other_hands} with another hand, {whole_seen} seen whole; refused: {refused:?}");
        assert!(dealt > 50 && whole_seen > 20, "{dealt} worlds dealt, {whole_seen} seen whole");
        assert!(other_hands > dealt / 2, "{other_hands} of {dealt} worlds dealt another hand");
    }
}
