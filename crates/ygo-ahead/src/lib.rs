//! A network that looks ahead before it answers.
//!
//! A decision of a duel is played on from, in worlds where what its seat cannot see is dealt
//! again, by the network's first choices at both seats, once for each answer worth a look.  How
//! the seat then stands two turns on says which answer turned out best.  It is the search the
//! trainer reads its networks by (`tools/network_search.py`, its screen), made where people play:
//! `js/ahead.js` holds its rule and shares its plays out among the page's workers, and this
//! crate is what one worker holds.
//!
//! The network may know the other player's list, whose cards are dealt again among the places
//! it cannot see, and nothing else of theirs: neither their hand, nor their Set cards, nor any
//! Deck's order, nor how a coin will fall ([`Episode::deal`]).  [`Table::redeal`] is there to
//! hold it to that.
//!
//! A page may open it to cheat instead, and must tell the person so: every play then goes on from
//! the hidden cards as they truly lie, theirs and both Decks' order, and only the engine's chance
//! from there on (a coin, a die, a Deck shuffled again) is drawn anew.  The network itself is
//! shown at its own decisions what it always is.

pub mod cards;
pub mod model;

use std::path::Path;

use serde::Serialize;
use serde_json::{json, Value};
use ygo_env::board::End;
use ygo_env::{Environment, Episode, Saved, View};

use model::{Model, Output};

/// Everything here fails with a message.
pub type Result<T> = std::result::Result<T, String>;

/// The kinds of decision looked ahead from, as a view numbers them: a command of the Main or the
/// Battle Phase, a chain window, a question of yes or no.
const SEARCHED: std::ops::RangeInclusive<u8> = 1..=4;
/// Of them, those a command or an effect begins at: a phase's command, a chain window.
const COMMANDS: std::ops::RangeInclusive<u8> = 1..=3;
/// A card picked among those offered: a target, the monster attacked, a card taken from the Deck.
const PICK: u8 = 7;
/// The answers played on from: the likeliest, copies of one card alike counted once, and with them
/// that of doing nothing ([`IDLE`]).
pub const ANSWERS: usize = 6;
/// The answers that do nothing, as a view numbers them: on to the second Main Phase, the turn's
/// end, a chain window passed.
const IDLE: [u8; 3] = [9, 10, 12];
/// How far a play goes: to the seat's first decision of the second turn from now, or later.
pub const TURNS: u32 = 2;
/// Master Rule 1, as the engine takes a duel's rules.
const MASTER_RULE_1: u64 = 0xD0700;
/// The questions after which a play is given up, which none comes near.
const QUESTIONS: usize = 2_000;

/// The engine with its cards and scripts, and the network: what a worker opens once.
pub struct Ahead {
    environment: Environment,
    model: Model,
    /// Whether plays go on from the hidden cards as they truly lie.
    cheats: bool,
    /// Whether the other player's answers in a play are drawn by the network's odds, and not its
    /// first choices.
    varied: bool,
}

/// A decision of the network's seat, as [`Table::to`] tells it.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct About {
    /// The seat asked: 0 goes first.
    pub seat: u8,
    pub turn: u32,
    /// What kind of decision, as a view numbers them, and how many answers it has: the duel is
    /// where its host has it only if both are the host's.
    pub kind: u8,
    pub choices: usize,
    /// The network's own answer, without looking ahead.
    pub first: usize,
    /// How it holds the duel to stand for its seat, from -1 (lost) to 1 (won).
    pub value: f32,
    /// The answers to play on from, the likeliest first; none where the decision is not one to
    /// look ahead from.
    pub answers: Vec<usize>,
}

/// What the network's seat answers at a question, for a host whose engine is given it as it is.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Response {
    /// The engine's own bytes, as a record holds them.
    pub response: String,
    /// The answers the record held before it.
    pub after: usize,
    /// The decision it answers, or begins to; none where the network is asked nothing: the seat
    /// has one answer, or a card goes to one zone or another, which is drawn.
    pub about: Option<About>,
}

/// A duel being played, taken up at one decision after another, and played on from each as often
/// as asked.
pub struct Table<'a> {
    ahead: &'a Ahead,
    /// None until its first decision: a duel takes its memory in one piece, and a page has none
    /// to spare for two.
    episode: Option<Episode<'a>>,
    /// The duel but for its answers: another one is another table's.
    deal: Value,
    /// The answers followed so far, as the record has them, and the duel after them.
    followed: Vec<Value>,
    whole: Option<Saved>,
    /// The decision that waits there.
    waiting: Option<Waiting>,
}

/// A decision that waits to be played on from.
struct Waiting {
    about: About,
    /// The answers the record holds before it.
    after: usize,
    /// The duel as its plays begin: where the decision waits or, for a pick among cards one of
    /// which the seat cannot see, at the command that led to it ([`Table::begin`]).
    saved: Saved,
    /// The seat's own answers from there to the decision.
    since: Vec<(u8, Vec<u8>)>,
}

impl Ahead {
    /// Open the card database and the folder of scripts, and read a release's weights.  It looks
    /// ahead fairly unless `cheats`.
    pub fn open(cards: &Path, scripts: &Path, weights: &[u8], cheats: bool) -> Result<Ahead> {
        Ok(Ahead { environment: Environment::without_decks(cards, scripts)?, model: Model::from_safetensors(weights)?, cheats, varied: cheats })
    }

    /// The same with the other player's answers in its plays drawn by the network's odds, or at its
    /// first choices.  Unless told, drawn where it cheats: with the true cards and first choices
    /// every world is one and the same play, and what it comes to is taken for certain of a person
    /// who answers otherwise.
    pub fn varied(mut self, varied: bool) -> Ahead {
        self.varied = varied;
        self
    }

    /// What the network's file tells of it.
    pub fn about(&self) -> &model::About {
        &self.model.about
    }

    /// A table for the duel of a record (the JSON form of the policies' `Recorded`), none of its
    /// answers followed yet.
    pub fn table(&self, record: &Value) -> Table<'_> {
        let mut deal = record.clone();
        deal["responses"] = json!([]);
        Table { ahead: self, episode: None, deal, followed: Vec::new(), whole: None, waiting: None }
    }

    fn start(&self, record: &Value) -> Result<Episode<'_>> {
        // Of the other player's cards it was shown, those it can still tell apart lie in every world
        // where they are, though the network that plays on is shown no more than it was trained on.
        let full = self.model.about.reading.told;
        let seat = json!({"control": "record", "handover": true, "alone": true, "full": full, "remembers": !self.cheats});
        let setup = json!({"seed": 0, "decks": ["", ""], "seats": [seat, seat], "record": record, "limit": 100_000});
        self.environment.start(&serde_json::from_value(setup).map_err(|e| e.to_string())?)
    }

    /// The duel as it stands for its plays to begin from: its hidden copies of a card in one order
    /// whichever is where, and of the other player's earlier answers, which their network reads as
    /// it goes on, only what the seat saw of them, unless it cheats.
    fn even(&self, episode: &mut Episode) -> Result<Saved> {
        episode.even_copies()?;
        if !self.cheats {
            episode.even_trail()?;
        }
        episode.save()
    }

    fn ask(&self, view: &View) -> Result<Output> {
        self.model.forward(&self.environment.pack(view)?)
    }
}

impl Table<'_> {
    /// Whether `record` is of the duel at this table, further on or where it is.
    pub fn is_of(&self, record: &Value) -> bool {
        let same = |key: &str| self.deal[key] == record[key];
        let answers = record["responses"].as_array().map_or(&[][..], Vec::as_slice);
        ["seed", "flags", "decks", "rules", "start_lp", "start_hand", "draw_count"].into_iter().all(same) && answers.starts_with(&self.followed)
    }

    /// Follow the duel to where the answers of `record`, which is this table's, end: the decision
    /// that waits there, of either seat.  None where the duel ends there, or goes on by itself: the
    /// seat asked has one answer.  What either seat answered before is as it was played.
    fn reach(&mut self, record: &Value) -> Result<Option<View>> {
        self.waiting = None;
        let answers = record["responses"].as_array().ok_or("no responses in the record")?;
        let episode = match (&mut self.episode, &self.whole) {
            (Some(episode), Some(whole)) => {
                episode.restore(whole)?;
                episode.follow(answers[self.followed.len()..].iter().map(answer).collect::<Result<Vec<_>>>()?)?;
                episode
            }
            (episode, _) => {
                *episode = None;
                episode.insert(self.ahead.start(record)?)
            }
        };
        let event = episode.advance()?;
        if let Some(failure) = event.over.and_then(|over| over.failure) {
            return Err(failure);
        }
        let Some(view) = event.decision else { return Ok(None) };
        if view.answer < answers.len() {
            return Err(format!("the duel is asked after {} answers what its record does not answer", view.answer));
        }
        // A duel that has gone on by itself, past a question with one answer, is not where the
        // record has it: it goes on from the place before.
        if view.answer > answers.len() {
            return Ok(None);
        }
        self.whole = Some(episode.save()?);
        self.followed.clone_from(answers);
        Ok(Some(view))
    }

    /// What [`Table::to`] tells of a decision that waits, and the seat's own answers between the
    /// place its plays begin at, where the duel then stands, and it.
    fn about(&mut self, view: &View) -> Result<(About, Vec<(u8, Vec<u8>)>)> {
        let output = self.ahead.ask(view)?;
        let mut about = About {
            seat: view.player,
            turn: view.turn,
            kind: view.question.kind,
            choices: view.choices.len(),
            first: output.first_choice(),
            value: output.value,
            answers: Vec::new(),
        };
        let mut since = Vec::new();
        if searched(view) {
            let answers = likeliest(view, &output.logits);
            let fair = !self.ahead.cheats;
            // Where no world is to be dealt the engine may hold a card of theirs in its place.
            let dealt = if fair && answers.len() > 1 && unseen(view) {
                self.begin(view.player)?.map(|answers| since = answers).is_some()
            } else {
                !fair || self.episode.as_ref().map_or(Ok(false), Episode::dealable)?
            };
            if dealt {
                about.answers = answers;
            }
        }
        Ok((about, since))
    }

    /// Go back to the command that led to the pick waiting where the answers followed end, and tell
    /// the seat's answers from there to it.  The engine holds the cards it offers by what they are:
    /// dealt another card in its place, a Set card picked would be one of the hand.  So the world is
    /// dealt before they are offered.  None, and the duel where it was, where no command leads
    /// there by the seat's answers alone, or no world can be dealt at it: what the other player
    /// answered since they may not have been asked in another world.
    fn begin(&mut self, seat: u8) -> Result<Option<Vec<(u8, Vec<u8>)>>> {
        let answers = std::mem::take(&mut self.followed);
        let mut record = self.deal.clone();
        let mut found = None;
        for at in (0..answers.len()).rev() {
            if answer(&answers[at])?.0 != seat {
                break;
            }
            record["responses"] = json!(answers[..at]);
            self.whole = None;
            let Some(view) = self.reach(&record)? else { continue };
            if view.player == seat && view.step == 0 && COMMANDS.contains(&view.question.kind) {
                if self.episode.as_ref().map_or(Ok(false), Episode::dealable)? {
                    found = Some(answers[at..].iter().map(answer).collect::<Result<Vec<_>>>()?);
                }
                break;
            }
        }
        if found.is_none() {
            record["responses"] = json!(answers);
            self.whole = None;
            self.reach(&record)?;
        }
        Ok(found)
    }

    /// Follow the duel to where the answers of `record`, which is this table's, end: the decision
    /// of `seat` there.  None where that seat is not asked a thing there it could answer in two
    /// ways, or the other one is asked.  What the seat answered before is as it was played.
    pub fn to(&mut self, record: &Value, seat: u8) -> Result<Option<&About>> {
        if let Some(view) = self.reach(record)?.filter(|view| view.player == seat) {
            let (about, since) = self.about(&view)?;
            let episode = self.episode.as_mut().ok_or("no duel was taken up")?;
            let saved = if about.answers.is_empty() { episode.save()? } else { self.ahead.even(episode)? };
            self.waiting = Some(Waiting { about, after: view.answer, saved, since });
        }
        Ok(self.waiting.as_ref().map(|waiting| &waiting.about))
    }

    /// How the seat stands after `choice` in the world `world`, from -1 (lost) to 1 (won), once
    /// both seats have gone on by the network's first choices, or the other one by answers drawn
    /// from its odds ([`Ahead::varied`]).  None where the world cannot be
    /// dealt, the engine stops the duel, or the pick is not offered in that world as it is in the
    /// duel.  The same choice and world always turn out the same.
    pub fn play(&mut self, choice: usize, world: u32) -> Result<Option<f32>> {
        let (Some(episode), Some(Waiting { about, after, saved, since })) = (&mut self.episode, &self.waiting) else {
            return Err("no decision waits to play on from".into());
        };
        episode.restore(saved)?;
        let seed = world_seed(*after, world);
        if self.ahead.cheats {
            episode.redraw(seed)?;
        } else if !episode.deal(seed)? {
            return Ok(None);
        } else {
            episode.even_effects()?;
        }
        episode.watch_turn();
        if !since.is_empty() {
            episode.follow(since.iter().cloned())?;
            let asked = episode.advance()?.decision;
            let same = |view: &View| (view.player, view.question.kind, view.choices.len(), view.answer) == (about.seat, about.kind, about.choices, *after);
            if !asked.is_some_and(|view| same(&view)) {
                return Ok(None);
            }
        }
        episode.choose(choice)?;
        let mut chance = Chance(seed);
        for _ in 0..QUESTIONS {
            let event = episode.advance()?;
            if let Some(over) = event.over {
                return Ok(match over.winner {
                    _ if over.failure.is_some() => None,
                    Some(winner) if winner < 2 => Some(if winner == about.seat { 1.0 } else { -1.0 }),
                    _ => Some(0.0),
                });
            }
            let view = event.decision.ok_or("the duel stopped short of a decision")?;
            let output = self.ahead.ask(&view)?;
            if view.player == about.seat && view.turn >= about.turn + TURNS {
                return Ok(Some(output.value));
            }
            let varied = self.ahead.varied && view.player != about.seat;
            episode.choose(if varied { output.drawn(chance.next()) } else { output.first_choice() })?;
        }
        Ok(None)
    }

    /// How the turn ended that the last [`Table::play`] began in.  None where it did not: the world
    /// could not be played.
    pub fn ended(&self) -> Option<End> {
        self.episode.as_ref().and_then(Episode::turn_ended)
    }

    /// What `seat` answers the engine where the answers of `record`, which is this table's, end:
    /// `choice` of the decision there, one it looked ahead from, or the network's first one, and
    /// its first choices for what that leads to before the engine is answered.  Every question
    /// that seat is asked has a response, a decision or not, and the same one each time.
    pub fn respond(&mut self, record: &Value, seat: u8, choice: Option<usize>) -> Result<Response> {
        let after = record["responses"].as_array().map_or(0, Vec::len);
        let nothing = || format!("the seat {seat} is asked nothing after {after} answers");
        let about = match self.reach(record)? {
            Some(view) if view.player != seat => return Err(nothing()),
            Some(view) => {
                let (about, since) = self.about(&view)?;
                if !since.is_empty() {
                    self.reach(record)?;
                }
                Some(about)
            }
            None => None,
        };
        let episode = self.episode.as_mut().ok_or("no duel was taken up")?;
        if let Some(about) = &about {
            episode.choose(choice.unwrap_or(about.first))?;
        }
        while episode.responses().len() <= after {
            let view = episode.advance()?.decision.ok_or("the duel is over, and asks nothing")?;
            if episode.responses().len() <= after {
                episode.choose(self.ahead.ask(&view)?.first_choice())?;
            }
        }
        let (player, bytes) = &episode.responses()[after];
        if *player != seat {
            return Err(nothing());
        }
        Ok(Response { response: bytes.iter().map(|byte| format!("{byte:02x}")).collect(), after, about })
    }

    /// Give the duel other hidden cards for its plays, those of the world `world`: another hand
    /// and other Set cards to the other player, but for those the seat was shown and can still tell
    /// apart, their hand in another order, and both Decks, and none of the answers they gave that
    /// tell of the true ones.  Every play must
    /// turn out as it did, to the last bit, since none may know which cards are the true ones; but
    /// where it cheats.
    /// The duel itself goes on from the true ones ([`Table::to`]).
    pub fn redeal(&mut self, world: u32) -> Result<()> {
        let (Some(episode), Some(whole), Some(Waiting { saved, .. })) = (&mut self.episode, &self.whole, &mut self.waiting) else {
            return Err("no decision waits to deal again".into());
        };
        episode.restore(whole)?;
        if !episode.deal(world_seed(!self.followed.len(), world))? {
            let failure = episode.advance()?.over.and_then(|over| over.failure);
            return Err(failure.unwrap_or_else(|| "a world cannot be dealt".into()));
        }
        if !self.ahead.cheats {
            episode.stir_hand(world_seed(self.followed.len(), world))?;
            episode.even_trail()?;
        }
        *saved = self.ahead.even(episode)?;
        Ok(())
    }
}

/// The record of a duel as a page keeps it: the record itself, or a saved game of Beat Claudi-oh's
/// that holds one as its `duel`, whose rules go without saying (Master Rule 1, with 8,000 Life
/// Points and five cards).
pub fn record(kept: &str) -> Result<Value> {
    let mut told: Value = serde_json::from_str(kept).map_err(|e| format!("the record: {e}"))?;
    if told.get("duel").is_none() {
        return Ok(told);
    }
    if !told["rules"].is_null() {
        return Err(format!("a duel by other rules than Master Rule 1's: {}", told["rules"]));
    }
    let mut duel = told["duel"].take();
    let fields = duel.as_object_mut().ok_or("the saved game's duel is not one")?;
    for (field, usual) in [("flags", MASTER_RULE_1), ("start_lp", 8_000), ("start_hand", 5), ("draw_count", 1)] {
        fields.entry(field).or_insert_with(|| json!(usual));
    }
    Ok(duel)
}

/// An answer of a record: who gave it, and its bytes.
fn answer(told: &Value) -> Result<(u8, Vec<u8>)> {
    let player = told[0].as_u64().ok_or("a response without its player")? as u8;
    let hex = told[1].as_str().ok_or("a response without its bytes")?;
    let bytes = (0..hex.len() / 2).map(|at| u8::from_str_radix(hex.get(2 * at..2 * at + 2).unwrap_or("-"), 16));
    Ok((player, bytes.collect::<std::result::Result<_, _>>().map_err(|e| format!("a response's bytes: {e}"))?))
}

/// The seed of a world of the decision after `answers` answers: the same for every choice played
/// on from it, and nothing of the duel's own seed.
fn world_seed(answers: usize, world: u32) -> u64 {
    ((answers as u32 as u64).wrapping_add(1).wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ (u64::from(world) + 1).wrapping_mul(0x94D0_49BB_1331_11EB)
}

/// The chances of one play, each from 0 to 1 (SplitMix64).
struct Chance(u64);

impl Chance {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Whether a decision is one to look ahead from: more than one answer, and the first of what it
/// leads to, or the first card picked of those the engine asks for at once.
fn searched(view: &View) -> bool {
    (SEARCHED.contains(&view.question.kind) || view.question.kind == PICK)
        && view.step == 0
        && view.choices.len() > 1
}

/// Whether a card the seat cannot see is among those offered.
fn unseen(view: &View) -> bool {
    view.choices.iter().flat_map(|choice| choice.card.iter().chain(&choice.members)).any(|card| card.code == 0 && card.card >= 0)
}

/// The likeliest answers by their scores, the first choice first, copies of one card alike
/// counted once.  Where doing nothing is an answer and is none of them it is played on too, the
/// last: a network sure of a play gives it no odds, and it is what every play is to be held to.
fn likeliest(view: &View, scores: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).filter(|index| scores[*index].is_finite()).collect();
    order.sort_by(|one, other| scores[*other].total_cmp(&scores[*one]).then(one.cmp(other)));
    let idle = |index: &usize| IDLE.contains(&view.choices[*index].kind);
    let nothing = order.iter().copied().find(idle);
    let mut kept: Vec<usize> = Vec::new();
    for index in order {
        if kept.len() < ANSWERS && !kept.iter().any(|other| told(view, *other) == told(view, index)) {
            kept.push(index);
        }
    }
    if !kept.iter().any(idle) {
        kept.extend(nothing);
    }
    kept
}

/// What tells two answers apart: two copies of a card in one place are one answer, two cards the
/// seat cannot see are two.
fn told(view: &View, index: usize) -> (u8, u64, Vec<(u32, u8, u8, i32)>) {
    let answer = &view.choices[index];
    let mut cards: Vec<_> = answer.card.iter().chain(&answer.members).map(|card| (card.code, card.controller, card.location, if card.code == 0 { card.card } else { -1 })).collect();
    cards.sort_unstable();
    (answer.kind, answer.description, cards)
}
