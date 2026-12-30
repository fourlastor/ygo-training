//! A released network, and what it answers to a decision.
//!
//! The network is the trainer's `PolicyValueNet` (`ygo_training/model.py`, which stays the
//! reference): [`Model::forward`] is its `evaluate` for one decision, in plain Rust on one
//! thread, so that it runs in a page.  The input is what `ygo-model-input` packs; the weights
//! are a release's `.safetensors`, read from memory.  Written for Beat Claudi-oh, whose seats
//! answer with it, and made faster here, where a decision asks it some thousand times.
//! `tests/outputs.rs` holds it to what the trainer's own network answered.

use std::collections::HashMap;
use std::rc::Rc;

use ygo_model_input::pack::{Data, Packed, ACTION_SCALARS, FACTS};

mod reading;
mod weights;

use reading::{add, CardTells};
pub use weights::{About, Model, Reading};
use weights::{Linear, Told, NOTE_WIDTH};

use crate::Result;

/// The two zones of the field, as a view numbers locations.
const MONSTER_ZONE: i64 = 3;
const SPELL_TRAP_ZONE: i64 = 4;

/// What the network makes of a decision.
#[derive(Clone, Debug)]
pub struct Output {
    /// A score for each answer of the view, in its order.
    pub logits: Vec<f32>,
    /// How the duel stands for the seat, from -1 (lost) to 1 (won).
    pub value: f32,
}

impl Output {
    /// The answer taken: the highest score, the first of them where several are equal.
    pub fn first_choice(&self) -> usize {
        let mut best = 0;
        for (index, logit) in self.logits.iter().enumerate() {
            if *logit > self.logits[best] {
                best = index;
            }
        }
        best
    }

    /// The answer a `chance` from 0 to 1 falls on, each as wide as its odds.
    pub fn drawn(&self, chance: f64) -> usize {
        let best = f64::from(self.logits[self.first_choice()]);
        let odds: Vec<f64> = self.logits.iter().map(|logit| (f64::from(*logit) - best).exp()).collect();
        let mut left = chance * odds.iter().sum::<f64>();
        for (index, odd) in odds.iter().enumerate() {
            left -= odd;
            if left < 0.0 {
                return index;
            }
        }
        self.first_choice()
    }
}

#[test]
fn an_answer_is_drawn_as_often_as_its_odds() {
    let output = Output { logits: vec![1.0, f32::NEG_INFINITY, 1.0 + 3f32.ln(), 1.0], value: 0.0 };
    let mut times = [0; 4];
    for at in 0..1000 {
        times[output.drawn(f64::from(at) / 1000.0)] += 1;
    }
    assert!((199..=201).contains(&times[0]) && times[1] == 0 && (599..=601).contains(&times[2]), "{times:?}");
    assert_eq!(output.drawn(1.0), 2);
}

fn relu(values: &mut [f32]) {
    for value in values {
        *value = value.max(0.0);
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Cards and earlier answers come back from one decision to the next, played ahead above all:
/// what each was encoded as, and where the LSTM was left by each beginning of a history.  Each
/// under a hash of all it was worked out from.
#[derive(Default)]
pub(crate) struct Kept {
    cards: HashMap<u128, Vec<f32>, Hashed>,
    /// What each card tells the answers that read it, of a network whose answers do.
    tells: HashMap<u128, Rc<CardTells>, Hashed>,
    steps: HashMap<u128, Vec<f32>, Hashed>,
    states: HashMap<u128, (Vec<f32>, Vec<f32>), Hashed>,
}

/// How many of each are kept: at the most, all are let go of and kept anew.
const MOST: usize = 8_000;

type Hashed = std::hash::BuildHasherDefault<Half>;

/// The keys are hashes already: a half of one is enough to find it by.
#[derive(Default)]
struct Half(u64);

impl std::hash::Hasher for Half {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only a u128 is hashed")
    }
    fn write_u128(&mut self, value: u128) {
        self.0 = value as u64;
    }
}

fn mixed(key: u128, value: u64) -> u128 {
    let (low, high) = (key as u64, (key >> 64) as u64);
    let low = (low ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    let high = (high.rotate_left(23) ^ value).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (low >> 17);
    u128::from(low) | (u128::from(high) << 64)
}

fn mixed_whole(key: u128, values: &[i64]) -> u128 {
    values.iter().fold(key, |key, value| mixed(key, *value as u64))
}

fn mixed_real(key: u128, values: &[f32]) -> u128 {
    values.iter().fold(key, |key, value| mixed(key, u64::from(value.to_bits())))
}

/// The arrays of a decision, by name.
struct Arrays<'a>(&'a Packed);

impl<'a> Arrays<'a> {
    fn data(&self, name: &str) -> Result<(&'a [usize], &'a Data)> {
        let (_, array) = self.0.arrays.iter().find(|(key, _)| key == name).ok_or_else(|| format!("the input has no {name}"))?;
        Ok((&array.shape, &array.data))
    }

    fn whole(&self, name: &str) -> Result<&'a [i64]> {
        match self.data(name)?.1 {
            Data::I64(values) => Ok(values),
            _ => Err(format!("{name} is not whole numbers")),
        }
    }

    fn real(&self, name: &str) -> Result<&'a [f32]> {
        match self.data(name)?.1 {
            Data::F32(values) => Ok(values),
            _ => Err(format!("{name} is not real numbers")),
        }
    }

    fn flags(&self, name: &str) -> Result<&'a [u8]> {
        match self.data(name)?.1 {
            Data::Bool(values) => Ok(values),
            _ => Err(format!("{name} is not flags")),
        }
    }

    fn one(&self, name: &str) -> Result<i64> {
        self.whole(name)?.first().copied().ok_or_else(|| format!("{name} is empty"))
    }

    fn shape(&self, name: &str) -> Result<&'a [usize]> {
        Ok(self.data(name)?.0)
    }
}

/// The cards under one prefix of the input: each where it lies and as it is.
struct Placed<'a> {
    card: &'a [i64],
    location: &'a [i64],
    position: &'a [i64],
    controller: &'a [i64],
    categories: &'a [i64],
    numeric: &'a [f32],
    status: &'a [f32],
}

impl<'a> Placed<'a> {
    fn of(arrays: &Arrays<'a>, prefix: &str) -> Result<Placed<'a>> {
        Ok(Placed {
            card: arrays.whole(&format!("{prefix}card"))?,
            location: arrays.whole(&format!("{prefix}location"))?,
            position: arrays.whole(&format!("{prefix}position"))?,
            controller: arrays.whole(&format!("{prefix}controller"))?,
            categories: arrays.whole(&format!("{prefix}categories"))?,
            numeric: arrays.real(&format!("{prefix}numeric"))?,
            status: arrays.real(&format!("{prefix}status"))?,
        })
    }
}

/// The cards of a decision, each encoded once: those of the state and, where the network is shown
/// all a player can tell, those that its question and answers name and are none of them.
struct Cards {
    width: usize,
    /// How many are the state's.
    state: usize,
    tokens: Vec<f32>,
    /// A hash of all each was worked out from.
    keys: Vec<u128>,
}

impl Cards {
    fn row(&self, row: usize) -> &[f32] {
        &self.tokens[row * self.width..(row + 1) * self.width]
    }

    /// The card at a place as the input counts them: a row of the state's from 1, below zero a
    /// row of the others from 1, and at 0 none.
    fn at(&self, place: i64) -> Vec<f32> {
        match place {
            0 => vec![0.0; self.width],
            1.. => self.row(place as usize - 1).to_vec(),
            _ => self.row(self.state + place.unsigned_abs() as usize - 1).to_vec(),
        }
    }
}

/// The cards the question or its answers name: each as it lies, or its place among the decision's.
enum Named<'a> {
    Cards(Placed<'a>),
    Places(&'a [i64]),
}

impl<'a> Named<'a> {
    fn of(arrays: &Arrays<'a>, prefix: &str, told: bool) -> Result<Named<'a>> {
        Ok(if told { Named::Places(arrays.whole(&format!("{prefix}place"))?) } else { Named::Cards(Placed::of(arrays, prefix)?) })
    }
}

/// The effect an answer names, as the input gives it, as one of sixteen.
fn effect_kind(effect: f32) -> i64 {
    (effect * 15.0).round().clamp(0.0, 15.0) as i64
}

/// Where the effect an answer names stands among its numbers, the history's and its own.
const HISTORY_EFFECT: usize = 0;
const ACTION_EFFECT: usize = 5;

/// The mean of the rows, each `width` long, that `kept` keeps; zeros when it keeps none.
fn masked_mean(rows: &[f32], width: usize, kept: impl Fn(usize) -> bool) -> Vec<f32> {
    let mut mean = vec![0.0f32; width];
    let mut count = 0usize;
    for (index, row) in rows.chunks_exact(width).enumerate() {
        if kept(index) {
            count += 1;
            for (sum, value) in mean.iter_mut().zip(row) {
                *sum += value;
            }
        }
    }
    let count = count.max(1) as f32;
    for value in &mut mean {
        *value /= count;
    }
    mean
}

impl Model {
    /// A card as printed: its identity and what the database says of it.
    fn card(&self, code: i64, categories: &[i64], numeric: &[f32], into: &mut Vec<f32>) -> Result<()> {
        let w = &self.weights;
        w.identity.put(code, into)?;
        w.card_kind.put(categories[0], into)?;
        w.attribute.put(categories[1], into)?;
        w.race.put(categories[2], into)?;
        w.level.put(categories[3], into)?;
        // The archetypes a card belongs to, as one: their mean.
        let start = into.len();
        into.resize(start + w.setcode.width, 0.0);
        let mut sets = 0usize;
        for setcode in categories[4..8].iter().filter(|setcode| **setcode != 0) {
            let row = w.setcode.row(*setcode)?;
            for (sum, value) in into[start..].iter_mut().zip(row) {
                *sum += value;
            }
            sets += 1;
        }
        if sets > 1 {
            for value in &mut into[start..] {
                *value /= sets as f32;
            }
        }
        let mut hidden = w.card_numeric_0.apply(numeric);
        relu(&mut hidden);
        let mut printed = w.card_numeric_2.apply(&hidden);
        relu(&mut printed);
        into.extend_from_slice(&printed);
        Ok(())
    }

    /// The card in `row` of `cards`, where it lies, with what was done to it and by it where the
    /// network is told that; and a hash of all it was worked out from.
    fn placed(&self, cards: &Placed, row: usize, facts: &[f32]) -> Result<(u128, Vec<f32>)> {
        let w = &self.weights;
        let (categories, numeric, status) = (cards.categories.len() / cards.card.len(), cards.numeric.len() / cards.card.len(), cards.status.len() / cards.card.len());
        let key = mixed_whole(mixed_whole(1, &[cards.card[row], cards.location[row], cards.position[row], cards.controller[row]]), &cards.categories[row * categories..(row + 1) * categories]);
        let key = mixed_real(mixed_real(key, &cards.numeric[row * numeric..(row + 1) * numeric]), &cards.status[row * status..(row + 1) * status]);
        let key = mixed_real(key, facts);
        if let Some(placed) = self.kept.borrow().cards.get(&key) {
            return Ok((key, placed.clone()));
        }
        let mut input = Vec::with_capacity(w.placed_card.inputs);
        self.card(cards.card[row], &cards.categories[row * categories..(row + 1) * categories], &cards.numeric[row * numeric..(row + 1) * numeric], &mut input)?;
        w.location.put(cards.location[row], &mut input)?;
        w.position.put(cards.position[row], &mut input)?;
        w.controller.put(cards.controller[row], &mut input)?;
        input.extend_from_slice(&cards.status[row * status..(row + 1) * status]);
        input.extend_from_slice(facts);
        let mut placed = w.placed_card.apply(&input);
        relu(&mut placed);
        let mut kept = self.kept.borrow_mut();
        if kept.cards.len() >= MOST {
            kept.cards.clear();
        }
        kept.cards.insert(key, placed.clone());
        Ok((key, placed))
    }

    /// The cards of a decision: the state's and, of a network told all a player can tell, those
    /// known by their code alone, with what each reads of the one it lies under or holds to and
    /// of those that do so to it.
    fn cards(&self, arrays: &Arrays, board: &Placed) -> Result<Cards> {
        let width = self.weights.placed_card.outputs;
        let mut cards = Cards { width, state: board.card.len(), tokens: Vec::new(), keys: Vec::new() };
        let mut put = |(key, token): (u128, Vec<f32>)| {
            cards.keys.push(key);
            cards.tokens.extend_from_slice(&token);
        };
        let Some(told) = &self.weights.told else {
            for row in 0..board.card.len() {
                put(self.placed(board, row, &[])?);
            }
            return Ok(cards);
        };
        for (row, facts) in arrays.real("state_fact")?.chunks_exact(FACTS).enumerate() {
            put(self.placed(board, row, facts)?);
        }
        let named = Placed::of(arrays, "named_")?;
        for row in 0..arrays.one("named_length")?.max(0) as usize {
            put(self.placed(&named, row, &[0.0; FACTS])?);
        }
        self.hold(told, arrays, &mut cards)?;
        Ok(cards)
    }

    fn hold(&self, told: &Told, arrays: &Arrays, cards: &mut Cards) -> Result<()> {
        let pairs = arrays.whole("hold_card")?.iter().zip(arrays.whole("hold_host")?);
        // Rows counted from 1, 0 where there is none.
        let pairs: Vec<(usize, usize)> = pairs.filter(|(card, host)| **card > 0 && **host > 0).map(|(card, host)| (*card as usize - 1, *host as usize - 1)).collect();
        // Each reads the others as they are before any has read.
        let reads: Vec<_> = pairs.iter().map(|(card, host)| (told.holder.apply(cards.row(*host)), told.held.apply(cards.row(*card)), cards.keys[*host], cards.keys[*card])).collect();
        for ((card, host), (of_host, of_card, host_key, card_key)) in pairs.into_iter().zip(reads) {
            for (row, read, key, part) in [(card, of_host, host_key, 4), (host, of_card, card_key, 5)] {
                add(&mut cards.tokens[row * cards.width..(row + 1) * cards.width], &read);
                cards.keys[row] = mixed(mixed(mixed(cards.keys[row], part), key as u64), (key >> 64) as u64);
            }
        }
        Ok(())
    }

    /// The card in a slot of those the question or its answers name.
    fn named(&self, named: &Named, slot: usize, cards: &Cards) -> Result<Vec<f32>> {
        match named {
            Named::Cards(placed) => Ok(self.placed(placed, slot, &[])?.1),
            Named::Places(places) => Ok(cards.at(places[slot])),
        }
    }

    /// What the seat keeps in mind: its notes, each read, and their sum.
    fn notes(&self, told: &Told, arrays: &Arrays) -> Result<Vec<f32>> {
        let w = &self.weights;
        let [kind, controller, card, location, effect, option] = ["note_kind", "note_controller", "note_card", "note_location", "note_effect", "note_option"].map(|name| arrays.whole(name));
        let (kind, controller, card, location, effect, option) = (kind?, controller?, card?, location?, effect?, option?);
        let scalars = arrays.real("note_scalars")?;
        let per_scalars = scalars.len() / kind.len();
        let mut sum = vec![0.0f32; NOTE_WIDTH];
        for row in 0..(arrays.one("note_length")?.max(0) as usize).min(kind.len()) {
            let mut input = Vec::with_capacity(told.note.inputs);
            w.identity.put(card[row], &mut input)?;
            told.note_kind.put(kind[row], &mut input)?;
            w.controller.put(controller[row], &mut input)?;
            w.location.put(location[row], &mut input)?;
            told.effect.put(effect[row], &mut input)?;
            told.option.put(option[row], &mut input)?;
            input.extend_from_slice(&scalars[row * per_scalars..(row + 1) * per_scalars]);
            let mut note = told.note.apply(&input);
            relu(&mut note);
            add(&mut sum, &note);
        }
        // A decision has some two notes: the trainer's divisor for their sum.
        for value in &mut sum {
            *value /= 4.0;
        }
        Ok(sum)
    }

    /// What the state's card in `row` tells the answers that read it.
    fn card_tells(&self, reading: &reading::ReadingAnswers, cards: &Cards, row: usize) -> Rc<CardTells> {
        let mut kept = self.kept.borrow_mut();
        if let Some(tells) = kept.tells.get(&cards.keys[row]) {
            return tells.clone();
        }
        if kept.tells.len() >= MOST {
            kept.tells.clear();
        }
        let tells = Rc::new(reading.card_tells(cards.row(row)));
        kept.tells.insert(cards.keys[row], tells.clone());
        tells
    }

    /// The seat's own earlier answers, oldest first, as where an LSTM is left by the last.
    fn history(&self, arrays: &Arrays) -> Result<Vec<f32>> {
        let w = &self.weights;
        let hidden = w.history_hidden.inputs;
        let length = arrays.one("history_length")?.max(0) as usize;
        let (card, location, kind, scalars) = (arrays.whole("history_card")?, arrays.whole("history_location")?, arrays.whole("history_kind")?, arrays.real("history_scalars")?);
        let per_scalars = scalars.len() / card.len();
        let (mut h, mut c) = (vec![0.0f32; hidden], vec![0.0f32; hidden]);
        let length = length.min(card.len());
        let mut kept = self.kept.borrow_mut();
        if kept.steps.len() >= MOST {
            kept.steps.clear();
        }
        if kept.states.len() >= MOST {
            kept.states.clear();
        }
        let entries: Vec<u128> = (0..length).map(|step| mixed_real(mixed_whole(2, &[card[step], location[step], kind[step]]), &scalars[step * per_scalars..(step + 1) * per_scalars])).collect();
        let mut begun = Vec::with_capacity(length);
        let mut key = 3u128;
        for entry in &entries {
            key = mixed(mixed(key, *entry as u64), (*entry >> 64) as u64);
            begun.push(key);
        }
        let mut from = 0;
        for step in (0..length).rev() {
            if let Some((was_h, was_c)) = kept.states.get(&begun[step]) {
                h.copy_from_slice(was_h);
                c.copy_from_slice(was_c);
                from = step + 1;
                break;
            }
        }
        let mut input = Vec::with_capacity(w.history_input.inputs);
        for step in from..length {
            if !kept.steps.contains_key(&entries[step]) {
                input.clear();
                w.identity.put(card[step], &mut input)?;
                w.location.put(location[step], &mut input)?;
                w.action_kind.put(kind[step], &mut input)?;
                if let Some(effect) = &w.effect {
                    effect.put(effect_kind(scalars[step * per_scalars + HISTORY_EFFECT]), &mut input)?;
                }
                input.extend_from_slice(&scalars[step * per_scalars..(step + 1) * per_scalars]);
                kept.steps.insert(entries[step], w.history_input.apply(&input));
            }
            // The gates in PyTorch's order: input, forget, cell, output.
            let mut gates = kept.steps[&entries[step]].clone();
            for (gate, more) in gates.iter_mut().zip(w.history_hidden.apply(&h)) {
                *gate += more;
            }
            for unit in 0..hidden {
                let (i, f, g, o) = (sigmoid(gates[unit]), sigmoid(gates[hidden + unit]), gates[2 * hidden + unit].tanh(), sigmoid(gates[3 * hidden + unit]));
                c[unit] = f * c[unit] + i * g;
                h[unit] = o * c[unit].tanh();
            }
            kept.states.insert(begun[step], (h.clone(), c.clone()));
        }
        Ok(h)
    }

    /// The state: every card the seat sees, where the turn stands, the cards the decision is
    /// about, the seat's own answers so far and, where it is told them, its notes.
    fn state(&self, arrays: &Arrays, cards: &Cards, present: usize) -> Result<Vec<f32>> {
        let w = &self.weights;
        let mut state = masked_mean(&cards.tokens[..cards.state * cards.width], cards.width, |row| row < present);
        w.phase.put(arrays.one("phase")?, &mut state)?;
        w.decision_kind.put(arrays.one("decision_kind")?, &mut state)?;
        w.hint.put(arrays.one("decision_hint")?, &mut state)?;
        state.extend_from_slice(arrays.real("scalars")?);
        let context = Named::of(arrays, "context_", w.told.is_some())?;
        for (slot, shown) in arrays.flags("context_mask")?.iter().enumerate() {
            let mut card = self.named(&context, slot, cards)?;
            if let Some(told) = &w.told {
                told.effect.put(arrays.whole("context_effect")?[slot], &mut card)?;
            }
            let mut card = w.context.apply(&card);
            relu(&mut card);
            if *shown == 0 {
                card.fill(0.0);
            }
            state.extend_from_slice(&card);
        }
        state.extend_from_slice(&self.history(arrays)?);
        if let Some(told) = &w.told {
            state.extend_from_slice(&self.notes(told, arrays)?);
            state.extend_from_slice(arrays.real("told_scalars")?);
        }
        let mut state = w.state_0.apply(&state);
        relu(&mut state);
        let mut state = w.state_2.apply(&state);
        relu(&mut state);
        Ok(state)
    }

    /// Each answer: its card, its kind, and the cards it is made of.
    fn answers(&self, arrays: &Arrays, cards: &Cards) -> Result<Vec<Vec<f32>>> {
        let w = &self.weights;
        let kinds = arrays.whole("action_kind")?;
        let scalars = arrays.real("action_scalars")?;
        let card = Named::of(arrays, "action_", w.told.is_some())?;
        let members = Named::of(arrays, "action_member_", w.told.is_some())?;
        let across = arrays.shape("action_member_mask")?[1];
        let (member_value, member_order, member_mask) = (arrays.whole("action_member_value")?, arrays.real("action_member_order")?, arrays.flags("action_member_mask")?);
        let member_part = |value: i64| {
            let half = value & 0xffff;
            if self.about.reading.levels { half.min(16) as f32 / 16.0 } else { half as f32 / 65535.0 }
        };
        let mut answers = Vec::with_capacity(kinds.len());
        for (row, kind) in kinds.iter().enumerate() {
            let scalars = &scalars[row * ACTION_SCALARS..(row + 1) * ACTION_SCALARS];
            // An answer without a card has none to encode.
            let mut input = self.named(&card, row, cards)?;
            for value in &mut input {
                *value *= scalars[0];
            }
            w.action_kind.put(*kind, &mut input)?;
            if let Some(effect) = &w.effect {
                effect.put(effect_kind(scalars[ACTION_EFFECT]), &mut input)?;
            }
            input.extend_from_slice(scalars);
            let mut encoded = Vec::with_capacity(across * w.action_member.outputs);
            let mut count = 0usize;
            for column in 0..across {
                let place = row * across + column;
                // What is not a member of the answer is left out of the mean below.
                if member_mask[place] == 0 {
                    encoded.resize(encoded.len() + w.action_member.outputs, 0.0);
                    continue;
                }
                count += 1;
                let mut member = self.named(&members, place, cards)?;
                member.extend([member_part(member_value[place]), member_part(member_value[place] >> 16), member_order[place]]);
                let mut member = w.action_member.apply(&member);
                relu(&mut member);
                encoded.extend_from_slice(&member);
            }
            input.extend_from_slice(&masked_mean(&encoded, w.action_member.outputs, |column| member_mask[row * across + column] != 0));
            input.push(count as f32 / 64.0);
            if let Some(told) = &w.told {
                told.option.put(arrays.whole("action_option")?[row], &mut input)?;
            }
            let mut action = w.action.apply(&input);
            relu(&mut action);
            answers.push(action);
        }
        Ok(answers)
    }

    /// What the network answers to one decision.
    pub fn forward(&self, packed: &Packed) -> Result<Output> {
        let w = &self.weights;
        let arrays = Arrays(packed);
        if w.told.is_some() != arrays.data("state_fact").is_ok() {
            return Err("the decision is not packed as the network is shown it: its seat is another's".into());
        }
        let board = Placed::of(&arrays, "state_")?;
        let present = arrays.one("state_length")?.max(0) as usize;
        let cards = self.cards(&arrays, &board)?;
        let state = self.state(&arrays, &cards, present)?;
        let mut answers = self.answers(&arrays, &cards)?;
        if let Some(looking) = &w.board {
            let on_field: Vec<bool> = (0..cards.state).map(|row| row < present && matches!(board.location[row], MONSTER_ZONE | SPELL_TRAP_ZONE)).collect();
            for action in &mut answers {
                *action = looking.attend(action, &cards.tokens[..cards.state * cards.width], cards.width, &on_field);
            }
        }
        let beside_state = |action: &[f32]| [&state, action].concat();
        if let Some(reading) = &w.reading {
            let tells: Vec<Rc<CardTells>> = (0..present).map(|row| self.card_tells(reading, &cards, row)).collect();
            let asking: Vec<Vec<f32>> = answers.iter().map(|action| beside_state(action)).collect();
            for (action, read) in answers.iter_mut().zip(reading.apply(&asking, &tells)) {
                add(action, &read);
            }
        }
        let score = |action: &Vec<f32>| {
            let mut hidden = w.score_0.apply(&beside_state(action));
            relu(&mut hidden);
            w.score_2.apply(&hidden)[0]
        };
        let logits = answers.iter().map(score).collect();

        let mut hidden = w.value_0.apply(&state);
        relu(&mut hidden);
        let value = w.value_2.apply(&hidden)[0].tanh();
        Ok(Output { logits, value })
    }
}

/// An answer looking at each card on the field (the trainer's "individual-tokens").
/// Written from the reference and not yet held to it: no checkpoint of the kind was at hand.
pub(crate) struct Board {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub fusion: Linear,
}

impl Board {
    fn attend(&self, action: &[f32], tokens: &[f32], width: usize, on_field: &[bool]) -> Vec<f32> {
        let query = self.query.apply(action);
        let scale = (query.len() as f32).sqrt();
        let field: Vec<&[f32]> = tokens.chunks_exact(width).zip(on_field).filter(|(_, on)| **on).map(|(token, _)| token).collect();
        let scores: Vec<f32> = field.iter().map(|token| self.key.apply(token).iter().zip(&query).map(|(key, query)| key * query).sum::<f32>() / scale).collect();
        let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| (score - highest).exp()).collect();
        let total: f32 = weights.iter().sum();
        let mut context = vec![0.0f32; self.value.outputs];
        for (token, weight) in field.iter().zip(&weights) {
            for (sum, value) in context.iter_mut().zip(self.value.apply(token)) {
                *sum += value * weight / total;
            }
        }
        action.iter().zip(self.fusion.apply(&context)).map(|(action, more)| action + more).collect()
    }
}

