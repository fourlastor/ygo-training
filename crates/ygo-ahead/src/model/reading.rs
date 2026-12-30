//! Answers that read the cards, each apart, and each other: the trainer's `ReadingAnswers`.

use std::rc::Rc;

use super::relu;
use super::weights::Linear;

/// The answers of a decision that has no more of them than this read each other.
const ANSWERS: usize = 64;
const HEADS: usize = 4;

/// PyTorch's LayerNorm.
pub(crate) struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    pub fn apply(&self, values: &[f32]) -> Vec<f32> {
        let count = values.len() as f32;
        let mean = values.iter().sum::<f32>() / count;
        let spread = values.iter().map(|value| (value - mean) * (value - mean)).sum::<f32>() / count;
        let scale = 1.0 / (spread + 1e-5).sqrt();
        values.iter().zip(&self.weight).zip(&self.bias).map(|((value, weight), bias)| (value - mean) * scale * weight + bias).collect()
    }
}

pub(crate) struct ReadingLayer {
    pub first: Norm,
    pub asks: Linear,
    pub keys: Linear,
    pub values: Linear,
    pub attend_out: Linear,
    pub second: Norm,
    pub forward_0: Linear,
    pub forward_2: Linear,
}

/// What a card or an answer tells those that ask: its key and its value.
type Tells = (Vec<f32>, Vec<f32>);

/// A card as every layer's answers find it: what it was worked out from does not change with the
/// answers, so it is kept from one decision to the next.
pub(crate) type CardTells = Vec<Tells>;

impl ReadingLayer {
    fn tells(&self, told: &[f32]) -> Tells {
        (self.keys.apply(told), self.values.apply(told))
    }

    /// What `asking` reads of all that tell, each head for itself.
    fn attend(&self, asking: &[f32], tells: &[&Tells]) -> Vec<f32> {
        let query = self.asks.apply(asking);
        let width = query.len() / HEADS;
        let scale = (width as f32).powf(-0.5);
        let mut read = vec![0.0f32; query.len()];
        let mut odds = vec![0.0f32; tells.len()];
        for head in 0..HEADS {
            let part = head * width..(head + 1) * width;
            for (odd, (key, _)) in odds.iter_mut().zip(tells) {
                *odd = query[part.clone()].iter().zip(&key[part.clone()]).map(|(one, other)| one * other).sum::<f32>() * scale;
            }
            let highest = odds.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for odd in &mut odds {
                *odd = (*odd - highest).exp();
            }
            let total = odds.iter().sum::<f32>();
            for (odd, (_, value)) in odds.iter().zip(tells) {
                let share = odd / total;
                for (sum, value) in read[part.clone()].iter_mut().zip(&value[part.clone()]) {
                    *sum += value * share;
                }
            }
        }
        self.attend_out.apply(&read)
    }
}

pub(crate) struct ReadingAnswers {
    pub answer: Linear,
    pub card: Linear,
    pub cards: Norm,
    pub layers: Vec<ReadingLayer>,
    pub last: Norm,
    pub read: Linear,
}

impl ReadingAnswers {
    /// What a card, as the state has it, tells the answers of every layer.
    pub fn card_tells(&self, card: &[f32]) -> CardTells {
        let card = self.cards.apply(&self.card.apply(card));
        self.layers.iter().map(|layer| layer.tells(&card)).collect()
    }

    /// What each answer, given as the state and the answer side by side, reads of the cards and of
    /// the others, to be added to it.  The answers of a decision with more than [`ANSWERS`] read
    /// the cards alone, where there are any.
    pub fn apply(&self, answers: &[Vec<f32>], cards: &[Rc<CardTells>]) -> Vec<Vec<f32>> {
        let mut x: Vec<Vec<f32>> = answers.iter().map(|answer| self.answer.apply(answer)).collect();
        let others = if answers.len() <= ANSWERS || cards.is_empty() { answers.len().min(ANSWERS) } else { 0 };
        for (index, layer) in self.layers.iter().enumerate() {
            let asking: Vec<Vec<f32>> = x.iter().map(|answer| layer.first.apply(answer)).collect();
            let said: Vec<Tells> = asking[..others].iter().map(|answer| layer.tells(answer)).collect();
            let tells: Vec<&Tells> = cards.iter().map(|card| &card[index]).chain(&said).collect();
            for (x, asking) in x.iter_mut().zip(&asking) {
                add(x, &layer.attend(asking, &tells));
                let mut hidden = layer.forward_0.apply(&layer.second.apply(x));
                relu(&mut hidden);
                add(x, &layer.forward_2.apply(&hidden));
            }
        }
        x.iter().map(|answer| self.read.apply(&self.last.apply(answer))).collect()
    }
}

pub(crate) fn add(to: &mut [f32], more: &[f32]) {
    for (to, more) in to.iter_mut().zip(more) {
        *to += more;
    }
}
