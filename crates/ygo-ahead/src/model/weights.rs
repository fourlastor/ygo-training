//! A checkpoint's weights, from the `model.safetensors` the trainer exports.

use std::collections::BTreeMap;

use serde_json::Value;

use super::reading::{Norm, ReadingAnswers, ReadingLayer};
use super::{Board, Result};

/// The checkpoint formats this forward pass was written for: 15, and those of the networks that
/// read their input otherwise, whose files tell how ([`Reading`]).  A file of format 15 tells
/// nothing of it.
const FORMATS: [&str; 5] = ["15", "17", "18", "21", "23"];

/// How wide the tables of an effect, of an option or a declaration and of a note's kind are, and
/// what a note is read to.
const EFFECT_WIDTH: usize = 8;
const OPTION_WIDTH: usize = 16;
const NOTE_KIND_WIDTH: usize = 16;
pub(crate) const NOTE_WIDTH: usize = 64;

/// `y = W x + b`.
pub(crate) struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Linear {
    /// The output, input by input: what is zero (half of what follows a ReLU) costs nothing,
    /// and each step is a sum of rows that the compiler turns into vector instructions.
    pub fn apply(&self, input: &[f32]) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.inputs);
        let mut output = match &self.bias {
            Some(bias) => bias.clone(),
            None => vec![0.0; self.outputs],
        };
        let n = self.outputs;
        let mut four = [(0usize, 0.0f32); 4];
        let mut held = 0;
        for (index, value) in input.iter().enumerate() {
            if *value == 0.0 {
                continue;
            }
            four[held] = (index, *value);
            held += 1;
            if held == 4 {
                held = 0;
                let [(a, x), (b, y), (c, z), (d, u)] = four;
                let (a, b, c, d) = (&self.weight[a * n..a * n + n], &self.weight[b * n..b * n + n], &self.weight[c * n..c * n + n], &self.weight[d * n..d * n + n]);
                for ((((out, a), b), c), d) in output.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                    *out += a * x + b * y + c * z + d * u;
                }
            }
        }
        for (index, value) in &four[..held] {
            for (out, weight) in output.iter_mut().zip(&self.weight[index * n..index * n + n]) {
                *out += weight * value;
            }
        }
        output
    }

    /// From rows of inputs, as a checkpoint keeps them, to rows of outputs.
    fn turned(inputs: usize, outputs: usize, rows: Vec<f32>) -> Vec<f32> {
        let mut weight = vec![0.0; rows.len()];
        for (out, row) in rows.chunks_exact(inputs).enumerate() {
            for (index, value) in row.iter().enumerate() {
                weight[index * outputs + out] = *value;
            }
        }
        weight
    }
}

/// A row of numbers for each index.
pub(crate) struct Embedding {
    pub width: usize,
    name: &'static str,
    weight: Vec<f32>,
}

impl Embedding {
    pub fn row(&self, index: i64) -> Result<&[f32]> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.weight.get(index * self.width..(index + 1) * self.width))
            .ok_or_else(|| format!("{} has no row {index}", self.name))
    }

    pub fn put(&self, index: i64, into: &mut Vec<f32>) -> Result<()> {
        into.extend_from_slice(self.row(index)?);
        Ok(())
    }
}

/// What a card's identity is looked up in.
pub(crate) enum Identity {
    /// The two halves of its code, so that none collides with another.
    Halves(Embedding, Embedding),
    /// A row of its own for each code, in order, and a last one of zeros for every other code.
    Rows(Vec<i64>, Embedding),
}

impl Identity {
    pub fn put(&self, code: i64, into: &mut Vec<f32>) -> Result<()> {
        match self {
            Identity::Halves(low, high) => {
                low.put(code & 0xffff, into)?;
                high.put((code >> 16) & 0xffff, into)
            }
            Identity::Rows(codes, table) => table.put(codes.binary_search(&code).unwrap_or(codes.len()) as i64, into),
        }
    }
}

/// How a network reads its input, where that is not as every network of format 15 does.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// It is shown all a player can tell of the duel, in the arrays packed for that.
    pub told: bool,
    /// A member's value as the input gives an answer's own, capped at 16 and divided by it.
    pub levels: bool,
}

/// What a network shown all a player can tell reads it by.
pub(crate) struct Told {
    pub effect: Embedding,
    pub option: Embedding,
    pub note_kind: Embedding,
    pub note: Linear,
    /// What a card reads of the one it lies under or holds to, and of those that do so to it.
    pub holder: Linear,
    pub held: Linear,
}

pub(crate) struct Weights {
    pub identity: Identity,
    pub card_kind: Embedding,
    pub attribute: Embedding,
    pub race: Embedding,
    pub level: Embedding,
    pub setcode: Embedding,
    pub location: Embedding,
    pub position: Embedding,
    pub controller: Embedding,
    pub phase: Embedding,
    pub decision_kind: Embedding,
    pub hint: Embedding,
    pub action_kind: Embedding,
    pub card_numeric_0: Linear,
    pub card_numeric_2: Linear,
    pub placed_card: Linear,
    pub context: Linear,
    pub action_member: Linear,
    /// The LSTM's two halves, with PyTorch's two biases.
    pub history_input: Linear,
    pub history_hidden: Linear,
    pub state_0: Linear,
    pub state_2: Linear,
    pub action: Linear,
    pub score_0: Linear,
    pub score_2: Linear,
    pub value_0: Linear,
    pub value_2: Linear,
    /// Only a checkpoint whose answers look at the field reads these.
    pub board: Option<Board>,
    /// The effect an answer names as one of sixteen, where it is read so.
    pub effect: Option<Embedding>,
    pub told: Option<Told>,
    /// The answers' reading of the cards and of each other, where they do.
    pub reading: Option<ReadingAnswers>,
}

/// What a checkpoint says of itself.
#[derive(Clone, Debug, Default)]
pub struct About {
    /// The file the trainer saved, e.g. `model-02279.pt`.
    pub checkpoint: String,
    pub step: String,
    pub fingerprint: String,
    pub board_representation: String,
    pub parameters: usize,
    pub reading: Reading,
}

/// A checkpoint ready to answer.
pub struct Model {
    pub about: About,
    pub(crate) weights: Weights,
    /// What was worked out before, by what it was worked out from.
    pub(crate) kept: std::cell::RefCell<super::Kept>,
}

/// The tensors of a safetensors file: a length, a JSON header, then the numbers.
struct File<'a> {
    header: BTreeMap<String, Value>,
    data: &'a [u8],
    read: usize,
}

impl<'a> File<'a> {
    fn open(bytes: &'a [u8]) -> Result<File<'a>> {
        let not_one = || "not a safetensors file".to_owned();
        let length = bytes.get(..8).map(|length| u64::from_le_bytes(length.try_into().unwrap()) as usize).ok_or_else(not_one)?;
        let header = bytes.get(8..8usize.checked_add(length).ok_or_else(not_one)?).ok_or_else(not_one)?;
        let header: BTreeMap<String, Value> = serde_json::from_slice(header).map_err(|_| not_one())?;
        Ok(File { header, data: &bytes[8 + length..], read: 0 })
    }

    fn shape(&self, name: &str) -> Vec<usize> {
        let shape = self.header.get(name).and_then(|entry| entry["shape"].as_array());
        shape.map(|shape| shape.iter().filter_map(|size| size.as_u64().map(|size| size as usize)).collect()).unwrap_or_default()
    }

    /// The bytes of a tensor of numbers of `size` bytes, which the file calls `kind`.
    fn bytes(&mut self, name: &str, shape: &[usize], kind: &str, size: usize) -> Result<&'a [u8]> {
        let entry = self.header.get(name).ok_or_else(|| format!("the checkpoint has no {name}"))?;
        if entry["dtype"] != kind {
            return Err(format!("{name} is not of the type {kind}"));
        }
        let found = self.shape(name);
        if found != shape {
            return Err(format!("{name} is {found:?}, and this network's is {shape:?}"));
        }
        let (start, end) = (entry["data_offsets"][0].as_u64().unwrap_or(u64::MAX) as usize, entry["data_offsets"][1].as_u64().unwrap_or(u64::MAX) as usize);
        let count: usize = shape.iter().product();
        let bytes = self.data.get(start..end).filter(|bytes| bytes.len() == count * size).ok_or_else(|| format!("{name} is cut short"))?;
        self.read += count;
        Ok(bytes)
    }

    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.bytes(name, shape, "F32", 4)?.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect())
    }

    fn norm(&mut self, name: &str, width: usize) -> Result<Norm> {
        Ok(Norm { weight: self.tensor(&format!("{name}.weight"), &[width])?, bias: self.tensor(&format!("{name}.bias"), &[width])? })
    }

    /// A card's identity: its two halves, or a row for each code the file lists.
    fn identity(&mut self, width: usize) -> Result<Identity> {
        const CODES: &str = "card_identity.codes";
        let [count] = self.shape(CODES)[..] else {
            let (low, high) = (width / 2, width - width / 2);
            return Ok(Identity::Halves(self.embedding("card_identity.low", 65536, low)?, self.embedding("card_identity.high", 65536, high)?));
        };
        let codes: Vec<i64> = self.bytes(CODES, &[count], "I64", 8)?.chunks_exact(8).map(|value| i64::from_le_bytes(value.try_into().unwrap())).collect();
        if codes.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(format!("{CODES} is not in order"));
        }
        Ok(Identity::Rows(codes, self.embedding("card_identity.table", count + 1, width)?))
    }

    fn reading_answers(&mut self, layers: usize, card: usize, hidden: usize) -> Result<ReadingAnswers> {
        const WIDTH: usize = 96;
        let layers = (0..layers).map(|layer| {
            let of = |part: &str| format!("reading_answers.layers.{layer}.{part}");
            Ok(ReadingLayer {
                first: self.norm(&of("first"), WIDTH)?,
                asks: self.linear(&of("asks"), WIDTH, WIDTH)?,
                keys: self.linear(&of("keys"), WIDTH, WIDTH)?,
                values: self.linear(&of("values"), WIDTH, WIDTH)?,
                attend_out: self.linear(&of("attend_out"), WIDTH, WIDTH)?,
                second: self.norm(&of("second"), WIDTH)?,
                forward_0: self.linear(&of("forward_layers.0"), WIDTH, 2 * WIDTH)?,
                forward_2: self.linear(&of("forward_layers.2"), 2 * WIDTH, WIDTH)?,
            })
        });
        let layers = layers.collect::<Result<_>>()?;
        Ok(ReadingAnswers {
            answer: self.linear("reading_answers.answer", 2 * hidden, WIDTH)?,
            card: self.linear("reading_answers.card", card, WIDTH)?,
            cards: self.norm("reading_answers.cards", WIDTH)?,
            layers,
            last: self.norm("reading_answers.last", WIDTH)?,
            read: self.linear("reading_answers.read", WIDTH, hidden)?,
        })
    }

    fn embedding(&mut self, name: &'static str, rows: usize, width: usize) -> Result<Embedding> {
        Ok(Embedding { width, name, weight: self.tensor(&format!("{name}.weight"), &[rows, width])? })
    }

    fn linear(&mut self, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
        Ok(Linear { inputs, outputs, weight: Linear::turned(inputs, outputs, self.tensor(&format!("{name}.weight"), &[outputs, inputs])?), bias: Some(self.tensor(&format!("{name}.bias"), &[outputs])?) })
    }

    fn bare(&mut self, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
        Ok(Linear { inputs, outputs, weight: Linear::turned(inputs, outputs, self.tensor(&format!("{name}.weight"), &[outputs, inputs])?), bias: None })
    }
}

impl Model {
    /// Read a `model.safetensors`. The sizes are the network's own: a checkpoint of
    /// another network is refused, with the tensor it differs by.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Model> {
        use ygo_model_input::features::{CATEGORIES, NUMERIC};
        use ygo_model_input::pack::{ACTION_SCALARS, CONTEXT, EFFECTS, FACTS, HISTORY_SCALARS, NOTE_SCALARS, OPTIONS, SCALARS, STATUS, TOLD_SCALARS};
        debug_assert_eq!(CATEGORIES, 8);

        let mut file = File::open(bytes)?;
        let told = |key: &str| file.header.get("__metadata__").and_then(|about| about[key].as_str()).unwrap_or_default().to_owned();
        let mut about = About { checkpoint: told("checkpoint"), step: told("step"), fingerprint: told("fingerprint"), board_representation: told("board_representation"), parameters: 0, reading: Reading::default() };
        let format = told("format_version");
        if !FORMATS.contains(&format.as_str()) {
            return Err(format!("the checkpoint's format is {}, and this build reads the formats {}", if format.is_empty() { "not told" } else { &format }, FORMATS.join(", ")));
        }
        // How it reads its input: what every file of format 15 leaves unsaid, and a later one tells.
        let one_of = |key: &str, usual: &str, other: &str| match told(key).as_str() {
            "" if format == FORMATS[0] => Ok(false),
            found if found == usual => Ok(false),
            found if found == other => Ok(true),
            found => Err(format!("the checkpoint's {key} is \"{found}\", which this build does not know")),
        };
        about.reading = Reading { told: one_of("seat_view", "shown", "full")?, levels: one_of("member_values", "whole", "levels")? };
        let kinds = one_of("effect_index", "number", "kinds")?;
        let layers = match told("answer_layers").as_str() {
            "" if format == FORMATS[0] => 0,
            layers => layers.parse::<usize>().map_err(|_| format!("the checkpoint's answer_layers is \"{layers}\""))?,
        };
        let whole = about.reading.told;
        let tokens = match about.board_representation.as_str() {
            "mean-pool" => false,
            "individual-tokens" => true,
            other => return Err(format!("the checkpoint's board is \"{other}\", which this build does not know")),
        };

        let (embedding, hidden) = (96, 192);
        let card = embedding + 8 + 8 + 12 + 8 + 16 + 24;
        // What is read beside the rest: an effect as one of sixteen, and what a player can tell.
        let effect = if kinds { EFFECT_WIDTH } else { 0 };
        let beside = |width: usize| if whole { width } else { 0 };
        let history = embedding + 16 + 24 + effect + HISTORY_SCALARS;
        let weights = Weights {
            identity: file.identity(embedding)?,
            card_kind: file.embedding("card_kind_embedding", 4, 8)?,
            attribute: file.embedding("attribute_embedding", 16, 8)?,
            race: file.embedding("race_embedding", 64, 12)?,
            level: file.embedding("level_embedding", 16, 8)?,
            setcode: file.embedding("setcode_embedding", 4096, 16)?,
            location: file.embedding("location_embedding", 16, 16)?,
            position: file.embedding("position_embedding", 16, 12)?,
            controller: file.embedding("controller_embedding", 2, 4)?,
            phase: file.embedding("phase_embedding", 16, 12)?,
            decision_kind: file.embedding("decision_kind_embedding", 16, 8)?,
            hint: file.embedding("hint_embedding", 32, 8)?,
            action_kind: file.embedding("action_kind_embedding", 32, 24)?,
            card_numeric_0: file.linear("card_numeric.0", NUMERIC, 32)?,
            card_numeric_2: file.linear("card_numeric.2", 32, 24)?,
            placed_card: file.linear("placed_card_encoder.0", card + 16 + 12 + 4 + STATUS + beside(FACTS), card)?,
            context: file.linear("context_encoder.0", card + beside(EFFECT_WIDTH), 48)?,
            action_member: file.linear("action_member_encoder.0", card + 3, embedding)?,
            history_input: Linear {
                inputs: history,
                outputs: 4 * hidden,
                weight: Linear::turned(history, 4 * hidden, file.tensor("history.weight_ih_l0", &[4 * hidden, history])?),
                bias: Some(file.tensor("history.bias_ih_l0", &[4 * hidden])?),
            },
            history_hidden: Linear {
                inputs: hidden,
                outputs: 4 * hidden,
                weight: Linear::turned(hidden, 4 * hidden, file.tensor("history.weight_hh_l0", &[4 * hidden, hidden])?),
                bias: Some(file.tensor("history.bias_hh_l0", &[4 * hidden])?),
            },
            state_0: file.linear("state.0", card + 12 + 8 + 8 + SCALARS + CONTEXT * 48 + hidden + beside(NOTE_WIDTH + TOLD_SCALARS), hidden)?,
            state_2: file.linear("state.2", hidden, hidden)?,
            action: file.linear("action.0", card + 24 + effect + ACTION_SCALARS + embedding + 1 + beside(OPTION_WIDTH), hidden)?,
            score_0: file.linear("score.0", hidden * 2, hidden)?,
            score_2: file.linear("score.2", hidden, 1)?,
            value_0: file.linear("value.0", hidden, hidden)?,
            value_2: file.linear("value.2", hidden, 1)?,
            board: if tokens {
                Some(Board {
                    query: file.bare("board_query", hidden, hidden)?,
                    key: file.bare("board_key", card, hidden)?,
                    value: file.bare("board_value", card, hidden)?,
                    fusion: file.bare("board_fusion", hidden, hidden)?,
                })
            } else {
                None
            },
            effect: if kinds { Some(file.embedding("effect_embedding", 16, EFFECT_WIDTH)?) } else { None },
            told: if whole {
                Some(Told {
                    effect: file.embedding("told_effect_embedding", EFFECTS, EFFECT_WIDTH)?,
                    option: file.embedding("option_embedding", OPTIONS, OPTION_WIDTH)?,
                    note_kind: file.embedding("note_kind_embedding", 16, NOTE_KIND_WIDTH)?,
                    note: file.linear("note_encoder.0", embedding + NOTE_KIND_WIDTH + 4 + 16 + EFFECT_WIDTH + OPTION_WIDTH + NOTE_SCALARS, NOTE_WIDTH)?,
                    holder: file.bare("holder", card, card)?,
                    held: file.bare("held", card, card)?,
                })
            } else {
                None
            },
            reading: if layers > 0 { Some(file.reading_answers(layers, card, hidden)?) } else { None },
        };
        about.parameters = file.read;
        Ok(Model { about, weights, kept: Default::default() })
    }
}
