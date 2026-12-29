//! A checkpoint's weights, from the `model.safetensors` the trainer exports.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Board, Result};

/// The checkpoint format this forward pass was written for.
pub const FORMAT_VERSION: &str = "15";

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

pub(crate) struct Weights {
    pub identity_low: Embedding,
    pub identity_high: Embedding,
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

    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let entry = self.header.get(name).ok_or_else(|| format!("the checkpoint has no {name}"))?;
        if entry["dtype"] != "F32" {
            return Err(format!("{name} is not 32-bit floats"));
        }
        let found: Vec<usize> = entry["shape"].as_array().map(|shape| shape.iter().filter_map(|size| size.as_u64().map(|size| size as usize)).collect()).unwrap_or_default();
        if found != shape {
            return Err(format!("{name} is {found:?}, and this network's is {shape:?}"));
        }
        let (start, end) = (entry["data_offsets"][0].as_u64().unwrap_or(u64::MAX) as usize, entry["data_offsets"][1].as_u64().unwrap_or(u64::MAX) as usize);
        let count: usize = shape.iter().product();
        let bytes = self.data.get(start..end).filter(|bytes| bytes.len() == count * 4).ok_or_else(|| format!("{name} is cut short"))?;
        self.read += count;
        Ok(bytes.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect())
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
        use ygo_model_input::pack::{ACTION_SCALARS, CONTEXT, HISTORY_SCALARS, SCALARS, STATUS};
        debug_assert_eq!(CATEGORIES, 8);

        let mut file = File::open(bytes)?;
        let told = |key: &str| file.header.get("__metadata__").and_then(|about| about[key].as_str()).unwrap_or_default().to_owned();
        let mut about = About { checkpoint: told("checkpoint"), step: told("step"), fingerprint: told("fingerprint"), board_representation: told("board_representation"), parameters: 0 };
        let format = told("format_version");
        if format != FORMAT_VERSION {
            return Err(format!("the checkpoint's format is {}, and this build reads format {FORMAT_VERSION}", if format.is_empty() { "not told" } else { &format }));
        }
        let tokens = match about.board_representation.as_str() {
            "mean-pool" => false,
            "individual-tokens" => true,
            other => return Err(format!("the checkpoint's board is \"{other}\", which this build does not know")),
        };

        let (embedding, hidden) = (96, 192);
        let card = embedding + 8 + 8 + 12 + 8 + 16 + 24;
        let history = embedding + 16 + 24 + HISTORY_SCALARS;
        let weights = Weights {
            identity_low: file.embedding("card_identity.low", 65536, embedding / 2)?,
            identity_high: file.embedding("card_identity.high", 65536, embedding - embedding / 2)?,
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
            placed_card: file.linear("placed_card_encoder.0", card + 16 + 12 + 4 + STATUS, card)?,
            context: file.linear("context_encoder.0", card, 48)?,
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
            state_0: file.linear("state.0", card + 12 + 8 + 8 + SCALARS + CONTEXT * 48 + hidden, hidden)?,
            state_2: file.linear("state.2", hidden, hidden)?,
            action: file.linear("action.0", card + 24 + ACTION_SCALARS + embedding + 1, hidden)?,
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
        };
        about.parameters = file.read;
        Ok(Model { about, weights, kept: Default::default() })
    }
}
