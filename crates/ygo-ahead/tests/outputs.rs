//! The forward pass against the trainer's own network: a release's `outputs.json`, what that
//! answered to the decisions of `ygo-model-input`'s vectors.  Needs the files of a release, or of
//! `tools/export_checkpoint.py`, in the folder `AHEAD_RELEASE` names or where
//! `tools/model_release.py` leaves gen-3-preview-2's; without them nothing is tested, and it says
//! so.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use ygo_ahead::model::Model;
use ygo_model_input::features::Features;
use ygo_model_input::pack::pack;
use ygo_model_input::view::View;

#[derive(Deserialize)]
struct Decision {
    view: View,
}

#[derive(Deserialize)]
struct Vectors {
    cards: Vec<[i64; 8]>,
    decisions: Vec<Decision>,
}

#[derive(Deserialize)]
struct Answer {
    logits: Vec<f32>,
    first_choice: usize,
    margin: f64,
    value: f32,
}

#[derive(Deserialize)]
struct Outputs {
    decisions: Vec<Answer>,
}

fn ending(folder: &Path, end: &str) -> Option<Vec<u8>> {
    let found = std::fs::read_dir(folder).ok()?.filter_map(|entry| Some(entry.ok()?.path())).find(|path| path.to_string_lossy().ends_with(end))?;
    std::fs::read(found).ok()
}

#[test]
fn the_network_answers_as_the_trainers_does() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let release = std::env::var_os("AHEAD_RELEASE").map_or_else(|| root.join("release/gen-3-preview-2"), PathBuf::from);
    let (Some(weights), Some(outputs)) = (ending(&release, ".safetensors"), ending(&release, "outputs.json")) else {
        eprintln!("nothing is tested: no release at {}", release.display());
        return;
    };
    let model = Model::from_safetensors(&weights).unwrap();
    // The decisions are shown as the network's seat is.
    let shown = if model.about.reading.told { "told.json" } else { "decisions.json" };
    let vectors = std::fs::read(root.join("native/ygo-model-input/input/vectors").join(shown)).unwrap();
    let vectors: Vectors = serde_json::from_slice(&vectors).unwrap();
    let outputs: Outputs = serde_json::from_slice(&outputs).unwrap();
    let features = Features::from_rows(vectors.cards.iter().copied());
    assert_eq!(vectors.decisions.len(), outputs.decisions.len());
    let mut furthest = 0.0f32;
    // Twice: the second time what it kept of the first is what it answers from.
    for pass in 0..2 {
        for (index, (decision, told)) in vectors.decisions.iter().zip(&outputs.decisions).enumerate() {
            let ours = model.forward(&pack(&decision.view, &features).unwrap()).unwrap();
            assert_eq!(ours.logits.len(), told.logits.len(), "decision {index}, pass {pass}");
            for (mine, theirs) in ours.logits.iter().zip(&told.logits) {
                furthest = furthest.max((mine - theirs).abs());
            }
            assert!((ours.value - told.value).abs() < 1e-4, "decision {index}: value {}, told {}", ours.value, told.value);
            if told.margin > 1e-3 {
                assert_eq!(ours.first_choice(), told.first_choice, "decision {index}, pass {pass}");
            }
        }
    }
    println!("{:?}: {} decisions, the furthest score {furthest:e} away", model.about.reading, outputs.decisions.len());
    assert!(furthest < 1e-3);
}
