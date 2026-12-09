//! The engine's own reading of what each card's initial_effect registers on it
//! (`Core::effect_profiles`): the check of the card records' declarations
//! (`tools/card_records.py engine`). A code a line on stdin, a JSON line a card
//! on stdout, from the policies' database and scripts.

use std::io::{self, BufRead, Write};
use std::path::Path;

use ygo_policies_duel::Core;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies");
    let core = Core::open(
        None,
        &root.join("vendor/BabelCdb/cards.cdb"),
        &root.join("vendor/CardScripts"),
    )?;
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let Ok(code) = line.trim().parse::<u32>() else {
            continue;
        };
        let value = match core.effect_profiles(&[code]) {
            Ok(profiles) => {
                serde_json::json!({"code": code, "effects": profiles[code.to_string()]})
            }
            Err(e) => serde_json::json!({"code": code, "error": e}),
        };
        writeln!(out, "{value}")?;
    }
    Ok(())
}
