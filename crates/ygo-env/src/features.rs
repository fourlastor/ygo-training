//! Printed card data as the policy reads it.
//!
//! The arithmetic is shared with whatever else seats a checkpoint and lives
//! in `native/ygo-model-input` (`input/src/features.rs`); what is here reads
//! the card database the trainer's duels are played with.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub use ygo_model_input::features::*;

use crate::Result;

/// Every card of the databases: of a code in more than one, the first's.
/// A card printed again under another passcode is read as the card it
/// prints, as [`Features::with_printings`] tells one.
pub fn open(databases: &[PathBuf]) -> Result<Features> {
    let mut rows = Vec::new();
    let mut words = Vec::new();
    let mut seen = HashSet::new();
    for database in databases {
        for (row, said) in read(database)? {
            if seen.insert(row[0]) {
                rows.push(row);
                words.push(said);
            }
        }
    }
    Ok(Features::from_rows(rows).with_printings(words))
}

/// Each card's row of the `datas` table and its words.
fn read(database: &Path) -> Result<Vec<([i64; 8], Words)>> {
    let failed = |e: rusqlite::Error| format!("{}: {e}", database.display());
    let db = rusqlite::Connection::open_with_flags(
        database,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(failed)?;
    let mut statement = db
        .prepare(
            "SELECT d.id, d.type, d.atk, d.def, d.level, d.race, d.attribute, d.setcode, d.alias, t.name, t.desc \
             FROM datas d LEFT JOIN texts t ON t.id = d.id",
        )
        .map_err(failed)?;
    let cards = statement
        .query_map([], |entry| {
            let mut row = [0i64; 8];
            for (index, value) in row.iter_mut().enumerate() {
                *value = entry.get(index)?;
            }
            let words = Words {
                code: row[0],
                alias: entry.get(8)?,
                name: entry.get::<_, Option<String>>(9)?.unwrap_or_default(),
                text: entry.get::<_, Option<String>>(10)?.unwrap_or_default(),
            };
            Ok((row, words))
        })
        .map_err(failed)?;
    cards.collect::<std::result::Result<Vec<_>, _>>().map_err(failed)
}
