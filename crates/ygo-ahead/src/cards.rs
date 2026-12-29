//! The cards and their scripts as a page has them, written where the engine reads them.
//!
//! Beat Claudi-oh bakes its cards into a JSON file and their scripts into one bundle, and hands
//! both over as it has them.  The environment reads a card database and a folder: both are
//! written once, to the files a page's module keeps in memory.

use std::path::Path;

use rusqlite::params;
use serde::Deserialize;

use crate::Result;

const TYPE_LINK: u32 = 0x400_0000;

/// A card of `cards.json`.  One the page only names has a name and little else.
#[derive(Deserialize, Default)]
#[serde(default)]
struct Card {
    code: u32,
    alias: u32,
    setcodes: Vec<u16>,
    #[serde(rename = "type")]
    kind: u32,
    attack: i32,
    defense: i32,
    level: u32,
    lscale: u32,
    rscale: u32,
    race: u64,
    attribute: u32,
    link_marker: u32,
    name: String,
    desc: String,
}

/// Write `cards.json` as the card database the engine and the network's input are read from.
pub fn database(json: &[u8], path: &Path) -> Result<()> {
    let cards: Vec<Card> = serde_json::from_slice(json).map_err(|e| format!("the cards: {e}"))?;
    let write = || -> rusqlite::Result<()> {
        let mut database = rusqlite::Connection::open(path)?;
        database.execute_batch(
            "PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF;
             CREATE TABLE datas (id INTEGER PRIMARY KEY, alias, setcode, type, atk, def, level, race, attribute);
             CREATE TABLE texts (id INTEGER PRIMARY KEY, name, desc);",
        )?;
        let all = database.transaction()?;
        {
            let mut data = all.prepare("INSERT OR REPLACE INTO datas VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)")?;
            let mut text = all.prepare("INSERT OR REPLACE INTO texts VALUES (?, ?, ?)")?;
            for card in &cards {
                let setcode = card.setcodes.iter().take(4).enumerate().fold(0u64, |packed, (slot, set)| packed | u64::from(*set) << (16 * slot));
                let level = card.level & 0xff | card.rscale << 16 | card.lscale << 24;
                let defense = if card.kind & TYPE_LINK != 0 { card.link_marker as i32 } else { card.defense };
                data.execute(params![card.code, card.alias, setcode as i64, card.kind, card.attack, defense, level, card.race as i64, card.attribute])?;
                text.execute(params![card.code, card.name, card.desc])?;
            }
        }
        all.commit()
    };
    write().map_err(|e| format!("{}: {e}", path.display()))
}

/// Write the scripts of `scripts.bin` into a folder: of each file its name's length (two bytes),
/// its own (four), its name and its text.
pub fn scripts(mut bundle: &[u8], folder: &Path) -> Result<()> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut take = |length: usize| {
        let (taken, rest) = bundle.split_at_checked(length)?;
        bundle = rest;
        Some(taken)
    };
    while let Some(head) = take(6) {
        let name = u16::from_le_bytes([head[0], head[1]]) as usize;
        let length = u32::from_le_bytes([head[2], head[3], head[4], head[5]]) as usize;
        let (Some(name), Some(text)) = (take(name), take(length)) else { return Err("the scripts are cut short".into()) };
        let name = std::str::from_utf8(name).ok().filter(|name| !name.contains(['/', '\\'])).ok_or("a script's name is not a file's")?;
        std::fs::write(folder.join(name), text).map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}
