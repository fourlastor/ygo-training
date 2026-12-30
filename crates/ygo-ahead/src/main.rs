//! The look-ahead for a page: a C interface over [`ygo_ahead`], one a worker.
//!
//! Bytes go in through memory the page gets from `malloc`.  Every function that answers with
//! text returns its length and leaves it at [`ahead_result`] until the next call: JSON, with
//! `error` where it failed.

use std::cell::RefCell;
use std::path::Path;

use serde::Deserialize;
use serde_json::json;
use ygo_ahead::{cards, Ahead, Result, Table};
use ygo_env::board::End;

#[derive(Default)]
struct State {
    /// Opened once, for as long as the page is.
    ahead: Option<&'static Ahead>,
    table: Option<Table<'static>>,
    result: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

fn answer(state: &mut State, told: Result<serde_json::Value>) -> usize {
    state.result = told.unwrap_or_else(|error| json!({ "error": error })).to_string().into_bytes();
    state.result.len()
}

/// # Safety
/// `pointer` must be readable for `length` bytes.
unsafe fn bytes<'a>(pointer: *const u8, length: usize) -> &'a [u8] {
    if length == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(pointer, length)
    }
}

/// What `ask` is told at the table of the duel of `record`: the last one's, where it goes on from it.
fn at_table(record: &[u8], ask: impl FnOnce(&mut Table<'static>, &serde_json::Value) -> Result<serde_json::Value>) -> usize {
    STATE.with(|state| {
        let state = &mut *state.borrow_mut();
        let table = state.table.take();
        let told = (|| {
            let ahead = state.ahead.ok_or("nothing is opened")?;
            let record = ygo_ahead::record(std::str::from_utf8(record).map_err(|e| format!("the record: {e}"))?)?;
            let mut table = table.filter(|table| table.is_of(&record)).unwrap_or_else(|| ahead.table(&record));
            let told = ask(&mut table, &record)?;
            // One that failed is not kept: the next call takes its duel up anew.
            state.table = Some(table);
            Ok(told)
        })();
        answer(state, told)
    })
}

/// Where the last answer is.
#[no_mangle]
pub extern "C" fn ahead_result() -> *const u8 {
    STATE.with(|state| state.borrow().result.as_ptr())
}

/// Open the page's `cards.json` and `scripts.bin` and a release's `.safetensors`: `told`, whether
/// its network is shown all a player can tell, as a duel is then played at its seats.  It looks
/// ahead fairly where `cheats` is 0, and from the true hidden cards otherwise.
///
/// # Safety
/// Each pointer must be readable for its length.
#[no_mangle]
pub unsafe extern "C" fn ahead_open(
    cards_at: *const u8,
    cards_length: usize,
    scripts_at: *const u8,
    scripts_length: usize,
    weights_at: *const u8,
    weights_length: usize,
    cheats: u32,
) -> usize {
    let (database, folder) = (Path::new("/ahead-cards.cdb"), Path::new("/ahead-scripts"));
    let opened = cards::database(bytes(cards_at, cards_length), database)
        .and_then(|()| cards::scripts(bytes(scripts_at, scripts_length), folder))
        .and_then(|()| Ahead::open(database, folder, bytes(weights_at, weights_length), cheats != 0));
    // What was read is in the engine now: the files' own memory goes back.
    let _ = (std::fs::remove_file(database), std::fs::remove_dir_all(folder));
    STATE.with(|state| {
        let state = &mut *state.borrow_mut();
        let told = opened.map(|ahead| {
            state.table = None;
            let told = ahead.about().reading.told;
            state.ahead = Some(Box::leak(Box::new(ahead)));
            json!({ "told": told })
        });
        answer(state, told)
    })
}

/// Take up the duel of `record` (JSON, as [`ygo_ahead::record`] reads it) where its answers end: what [`ygo_ahead::About`] tells of
/// the decision of `seat` there, or `null` where it has none.  The duel taken up last goes on from
/// where it was.
///
/// # Safety
/// `record` must be readable for `length` bytes.
#[no_mangle]
pub unsafe extern "C" fn ahead_position(record: *const u8, length: usize, seat: u32) -> usize {
    at_table(bytes(record, length), |table, record| serde_json::to_value(table.to(record, seat as u8)?).map_err(|e| e.to_string()))
}

/// How the seat stands after `choice` in the world `world`, from -1 to 1: not a number where the
/// world cannot be played, 2 where there is no duel.
#[no_mangle]
pub extern "C" fn ahead_play(choice: u32, world: u32) -> f64 {
    STATE.with(|state| match &mut state.borrow_mut().table {
        None => 2.0,
        Some(table) => table.play(choice as usize, world).ok().flatten().map_or(f64::NAN, f64::from),
    })
}

/// How the turn ended that the last play began in ([`Table::ended`]), or `null`.
#[no_mangle]
pub extern "C" fn ahead_ended() -> usize {
    STATE.with(|state| {
        let state = &mut *state.borrow_mut();
        let told = state.table.as_ref().and_then(Table::ended);
        answer(state, serde_json::to_value(told).map_err(|e| e.to_string()))
    })
}

/// How the turn's ends stand to others for a seat: `{ seat, ends, to }`, each of `ends` beside the
/// one of `to` in its place.  A list of `same`, `better`, `worse` and `apart`, `null` where either
/// is.
///
/// # Safety
/// `asked` must be readable for `length` bytes.
#[no_mangle]
pub unsafe extern "C" fn ahead_stands(asked: *const u8, length: usize) -> usize {
    #[derive(Deserialize)]
    struct Asked {
        seat: u8,
        ends: Vec<Option<End>>,
        to: Vec<Option<End>>,
    }
    let told = serde_json::from_slice::<Asked>(bytes(asked, length)).map_err(|e| format!("the turn's ends: {e}")).and_then(|asked| {
        let stands = asked.ends.iter().zip(&asked.to).map(|(end, to)| Some(end.as_ref()?.stands(to.as_ref()?, asked.seat)));
        serde_json::to_value(stands.collect::<Vec<_>>()).map_err(|e| e.to_string())
    });
    STATE.with(|state| answer(&mut state.borrow_mut(), told))
}

/// What `seat` answers the engine where the answers of `record` end, as [`ygo_ahead::Response`]
/// has it: `choice` of the decision there, or what the network answers by itself below 0.  Every
/// question of that seat has one.
///
/// # Safety
/// `record` must be readable for `length` bytes.
#[no_mangle]
pub unsafe extern "C" fn ahead_respond(record: *const u8, length: usize, seat: u32, choice: i32) -> usize {
    at_table(bytes(record, length), |table, record| {
        serde_json::to_value(table.respond(record, seat as u8, usize::try_from(choice).ok())?).map_err(|e| e.to_string())
    })
}

/// Give the duel other hidden cards for its plays ([`Table::redeal`]): `{}`.  For a test that nothing
/// looked ahead at tells them from the true ones.
#[no_mangle]
pub extern "C" fn ahead_redeal(world: u32) -> usize {
    STATE.with(|state| {
        let state = &mut *state.borrow_mut();
        let told = state.table.as_mut().ok_or("there is no duel".to_owned()).and_then(|table| table.redeal(world));
        answer(state, told.map(|()| json!({})))
    })
}

/// Let the duel go.
#[no_mangle]
pub extern "C" fn ahead_leave() {
    STATE.with(|state| state.borrow_mut().table = None);
}

fn main() {}
