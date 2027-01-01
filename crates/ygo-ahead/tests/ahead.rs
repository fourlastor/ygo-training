//! The look-ahead over whole duels of the network against itself (`tests/games.json`), at the
//! questions a page puts to it.  They need a release's weights: the file `AHEAD_WEIGHTS` names, or
//! `gen-3-preview-2.safetensors` where `tools/model_release.py` leaves it; without them nothing is
//! tested, and it says so.  A network shown all a player can tell plays the same duels from its
//! own seats.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{json, Value};
use ygo_ahead::{Ahead, Table};
use ygo_env::board::End;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn weights() -> Option<&'static [u8]> {
    static WEIGHTS: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    WEIGHTS
        .get_or_init(|| {
            let path = std::env::var_os("AHEAD_WEIGHTS").map_or_else(|| root().join("release/gen-3-preview-2/gen-3-preview-2.safetensors"), PathBuf::from);
            let read = std::fs::read(&path).ok();
            if read.is_none() {
                eprintln!("nothing is tested: no weights at {}", path.display());
            }
            read
        })
        .as_deref()
}

fn opened(cheats: bool) -> Option<Ahead> {
    let policies = root().join("native/ygo-policies/vendor");
    Some(Ahead::open(&policies.join("BabelCdb/cards.cdb"), &policies.join("CardScripts"), weights()?, cheats).unwrap())
}

fn games() -> Vec<Value> {
    serde_json::from_str(include_str!("games.json")).unwrap()
}

/// The duel after its first `answers` answers.
fn cut(game: &Value, answers: usize) -> Value {
    let mut game = game.clone();
    game["responses"].as_array_mut().unwrap().truncate(answers);
    game
}

/// Every question of a game: the answers before it, and the seat that gave the next.
fn questions(game: &Value) -> Vec<(usize, u8)> {
    game["responses"].as_array().unwrap().iter().enumerate().map(|(at, answer)| (at, answer[0].as_u64().unwrap() as u8)).collect()
}

/// How each play turns out, to the last bit, and how the turn it begins in ends.
fn plays(table: &mut Table, answers: &[usize], worlds: u32) -> Vec<Option<(u32, End)>> {
    answers.iter().flat_map(|answer| (0..worlds).map(move |world| (*answer, world))).map(|(answer, world)| {
        let value = table.play(answer, world).unwrap()?;
        Some((value.to_bits(), table.ended().expect("the turn has ended before it is told how a play stands")))
    }).collect()
}

/// A duel taken up question after question stands where one taken up afresh does, and is played on
/// from as it is.
#[test]
fn a_duel_goes_on_from_the_question_before() {
    let Some(ahead) = opened(false) else { return };
    let (mut asked, mut searched) = (0, 0);
    for game in games() {
        let mut table = ahead.table(&game);
        for (at, seat) in questions(&game).into_iter().filter(|(_, seat)| *seat == 1) {
            let record = cut(&game, at);
            assert!(table.is_of(&record));
            let told = table.to(&record, seat).unwrap().cloned();
            let mut afresh = ahead.table(&record);
            assert_eq!(told.as_ref(), afresh.to(&record, seat).unwrap(), "after {at} answers");
            asked += 1;
            let Some(about) = told.filter(|about| about.answers.len() > 1) else { continue };
            assert_eq!(about.first, about.answers[0]);
            searched += 1;
            if searched % 5 == 0 {
                assert_eq!(plays(&mut table, &about.answers, 2), plays(&mut afresh, &about.answers, 2), "after {at} answers");
            }
        }
    }
    println!("{asked} questions, {searched} to look ahead from");
    assert!(searched > 60);
}

/// Nothing looked ahead at tells the true hidden cards from others: with another hand and other Set
/// cards dealt to the other player, and both Decks in another order, every play turns out the same.
#[test]
fn the_hidden_cards_are_not_known() {
    let Some(ahead) = opened(false) else { return };
    let (mut compared, mut picks, mut nothing) = (0, 0, 0);
    for game in games() {
        let mut table = ahead.table(&game);
        for (at, seat) in questions(&game) {
            let Some(about) = table.to(&cut(&game, at), seat).unwrap().cloned() else { continue };
            if about.answers.len() < 2 {
                continue;
            }
            picks += usize::from(about.kind == 7);
            // More than the likeliest: doing nothing was none of them, and is played on too.
            nothing += usize::from(about.answers.len() > ygo_ahead::ANSWERS);
            let truth = plays(&mut table, &about.answers, 2);
            assert!(truth.iter().all(Option::is_some), "a world was not dealt after {at} answers");
            for other in 0..2 {
                table.redeal(other).unwrap();
                assert_eq!(truth, plays(&mut table, &about.answers, 2), "after {at} answers, other cards {other}");
                compared += truth.len();
            }
        }
    }
    println!("{compared} plays compared, {picks} picks of a card among the questions, {nothing} where nothing was done too");
    assert!(compared > 1_000 && picks > 10 && nothing > 0, "{compared}, {picks}, {nothing}");
}

/// The network plays whole duels by its responses alone, at both seats: the engine takes every one,
/// whatever it asks, to the duel's end, and the same question is given the same response afresh.
#[test]
fn a_duel_is_played_by_its_responses() {
    let Some(ahead) = opened(false) else { return };
    let (mut given, mut decided) = (0, 0);
    for game in games() {
        let mut record = cut(&game, 0);
        let mut table = ahead.table(&record);
        loop {
            let after = record["responses"].as_array().unwrap().len();
            // The seat that is asked answers; the other is asked nothing.
            let told = [0, 1].map(|seat| table.respond(&record, seat, None));
            let (seat, response) = match told {
                [Ok(response), Err(_)] => (0, response),
                [Err(_), Ok(response)] => (1, response),
                [Err(one), Err(other)] => {
                    assert!(one.contains("the duel is over") && one == other, "after {after} answers: {one}, {other}");
                    break;
                }
                both => panic!("after {after} answers both seats are asked: {both:?}"),
            };
            assert_eq!(response.after, after);
            if after % 23 == 0 {
                assert_eq!(response, ahead.table(&record).respond(&record, seat, None).unwrap(), "after {after} answers");
            }
            given += 1;
            decided += usize::from(response.about.is_some());
            record["responses"].as_array_mut().unwrap().push(json!([seat, response.response]));
        }
        assert!(record["responses"].as_array().unwrap().len() > 60, "a duel of {} answers", record["responses"]);
    }
    println!("{given} responses, {decided} to a decision");
}

/// The answer it looked ahead to is the one given, where another than the network's own.
#[test]
fn a_response_is_of_the_answer_taken() {
    let Some(ahead) = opened(false) else { return };
    let game = &games()[0];
    let mut table = ahead.table(game);
    let mut others = 0;
    for (at, seat) in questions(game).into_iter().filter(|(at, _)| at % 7 == 0) {
        let record = cut(game, at);
        let Some(about) = table.to(&record, seat).unwrap().cloned().filter(|about| about.answers.len() > 1) else { continue };
        let of = |table: &mut Table, choice| table.respond(&record, seat, choice).unwrap();
        let own = of(&mut table, None);
        assert_eq!(own, of(&mut table, Some(about.first)));
        assert_eq!(own.about.as_ref(), Some(&about));
        assert_ne!(own.response, of(&mut table, Some(about.answers[1])).response, "after {at} answers");
        others += 1;
    }
    assert!(others > 5, "{others}");
}

/// Where it cheats, it does: with other hidden cards some plays turn out otherwise, and the same
/// ones turn out the same.
#[test]
fn a_cheat_knows_the_hidden_cards() {
    let Some(ahead) = opened(true) else { return };
    let (mut compared, mut other_wise) = (0, 0);
    for game in games() {
        let mut table = ahead.table(&game);
        for (at, seat) in questions(&game).into_iter().step_by(4) {
            let Some(about) = table.to(&cut(&game, at), seat).unwrap().cloned().filter(|about| about.answers.len() > 1) else { continue };
            let truth = plays(&mut table, &about.answers, 2);
            assert_eq!(truth, plays(&mut table, &about.answers, 2), "after {at} answers");
            if table.redeal(0).is_ok() {
                let others = plays(&mut table, &about.answers, 2);
                compared += truth.len();
                other_wise += truth.iter().zip(&others).filter(|(one, other)| one != other).count();
            }
        }
    }
    println!("{other_wise} of {compared} plays turn out otherwise");
    assert!(other_wise * 4 > compared);
}

/// Where it cheats the other player's answers are drawn, so that worlds differ which chance alone
/// would leave alike; at first choices far fewer do.
#[test]
fn a_cheat_does_not_count_on_one_reply() {
    let (Some(varied), Some(foretold)) = (opened(true), opened(true).map(|ahead| ahead.varied(false))) else { return };
    let (mut asked, mut told_apart) = (0, [0, 0]);
    for game in games() {
        let mut tables = [varied.table(&game), foretold.table(&game)];
        for (at, seat) in questions(&game).into_iter().step_by(4) {
            let record = cut(&game, at);
            for (table, apart) in tables.iter_mut().zip(&mut told_apart) {
                let Some(about) = table.to(&record, seat).unwrap().cloned().filter(|about| about.answers.len() > 1) else { continue };
                let worlds: Vec<_> = (0..4).map(|world| table.play(about.first, world).unwrap()).collect();
                *apart += usize::from(worlds.iter().any(|value| *value != worlds[0]));
                asked += 1;
            }
        }
    }
    println!("worlds told apart at {told_apart:?} of {} decisions", asked / 2);
    assert!(told_apart[0] > told_apart[1] * 5 / 4 && told_apart[0] * 5 > asked);
}

/// Another duel's record, one cut short of another answer, and one that is not the seat's to
/// answer are told apart.
#[test]
fn a_record_is_held_to_its_duel() {
    let Some(ahead) = opened(false) else { return };
    let games = games();
    let mut table = ahead.table(&games[0]);
    let asked = |(at, seat): &(usize, u8)| table.to(&cut(&games[0], *at), *seat).unwrap().is_some();
    let (at, seat) = questions(&games[0]).into_iter().skip(40).find(asked).unwrap();
    assert!(!table.is_of(&games[1]));
    assert!(!table.is_of(&cut(&games[0], at - 1)));
    assert!(table.is_of(&games[0]));
    assert_eq!(table.to(&cut(&games[0], at), 1 - seat).unwrap(), None);
    assert!(table.play(0, 0).is_err());
    let mut wrong = cut(&games[0], at);
    // Bytes the engine does not take, and an answer by the seat that was not asked.
    wrong["responses"][at - 1][1] = json!("ff");
    assert!(ahead.table(&wrong).to(&wrong, seat).is_err());
    let mut wrong = cut(&games[0], at);
    let other = 1 - wrong["responses"][at - 1][0].as_u64().unwrap();
    wrong["responses"][at - 1][0] = json!(other);
    assert!(ahead.table(&wrong).to(&wrong, seat).is_err());
}

/// A saved game of the page's is read as the record it holds, its seed to the last digit.
#[test]
fn a_saved_game_is_its_duel() {
    let game = &games()[0];
    let mut duel = json!({"human": 0, "started_at": 1});
    for field in ["seed", "decks", "responses"] {
        duel[field] = game[field].clone();
    }
    duel["seed"][0] = json!(18_039_217_884_833_773_144u64);
    let read = ygo_ahead::record(&json!({"alone": true, "duel": duel}).to_string()).unwrap();
    assert_eq!(read["seed"], duel["seed"]);
    for field in ["flags", "start_lp", "start_hand", "draw_count", "decks", "responses"] {
        assert_eq!(read[field], game[field], "{field}");
    }
    assert_eq!(&ygo_ahead::record(&game.to_string()).unwrap(), game);
    assert!(ygo_ahead::record(&json!({"rules": "goat", "duel": duel}).to_string()).is_err());
}
