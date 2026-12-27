//! The pilot that cheats, for training and its measures only
//! (experiments/2026-12-27-a-pilot-that-cheats.md): counted, it plays as its
//! deck's own pilot; cheating, it plays otherwise and the other seat is shown
//! no more than it always is; and no seat but a pilot's cheats.

use std::path::PathBuf;

use serde_json::json;
use ygo_env::{Environment, Over, Setup};

fn environment() -> Environment {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies");
    Environment::open(&root.join("vendor/BabelCdb/cards.cdb"), &root.join("vendor/CardScripts"), &root.join("decks"))
        .unwrap()
}

fn setup(seed: u64, first: serde_json::Value) -> Setup {
    let setup = json!({"seed": seed, "decks": ["blackwing", "blackwing"], "seats": [first, {"control": "pilot"}]});
    serde_json::from_value(setup).unwrap()
}

fn played(environment: &Environment, seed: u64, first: serde_json::Value) -> Over {
    let mut episode = environment.start(&setup(seed, first)).unwrap();
    loop {
        if let Some(over) = episode.advance().unwrap().over {
            return over;
        }
    }
}

#[test]
fn a_counted_pilot_plays_as_its_own_and_a_cheating_one_does_not() {
    let environment = environment();
    let (mut laid, mut other) = (0, 0);
    for seed in 700..724 {
        let fair = played(&environment, seed, json!({"control": "pilot"}));
        let counted = played(&environment, seed, json!({"control": "pilot", "cheat": {}}));
        assert_eq!(fair.digest, counted.digest, "counting changed duel {seed}");
        assert!(fair.baited[0].is_none() && counted.baited[1].is_none());
        let baited = counted.baited[0].expect("a counted seat's baits");
        for of in [baited.weak_attacks, baited.strong_attacks, baited.weak_summons, baited.strong_summons, baited.lesser_sets, baited.good_sets, baited.tricks] {
            assert!(of.taken <= of.offered, "more taken than laid: {of:?}");
            laid += of.offered;
        }
        assert_eq!(baited.unseen, 0, "hidden cards the cheat did not see in duel {seed}");
        let cheats = json!({"control": "pilot", "cheat": {"sight": true, "aims": true, "holds": 1, "spares": true, "baits": 7}});
        let cheating = played(&environment, seed, cheats.clone());
        assert_eq!(cheating.digest, played(&environment, seed, cheats).digest, "a cheating duel plays again as it did");
        other += u32::from(cheating.digest != fair.digest);
        assert!(cheating.failure.is_none());
    }
    assert!(laid > 24, "{laid} situations counted in 24 duels");
    assert!(other > 0, "no duel of 24 was played otherwise by a cheat");
}

#[test]
fn only_a_pilots_seat_cheats() {
    let environment = environment();
    let caller = json!({"control": "caller", "cheat": {"sight": true}});
    let refused = environment.start(&setup(1, caller)).err().expect("a caller's seat that cheats is refused");
    assert!(refused.contains("only a pilot's seat"), "{refused}");
}

#[test]
fn a_draw_is_made_what_is_needed_and_no_record_is_kept_of_it() {
    let environment = environment();
    let cheats = json!({"control": "pilot", "cheat": {"swap": 1.0}});
    let setup = |seed: u64, keep: bool| -> Setup {
        let setup = json!({"seed": seed, "decks": ["blackwing", "blackwing"], "keep_record": keep, "seats": [cheats, {"control": "caller"}]});
        serde_json::from_value(setup).unwrap()
    };
    let mut dealt = 0;
    for seed in 800..824 {
        let mut episode = environment.start(&setup(seed, false)).unwrap();
        let mut asked = 0;
        let over = loop {
            let event = episode.advance().unwrap();
            if let Some(over) = event.over {
                break over;
            }
            // Any answers do, so long as the seat commits cards now and then.
            let choices = event.decision.expect("a decision or an end").choices.len();
            asked += 1;
            episode.choose(asked * 7 % choices).unwrap();
        };
        assert!(over.failure.is_none(), "{:?}", over.failure);
        dealt += over.baited[0].expect("a cheating seat's counts").dealt;
    }
    assert!(dealt > 0, "no draw of 24 duels was made what was needed");
    let refused = environment.start(&setup(1, true)).err().expect("a record of such a duel is refused");
    assert!(refused.contains("does not play again"), "{refused}");
}
