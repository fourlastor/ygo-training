//! The card database's printings, read as the cards they print, and the
//! duels of the pool read as they were (`Features::with_printings`): no
//! card a list of the pool plays, none a card of it may name, no token and
//! nothing its pilots' duels show is read as another.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ygo_env::features::{self, Features, LEARNED_PRINTINGS};
use ygo_env::{Control, Environment, Options, SeatSetup, Setup, View};
use ygo_policies_duel::Deck;
use ygo_policies_ocgcore::announce;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/ygo-policies")
}

fn database() -> PathBuf {
    root().join("vendor/BabelCdb/cards.cdb")
}

fn features() -> Features {
    features::open(&[database()]).unwrap()
}

fn query(sql: &str) -> Vec<(u32, u32, String, String)> {
    let db = rusqlite::Connection::open_with_flags(database(), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let mut statement = db.prepare(sql).unwrap();
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                row.get::<_, Option<String>>(3)?.unwrap_or_default(),
            ))
        })
        .unwrap();
    rows.collect::<Result<_, _>>().unwrap()
}

#[test]
fn a_printing_is_read_as_the_card_it_prints() {
    let features = features();
    for (code, card) in [
        (83011278, 83011277), // an artwork of Mystic Tomato
        (18144507, 18144506), // of Harpie's Feather Duster, which lists from outside the pool name
        (70095155, 70095154), // of Cyber Dragon, its row without the card's set code, in Side Decks of the pool
        (36996508, 46986414), // Dark Magician, printed again ten million codes away
    ] {
        assert_eq!(features.read_as(code), card, "{code}");
    }
}

#[test]
fn a_card_of_its_own_is_read_as_itself() {
    let features = features();
    for code in [
        295517,   // A Legendary Ocean, named Umi
        91932350, // Harpie Lady 1, named Harpie Lady
        27927359, // Harpie Lady 2
        54415063, // Harpie Lady 3
        80316585, // Cyber Harpie Lady
        10000100, // a Black Luster Soldier, a Normal Monster where the other is a Ritual Monster
        9995767,  // TBR - Imperial Custom, two codes from Imperial Custom
    ] {
        assert_eq!(features.read_as(code), code, "{code}");
    }
}

/// The Main and Extra Deck cards of the lists in `folder`.
fn listed(folder: &Path, codes: &mut BTreeSet<u32>) {
    let mut lists = 0;
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "ydk") {
            let deck = Deck::load(&path).unwrap();
            codes.extend(deck.main.iter().chain(&deck.extra));
            lists += 1;
        }
    }
    assert!(lists > 0, "{}", folder.display());
}

#[test]
fn nothing_the_pool_plays_or_names_is_read_as_another() {
    let features = features();
    let trainer = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut played = BTreeSet::new();
    listed(&root().join("decks"), &mut played);
    listed(&trainer.join("data/decks"), &mut played);
    listed(&trainer.join("data/decks/games"), &mut played);
    let tokens = query("SELECT id, alias, '', '' FROM datas WHERE type & 16384");
    assert!(tokens.len() > 200);
    let named = announce::nameable();
    for code in played.iter().chain(named).chain(tokens.iter().map(|token| &token.0)) {
        assert_eq!(features.read_as(*code), *code, "{code}");
    }
    // Each printing kept as it is is one a list of the pool plays, and a
    // printing: its alias is a card of its name.
    let printings = query(
        "SELECT d.id, d.alias, t.name, o.name FROM datas d JOIN texts t ON t.id = d.id \
         JOIN texts o ON o.id = d.alias",
    );
    for code in LEARNED_PRINTINGS {
        assert!(played.contains(&code), "{code}");
        let (_, _, name, original) = printings.iter().find(|printing| printing.0 == code).expect("an alias");
        assert_eq!(name, original, "{code}");
    }
}

/// Every card a view shows.
fn shown(view: &View, codes: &mut BTreeSet<u32>) {
    codes.extend(view.cards.iter().map(|card| card.code));
    codes.extend(view.chain.iter().map(|link| link.code));
    codes.extend(view.events.iter().map(|event| event.code));
    codes.extend(view.acting.iter().map(|named| named.code));
    codes.insert(view.question.subject);
    for choice in &view.choices {
        codes.extend(choice.card.iter().chain(&choice.members).map(|named| named.code));
    }
    codes.extend(view.history.iter().map(|past| past.code));
}

#[test]
fn the_pilots_duels_show_no_card_read_as_another() {
    let root = root();
    let environment =
        Environment::open(&database(), &root.join("vendor/CardScripts"), &root.join("decks")).unwrap();
    let ids: Vec<String> = environment.catalog().iter().map(|entry| entry.id.clone()).collect();
    let mut codes = BTreeSet::new();
    for (game, id) in ids.iter().enumerate() {
        let seat = || SeatSetup {
            control: Control::Pilot,
            policy: None,
            alone: false,
            observe: true,
            handover: false,
            chain_pass: false,
            chain_order: false,
            chain_withhold: 0,
            kept: false,
            full: false,
            sighted: false,
            count_kept: false,
            remembers: false,
            certain: false,
            cheat: None,
        };
        let setup = Setup {
            seed: 11_000 + game as u64,
            decks: [id.clone(), ids[(game * 5 + 3) % ids.len()].clone()],
            lists: [None, None],
            seats: [seat(), seat()],
            limit: 4096,
            life_points: None,
            record: None,
            keep_record: false,
            options: Options::default(),
            whole: false,
            whole_deck: 0,
            follow: false,
            hidden: false,
        };
        let mut episode = environment.start(&setup).unwrap();
        loop {
            let event = episode.advance().unwrap();
            for view in &event.samples {
                shown(view, &mut codes);
            }
            if event.over.is_some() {
                break;
            }
        }
    }
    let features = features();
    let read: Vec<_> = codes.iter().filter(|code| features.read_as(**code) != **code).collect();
    assert!(read.is_empty(), "{read:?}");
    let tokens: BTreeSet<u32> = query("SELECT id, alias, '', '' FROM datas WHERE type & 16384")
        .into_iter()
        .map(|token| token.0)
        .collect();
    println!(
        "{} cards shown in {} duels, {} of them tokens",
        codes.len(),
        ids.len(),
        codes.intersection(&tokens).count()
    );
}
