//! A pilot that cheats, for training and its measures only: it is never
//! seated in a real duel (experiments/2026-12-27-a-pilot-that-cheats.md).
//!
//! Its deck's own pilot plays the seat.  The cheat shows it the other
//! player's hand and Set cards and keeps from it the plays that walk into
//! them, and it lays baits: a lesser card committed first where the answer
//! to it lies ready.  It never answers a decision itself: the pilot chooses
//! among what is left.  What the network makes of the baits is counted from
//! the state of the duel, whatever the pilot meant, so that a fair pilot's
//! seat can be counted too.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use ygo_policies::agent::Policy;
use ygo_policies::cards::CardDatabase;
use ygo_policies::model::{CardRef, CardView, Choice, ChoiceKind, Decision, DecisionKind, Location, Observation, Phase};
use ygo_policies::staples::{
    self, BOTTOMLESS_TRAP_HOLE, DARK_HOLE, DIMENSIONAL_PRISON, DUST_TORNADO, GIANT_TRUNADE, HEAVY_STORM, MIRROR_FORCE,
    MYSTICAL_SPACE_TYPHOON, SAKURETSU_ARMOR, SOLEMN_JUDGMENT, SOLEMN_WARNING, TORRENTIAL_TRIBUTE,
    TRAP_HOLE,
};

const HONEST: u32 = 37_742_478;
const KALUT: u32 = 85_215_458;
const LIGHT: u32 = 0x10;
const BLACKWING: u16 = 0x33;

/// Answers to an attack that are spent on the first they are used on.
const TO_ATTACKS: [u32; 3] = [MIRROR_FORCE, DIMENSIONAL_PRISON, SAKURETSU_ARMOR];
/// Answers to a Summon.
const TO_SUMMONS: [u32; 4] = [BOTTOMLESS_TRAP_HOLE, TORRENTIAL_TRIBUTE, SOLEMN_WARNING, TRAP_HOLE];
/// Removals of Spells and Traps.
const TO_BACK_ROW: [u32; 4] = [HEAVY_STORM, MYSTICAL_SPACE_TYPHOON, GIANT_TRUNADE, DUST_TORNADO];
/// Below this ATK a monster is a decoy, from [`STRONG`] on the real thing.
const WEAK: i32 = 1500;
const STRONG: i32 = 1900;

/// What a pilot's seat is given beyond its own view, and does with it.
#[derive(Deserialize, Clone, Copy, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct CheatSetup {
    /// It sees the other player's hand and Set cards.
    pub sight: bool,
    /// It aims what removes one card at the Set card that matters most, and
    /// keeps it where none does.
    pub aims: bool,
    /// It does not attack into a trick of the hand; nor, where Mirror Force
    /// lies Set, with more than one monster of worth in Attack Position (1),
    /// nor with any (2).
    pub holds: u8,
    /// It does not Summon what an answer there takes where something lesser
    /// would do, nor add to a field that Torrential Tribute would clear.
    pub spares: bool,
    /// The baits it lays, summed: the least monster attacks first (1), the
    /// least card is Set first and alone (2), one monster of worth on the
    /// field at a time (4).  Each where their answer lies, or, without
    /// `sight`, where it may.
    pub baits: u8,
    /// The chance, each time the other player ends a turn having committed,
    /// that its next draw is the mass removal for it, if its Deck holds one.
    pub swap: f64,
}

/// The baits of one rule: laid, taken, and what was kept back for it played.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Laid {
    pub offered: u32,
    pub taken: u32,
    pub punished: u32,
}

/// What a seat's duel held of baits, whoever plays it.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Baited {
    /// Attacks by a weak monster and by a strong one into a Set answer.
    pub weak_attacks: Laid,
    pub strong_attacks: Laid,
    /// Summons of a weak monster and of a strong one into a Set answer.
    pub weak_summons: Laid,
    pub strong_summons: Laid,
    /// Turns ended with a lesser card alone Set, and with a good one, where
    /// a removal of Spells and Traps lay ready: taken where it was spent.
    pub lesser_sets: Laid,
    pub good_sets: Laid,
    /// Turns ended with a monster in Attack Position and the trick for it in
    /// the hand: taken where it was attacked, punished where the attacker fell.
    pub tricks: Laid,
    /// Hidden cards the cheat was to see and did not: none, or it is broken.
    pub unseen: u32,
    /// Draws made what was needed.
    pub dealt: u32,
}

/// A commitment made into an answer, until it is known what became of it.
#[derive(Clone, Copy, Debug)]
struct Open {
    strong: bool,
    attack: bool,
    answers: usize,
    turn: u32,
}

#[derive(Clone)]
pub(crate) struct Cheat {
    setup: CheatSetup,
    db: Arc<dyn CardDatabase>,
    counts: Baited,
    open: Option<Open>,
    /// The turn an answer was spent on a decoy, and whether of an attack.
    spent: Option<(u32, bool)>,
    /// The removals they held and whether our Set cards were lesser ones, at
    /// the end of our last turn.
    row: Option<(usize, usize, bool)>,
    /// The turn a trick waited behind a monster, and the attacker it met.
    trick: Option<(u32, bool)>,
    /// The ATK of the monster last sent to attack, whose target is picked next.
    striking: i32,
    /// What the chance of a swap is drawn from.
    chance: u64,
}

fn theirs<'a>(o: &'a Observation, at: Location) -> impl Iterator<Item = &'a CardView> {
    o.pile(o.opponent(), at)
}

/// Their Set Spells and Traps, or their hand, that are one of `codes`.
fn held(o: &Observation, places: &[Location], codes: &[u32]) -> usize {
    places
        .iter()
        .flat_map(|at| theirs(o, *at).filter(|card| *at == Location::Hand || !card.position.face_up))
        .filter(|card| card.code.is_some_and(|code| codes.contains(&code)))
        .count()
}

/// The seat's own view with the other player's hand and Set cards named as
/// `whole`, the same duel with nothing hidden, has them.
pub(crate) fn revealed(own: &Observation, whole: &Observation) -> Observation {
    let mut seen = own.clone();
    let them = seen.opponent();
    for card in &mut seen.cards {
        let hidden = matches!(card.at.location, Location::Hand | Location::MonsterZone | Location::SpellTrapZone);
        if card.at.controller == them && card.code.is_none() && hidden {
            if let Some(known) = whole.card(card.at) {
                (card.code, card.attack, card.defense, card.level) = (known.code, known.attack, known.defense, known.level);
            }
        }
    }
    seen
}

impl Cheat {
    pub(crate) fn new(setup: CheatSetup, db: Arc<dyn CardDatabase>, seed: u64) -> Self {
        Cheat { setup, db, counts: Baited::default(), open: None, spent: None, row: None, trick: None, striking: 0, chance: seed ^ 0x9e37_79b9_7f4a_7c15 }
    }

    pub(crate) fn counts(&self) -> Baited {
        self.counts
    }

    /// The pilot's answer to a step of a decision, `whole` the duel with
    /// nothing hidden from its side.
    pub(crate) fn ask(&mut self, pilot: &mut dyn Policy, own: &Observation, decision: &Decision, whole: &Observation) -> usize {
        let truth = revealed(own, whole);
        self.counts.unseen += [Location::Hand, Location::SpellTrapZone, Location::MonsterZone]
            .iter()
            .map(|at| theirs(&truth, *at).filter(|card| card.code.is_none()).count() as u32)
            .sum::<u32>();
        self.watch(&truth, decision);
        let seen = if self.setup.sight { &truth } else { own };
        let kept: Vec<usize> = (0..decision.choices.len())
            .filter(|&index| !self.leaves(seen, decision, &decision.choices[index]))
            .collect();
        let choice = if kept.is_empty() || kept.len() == decision.choices.len() {
            pilot.choose(seen, decision).min(decision.choices.len() - 1)
        } else {
            let left = Decision { choices: kept.iter().map(|&index| decision.choices[index].clone()).collect(), ..decision.clone() };
            kept[pilot.choose(seen, &left).min(kept.len() - 1)]
        };
        self.commits(&truth, decision, &decision.choices[choice]);
        choice
    }

    /// The cards of which the first its Deck holds is to be its next draw, as
    /// the other player ends a turn: `whole` the duel with nothing hidden.
    pub(crate) fn needs(&mut self, whole: &Observation) -> Option<&'static [u32]> {
        if self.setup.swap <= 0.0 {
            return None;
        }
        // SplitMix64, of the duel's own seed: the duel plays again as it did.
        self.chance = self.chance.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut drawn = self.chance;
        drawn = (drawn ^ (drawn >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        drawn = (drawn ^ (drawn >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        drawn ^= drawn >> 31;
        if (drawn >> 11) as f64 / (1u64 << 53) as f64 >= self.setup.swap {
            return None;
        }
        let strength = |player| whole.pile(player, Location::MonsterZone).map(|card| card.attack.max(0)).sum::<i32>();
        let bodies = theirs(whole, Location::MonsterZone).count();
        if bodies >= 2 && strength(whole.opponent()) >= strength(whole.me) + WEAK {
            return Some(&[DARK_HOLE, TORRENTIAL_TRIBUTE, MIRROR_FORCE]);
        }
        let down = theirs(whole, Location::SpellTrapZone).filter(|card| !card.position.face_up).count();
        (down >= 2).then_some(&[HEAVY_STORM, GIANT_TRUNADE])
    }

    pub(crate) fn dealt(&mut self) {
        self.counts.dealt += 1;
    }

    /// What a Set card of theirs costs us where it stays: an answer its
    /// worth, one that is chained to its removal half.
    fn danger(&self, code: Option<u32>) -> i32 {
        let answers = code.is_some_and(|code| {
            TO_ATTACKS.contains(&code) || TO_SUMMONS.contains(&code) || code == SOLEMN_JUDGMENT
        });
        if answers { self.worth(code) } else { self.worth(code) / 2 }
    }

    fn worth(&self, code: Option<u32>) -> i32 {
        code.and_then(staples::value).unwrap_or(900)
    }

    /// Is there an answer to `codes` Set over there?  Without the sight any
    /// Set card may be one.
    fn answered(&self, o: &Observation, codes: &[u32]) -> bool {
        if self.setup.sight {
            held(o, &[Location::SpellTrapZone], codes) > 0
        } else {
            theirs(o, Location::SpellTrapZone).any(|card| !card.position.face_up)
        }
    }

    /// The trick that would save this monster of `player`'s if it were
    /// attacked by one of `attack`, among that player's hand.
    fn tricked(&self, o: &Observation, card: &CardView, player: u8, attack: i32) -> bool {
        let Some(data) = card.code.and_then(|code| self.db.card(code)) else { return false };
        let holds = |code| o.pile(player, Location::Hand).any(|held| held.code == Some(code));
        card.position.face_up
            && card.position.attack
            && ((data.attribute & LIGHT != 0 && holds(HONEST))
                || (data.setcodes.iter().any(|set| set & 0xfff == BLACKWING) && card.attack + 1400 >= attack && holds(KALUT)))
    }

    /// Is this play kept from the pilot?
    fn leaves(&self, o: &Observation, decision: &Decision, choice: &Choice) -> bool {
        let mine = o.turn_player == Some(o.me);
        let card = choice.at().and_then(|at| o.card(at));
        let attack = card.map_or(0, |card| card.attack);
        let set = |at: CardRef| {
            o.card(at).filter(|card| at.controller != o.me && at.location == Location::SpellTrapZone && !card.position.face_up)
        };
        if self.setup.aims && self.setup.sight {
            // Of the Set cards that may be picked, only the worst for us.
            let picked = |choice: &Choice| match choice.members.as_slice() {
                [member] => set(member.at),
                _ => choice.card.and_then(|member| set(member.at)),
            };
            if matches!(decision.kind, DecisionKind::SelectCards | DecisionKind::SelectToggle) {
                if let Some(card) = picked(choice) {
                    let worst = decision.choices.iter().filter_map(picked).map(|card| self.danger(card.code)).max();
                    return Some(self.danger(card.code)) < worst;
                }
            }
            let removes = choice.code().is_some_and(|code| [MYSTICAL_SPACE_TYPHOON, DUST_TORNADO].contains(&code));
            if choice.kind == ChoiceKind::Activate && removes {
                let row: Vec<&CardView> = theirs(o, Location::SpellTrapZone).collect();
                return !row.is_empty() && row.iter().all(|card| !card.position.face_up && self.danger(card.code) < 1400);
            }
        }
        match choice.kind {
            ChoiceKind::Attack if mine => {
                let targets: Vec<&CardView> = theirs(o, Location::MonsterZone).collect();
                if self.setup.holds > 0 && !targets.is_empty() && targets.iter().all(|t| self.tricked(o, t, o.opponent(), attack)) {
                    return true;
                }
                if !self.answered(o, &TO_ATTACKS) {
                    return false;
                }
                // Mirror Force takes every monster in Attack Position.
                let exposed = o.pile(o.me, Location::MonsterZone).filter(|c| c.position.face_up && c.position.attack && c.attack >= WEAK).count();
                let held = match self.setup.holds {
                    0 => false,
                    1 => exposed >= 2 && self.answered(o, &[MIRROR_FORCE]),
                    _ => attack >= WEAK,
                };
                // Of those that may attack, the least goes first.
                let least = decision.choices.iter().filter(|c| c.kind == ChoiceKind::Attack).filter_map(|c| c.at()).filter_map(|at| o.card(at)).map(|c| c.attack).min();
                held || (self.setup.baits & 1 != 0 && Some(attack) > least)
            }
            // The target of an attack, picked after it.
            ChoiceKind::Toggle | ChoiceKind::Cards if mine && o.phase.is_some_and(Phase::is_battle) && o.chain.is_empty() && self.setup.holds > 0 => {
                decision.kind == DecisionKind::SelectCards
                    && choice.members.iter().filter_map(|m| o.card(m.at)).any(|t| t.at.controller != o.me && self.tricked(o, t, o.opponent(), self.striking))
            }
            ChoiceKind::NormalSummon | ChoiceKind::SpecialSummon if mine && (self.setup.baits & 4 != 0 || self.setup.spares) => {
                let bodies = |player| o.pile(player, Location::MonsterZone).count();
                if self.setup.spares && self.setup.sight {
                    let lesser = decision.choices.iter().filter(|c| c.kind == choice.kind).filter_map(|c| c.at()).filter_map(|at| o.card(at)).any(|c| c.attack < 1500);
                    if attack >= 1500 && lesser && self.answered(o, &[BOTTOMLESS_TRAP_HOLE]) {
                        return true;
                    }
                    if bodies(o.me) > bodies(o.opponent()) && self.answered(o, &[TORRENTIAL_TRIBUTE]) {
                        return true;
                    }
                }
                // One body at a time into an answer that takes more than one.
                self.setup.baits & 4 != 0 && bodies(o.me) >= 1 && attack >= WEAK && self.answered(o, &[MIRROR_FORCE, TORRENTIAL_TRIBUTE])
            }
            ChoiceKind::SetSpellTrap if mine && self.setup.baits & 2 != 0 => {
                let ready = if self.setup.sight {
                    held(o, &[Location::Hand, Location::SpellTrapZone], &TO_BACK_ROW) > 0
                } else {
                    theirs(o, Location::Hand).count() > 0
                };
                if !ready {
                    return false;
                }
                // The least worth goes down first, and alone.
                let down = o.pile(o.me, Location::SpellTrapZone).filter(|card| !card.position.face_up).count();
                let least = decision.choices.iter().filter(|c| c.kind == ChoiceKind::SetSpellTrap).map(|c| self.worth(c.code())).min();
                down >= 1 || Some(self.worth(choice.code())) > least
            }
            _ => false,
        }
    }

    /// What became of the baits so far, from the duel as it stands.
    fn watch(&mut self, o: &Observation, decision: &Decision) {
        let mine = o.turn_player == Some(o.me);
        let command = matches!(decision.kind, DecisionKind::Idle | DecisionKind::Battle);
        if let Some(open) = self.open.filter(|open| command || o.turn != open.turn) {
            self.open = None;
            let codes: &[u32] = if open.attack { &TO_ATTACKS } else { &TO_SUMMONS };
            if held(o, &[Location::SpellTrapZone], codes) < open.answers {
                self.laid(open.attack, open.strong).taken += 1;
                if !open.strong {
                    self.spent = Some((open.turn, open.attack));
                }
            }
        }
        if mine && command {
            if let Some((removals, down, lesser)) = self.row.take() {
                let now = o.pile(o.me, Location::SpellTrapZone).filter(|card| !card.position.face_up).count();
                if now < down && held(o, &[Location::Hand, Location::SpellTrapZone], &TO_BACK_ROW) < removals {
                    let laid = if lesser { &mut self.counts.lesser_sets } else { &mut self.counts.good_sets };
                    laid.taken += 1;
                }
            }
        }
        if let Some((turn, met)) = self.trick {
            let attacked = o.battle_target.and_then(|at| o.card(at)).filter(|card| card.at.controller == o.me);
            let attack = o.battle_attacker.and_then(|at| o.card(at)).map_or(0, |card| card.attack);
            if !mine && !met && attacked.is_some_and(|card| self.tricked(o, card, o.me, attack)) {
                self.counts.tricks.taken += 1;
                self.trick = Some((turn, true));
            } else if o.turn > turn + 1 || (mine && o.turn > turn) {
                self.trick = None;
            }
        }
    }

    fn laid(&mut self, attack: bool, strong: bool) -> &mut Laid {
        match (attack, strong) {
            (true, false) => &mut self.counts.weak_attacks,
            (true, true) => &mut self.counts.strong_attacks,
            (false, false) => &mut self.counts.weak_summons,
            (false, true) => &mut self.counts.strong_summons,
        }
    }

    /// What the answer given commits, `o` the duel with nothing hidden.
    fn commits(&mut self, o: &Observation, _decision: &Decision, choice: &Choice) {
        if o.turn_player != Some(o.me) {
            return;
        }
        let attack = choice.at().and_then(|at| o.card(at)).map_or(0, |card| card.attack);
        match choice.kind {
            ChoiceKind::Attack | ChoiceKind::NormalSummon | ChoiceKind::SpecialSummon => {
                let attacks = choice.kind == ChoiceKind::Attack;
                if attacks {
                    self.striking = attack;
                }
                if self.spent == Some((o.turn, attacks)) && attack >= STRONG {
                    self.laid(attacks, false).punished += 1;
                    self.spent = None;
                }
                let answers = held(o, &[Location::SpellTrapZone], if attacks { &TO_ATTACKS } else { &TO_SUMMONS });
                if answers > 0 && !(WEAK..STRONG).contains(&attack) {
                    let strong = attack >= STRONG;
                    self.laid(attacks, strong).offered += 1;
                    self.open = Some(Open { strong, attack: attacks, answers, turn: o.turn });
                }
            }
            ChoiceKind::EndTurn => {
                let down: Vec<i32> = o.pile(o.me, Location::SpellTrapZone).filter(|card| !card.position.face_up).map(|card| self.worth(card.code)).collect();
                let removals = held(o, &[Location::Hand, Location::SpellTrapZone], &TO_BACK_ROW);
                if removals > 0 && !down.is_empty() {
                    let lesser = down.iter().all(|worth| *worth < 1400);
                    if lesser { self.counts.lesser_sets.offered += 1 } else { self.counts.good_sets.offered += 1 }
                    self.row = Some((removals, down.len(), lesser));
                }
                if o.pile(o.me, Location::MonsterZone).any(|card| self.tricked(o, card, o.me, card.attack)) {
                    self.counts.tricks.offered += 1;
                    self.trick = Some((o.turn, false));
                }
            }
            _ => {}
        }
    }
}
