//! What a seat that remembers works out of the other player's cards.
//!
//! The kept view ([`Projection::observation_kept`]) names a card the seat was shown while it can
//! be told apart, and lets go of every card of a shuffled hand once one leaves it unseen, which
//! may have been any of them.  A person goes on by elimination: a card Set among the Spells and
//! Traps was no monster, so the monster they were shown is still in the hand; of two cards shown
//! one is still there; and the last card of a hand, shown before, is the one Set now.  Here is
//! no more than that, all of it certain: a second projection of the messages the seat is given,
//! whose hand keeps what must still be in it.  The worlds dealt from the seat's decisions go by
//! it ([`crate::episode::SeatSetup::remembers`]).  A network is shown it only where it was
//! trained on it ([`crate::episode::SeatSetup::certain`]): the others learned the kept view as
//! it is.
use ygo_policies::cards::CardDatabase;
use ygo_policies::model::Observation;
use ygo_policies_ocgcore::wire::location;
use ygo_policies_ocgcore::{Message, Projection};

#[derive(Clone)]
pub(crate) struct Recall {
    projection: Projection,
}

impl Recall {
    pub(crate) fn new(projection: Projection) -> Self {
        Recall { projection }
    }

    /// Follow one message, as the seat is given it.
    pub(crate) fn apply(&mut self, message: &Message, db: &dyn CardDatabase) {
        let told = self.left_unseen(message, db);
        self.projection.apply(message);
        let (Some((player, kept, code)), Message::Move { to, .. }) = (told, message) else { return };
        let side = &mut self.projection.sides[player];
        side.kept = kept;
        let Some(code) = code else { return };
        let zone = match to.location {
            location::MZONE => side.monsters.get_mut(to.sequence as usize),
            location::SZONE => side.spells.get_mut(to.sequence as usize),
            _ => None,
        };
        if let Some(Some(card)) = zone.filter(|_| to.controller as usize == player) {
            card.code = Some(code);
            card.lost = false;
        }
    }

    /// Where a card of a place unknown leaves the other player's hand unseen: whose hand it is,
    /// the cards known to be in it still, and which card left where only one can have.
    fn left_unseen(&self, message: &Message, db: &dyn CardDatabase) -> Option<(usize, Vec<u32>, Option<u32>)> {
        let Message::Move { code: 0, from, to, .. } = message else { return None };
        let player = from.controller as usize;
        if from.location != location::HAND || Some(from.controller) == self.projection.seat {
            return None;
        }
        let side = self.projection.sides.get(player)?;
        if side.kept.is_empty() || side.hand.get(from.sequence as usize)?.told().is_some() {
            return None;
        }
        // As a world's cards are dealt: no monster lies among the Spells and Traps, and no Spell
        // or Trap among the monsters.
        let may_go = |code: &u32| match (to.location, db.card(*code)) {
            (location::MZONE, Some(card)) => card.is_monster(),
            (location::SZONE, Some(card)) => !card.is_monster(),
            _ => true,
        };
        let mut left: Vec<u32> = side.kept.iter().copied().filter(may_go).collect();
        left.sort_unstable();
        left.dedup();
        // One copy at most is gone of each card that may have left.
        let mut kept = side.kept.clone();
        for code in &left {
            let at = kept.iter().position(|kept| kept == code)?;
            kept.swap_remove(at);
        }
        let unknown = side.hand.iter().filter(|card| card.told().is_none()).count();
        // Where every card of the hand was known, one of those that may have left did.
        let code = (unknown == side.kept.len() && left.len() == 1).then(|| left[0]);
        // More kept than the hand has left: it was not followed.
        (kept.len() < unknown).then_some((player, kept, code))
    }

    /// What the seat knows of the duel, with what it works out.
    pub(crate) fn observation(&self, db: &dyn CardDatabase) -> Observation {
        self.projection.observation_kept(self.projection.seat.unwrap_or(0), db)
    }
}
