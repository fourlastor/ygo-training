/* A hidden card of a player replaced by another card, made for it: what a world dealt from
 * another list than the player's own needs (relist.rs), and the engine's interface has no way
 * to do.
 *
 * The engine's exchange of two hidden cards is built here once more under another name, for its
 * checks: a card that a chain or a process under way holds, or a Set monster that something
 * points at, is not moved.  A card of the Main Deck is made on top of the player's Deck,
 * exchanged with the card it replaces, and that card taken out of the duel from there.  A card of
 * the Extra Deck, which the exchange does not serve, takes the place of the one it replaces.
 */
#define OCG_DuelSwapHiddenCards ygo_env_swap_hidden_cards
#include "duel_swap.cpp"

#include <new>

static card* card_at(field& game_field, uint8_t team, uint32_t loc, uint32_t seq) {
	if(loc != LOCATION_EXTRA)
		return hidden_card_at(game_field, team, loc, seq);
	if(team > 1)
		return nullptr;
	auto& extra = game_field.player[team].list_extra;
	return seq < extra.size() ? extra[seq] : nullptr;
}

// The code printed on the card at a place, where its name in the duel can be another card's (one
// it is another print of, or one its text gives it); 0 where there is no card.
extern "C" uint32_t ygo_env_printed_code(OCG_Duel ocg_duel, uint8_t team, uint32_t loc, uint32_t seq) {
	auto* pduel = static_cast<duel*>(ocg_duel);
	const card* pcard = card_at(*(pduel->game_field), team, loc, seq);
	return pcard ? pcard->data.code : 0;
}

// The engine's number for the card at a place, by which it orders the cards of a group and tells
// two copies of a card apart; 0 where there is no card.
extern "C" uint32_t ygo_env_card_number(OCG_Duel ocg_duel, uint8_t team, uint32_t loc, uint32_t seq) {
	auto* pduel = static_cast<duel*>(ocg_duel);
	const card* pcard = card_at(*(pduel->game_field), team, loc, seq);
	return pcard ? pcard->cardid : 0;
}

// Whether the engine lets go of the hidden card at a place, whichever other it is exchanged with:
// no chain and no process under way holds it, nothing has touched it if it is a Set monster, and
// nothing is left on it if it is a monster that could be exchanged with one (`beside_set`).
extern "C" int32_t ygo_env_lets_go(OCG_Duel ocg_duel, uint8_t team, uint32_t loc, uint32_t seq, int32_t beside_set) {
	auto* pduel = static_cast<duel*>(ocg_duel);
	auto& game_field = *(pduel->game_field);
	card* pcard = card_at(game_field, team, loc, seq);
	return pcard && !active_chain_references(game_field, pcard) && !in_flight(game_field, pcard)
		&& (loc != LOCATION_MZONE || untouched_set_monster(pcard))
		&& (!beside_set || !hidden_slot_compatible(pcard, LOCATION_MZONE) || unattached(pcard));
}

// Take the effects of the hidden card at a place off the duel's lists and put them on again, last.
// The engine offers what several cards may do in the order their effects came on its lists.
extern "C" void ygo_env_list_last(OCG_Duel ocg_duel, uint8_t team, uint32_t loc, uint32_t seq) {
	auto* pduel = static_cast<duel*>(ocg_duel);
	duel_arena_scope arena_scope(pduel->arena);
	auto& game_field = *(pduel->game_field);
	card* pcard = card_at(game_field, team, loc, seq);
	if(!pcard)
		return;
	pcard->cancel_field_effect();
	pcard->apply_field_effect();
	game_field.adjust_disable_check_list();
}

// Replace the hidden card at a place of `team`'s by a new one of `code`: 1, or 0 where it cannot
// be, the duel then not to be played on.  The new card has the number of the one it replaces, by
// which the engine orders the cards of a group.
extern "C" int32_t ygo_env_replace_hidden_card(OCG_Duel ocg_duel, uint8_t team, uint32_t loc, uint32_t seq, uint32_t code) {
	auto* pduel = static_cast<duel*>(ocg_duel);
	duel_arena_scope arena_scope(pduel->arena);
	auto& game_field = *(pduel->game_field);
	card* old = card_at(game_field, team, loc, seq);
	if(!old)
		return 0;
	try {
		card* fresh = pduel->new_card(code);
		fresh->owner = old->owner;
		if(fresh->is_extra_deck_monster() != (loc == LOCATION_EXTRA))
			return 0;
		auto& player = game_field.player[team];
		if(loc == LOCATION_EXTRA) {
			if(!(old->current.position & POS_FACEDOWN) || !unattached(old)
					|| active_chain_references(game_field, old) || in_flight(game_field, old))
				return 0;
			old->cancel_field_effect();
			player.list_extra[seq] = fresh;
			std::swap(fresh->current, old->current);
			std::swap(fresh->previous, old->previous);
			std::swap(fresh->temp, old->temp);
			std::swap(fresh->status, old->status);
			std::swap(fresh->fieldid, old->fieldid);
			std::swap(fresh->fieldid_r, old->fieldid_r);
			std::swap(fresh->turnid, old->turnid);
			std::swap(fresh->turn_counter, old->turn_counter);
			fresh->apply_field_effect();
			game_field.adjust_disable_check_list();
		} else {
			const auto top = static_cast<uint32_t>(player.list_main.size());
			game_field.add_card(team, fresh, LOCATION_DECK, 0);
			fresh->current.position = POS_FACEDOWN;
			fresh->enable_field_effect(true);
			const int exchanged = ygo_env_swap_hidden_cards(ocg_duel, team, loc, seq, LOCATION_DECK, top);
			card* out = player.list_main[top];
			out->cancel_field_effect();
			player.list_main.pop_back();
			out->current.controler = PLAYER_NONE;
			out->current.location = 0;
			out->current.sequence = 0;
			if(!exchanged)
				return 0;
		}
		fresh->cardid = old->cardid;
		return 1;
	} catch(const std::bad_alloc&) {
		return 0;
	}
}
