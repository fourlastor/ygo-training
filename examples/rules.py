"""Rules over a network, an example (docs/rules.md).

    uv run python -m ygo_training rules gen-3-preview-2.pt examples/rules.py --deck blackwing

Each function whose name begins with ``rule_`` is asked at every decision of the network's
seat, in the order written here. It returns one of ``position.choices`` to take it, or None
to leave the decision to the rules below it and then to the network.
"""


def rule_stop_a_lost_attack(position):
    """Its attack's targets have changed: do not go on into monsters that all beat it.

    The network answers yes to this question nearly always, which is right as long as one
    of the monsters opposite can be beaten.
    """
    attacker = position.attacker
    if not position.attack_again or attacker is None or not position.their_monsters:
        return None
    if any(monster.face_down for monster in position.their_monsters):
        return None
    if all(monster.strength > attacker.attack for monster in position.their_monsters):
        return position.find("No")
    return None


def rule_spare_its_own_spells(position):
    """Do not aim Mystical Space Typhoon or Twister at a card of its own while the other
    player has one to aim at."""
    if position.kind not in ("SelectCards", "SelectToggle") or not position.chain:
        return None
    if position.chain[-1].name not in ("Mystical Space Typhoon", "Twister"):
        return None
    if any(card.mine for card in position.network.cards):
        theirs = [c for c in position.choices if c.cards and not any(k.mine for k in c.cards)]
        return max(theirs, key=lambda choice: choice.chance, default=None)
    return None
