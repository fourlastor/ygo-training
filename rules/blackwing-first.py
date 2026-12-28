"""Rules over a network for a Blackwing deck (the tournament list tl-00156), docs/rules.md.

Each function whose name begins with ``rule_`` is asked at every decision, in the order
written; the first that returns a choice decides, and where none does the network plays.
What is above the first rule are helpers. A rule sees what the network's seat sees.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

# --- printed data of the cards, by name -------------------------------------------------

_DATABASE = Path(__file__).resolve().parent.parent / "native/ygo-policies/vendor/BabelCdb/cards.cdb"
PRINTED = {}
with closing(sqlite3.connect(f"file:{_DATABASE}?mode=ro", uri=True)) as _cards:
    for _name, _type, _atk, _def, _level, _race, _attribute in _cards.execute(
        "select t.name, d.type, d.atk, d.def, d.level, d.race, d.attribute "
        "from texts t join datas d on d.id = t.id order by t.id desc"
    ):
        PRINTED[_name] = (_type, _atk, _def, _level & 0xFF, _race, _attribute)

MONSTER, SPELL, TRAP, TUNER, SYNCHRO, FUSION, TOKEN = 0x1, 0x2, 0x4, 0x1000, 0x2000, 0x40, 0x4000
CONTINUOUS, EQUIP, FIELD = 0x20000, 0x40000, 0x80000
WINGED_BEAST, DARK = 0x200, 0x20

KALUT = "Blackwing - Kalut the Moon Shadow"
SIROCCO = "Blackwing - Sirocco the Dawn"
SHURA = "Blackwing - Shura the Blue Flame"
BORA = "Blackwing - Bora the Spear"
BLIZZARD = "Blackwing - Blizzard the Far North"
VAYU = "Blackwing - Vayu the Emblem of Honor"
GALE = "Blackwing - Gale the Whirlwind"
CROW = "D.D. Crow"
DAD = "Dark Armed Dragon"
ARMED_WING = "Blackwing Armed Wing"
ARMOR_MASTER = "Blackwing Armor Master"
BOOK = "Book of Moon"
ICARUS = "Icarus Attack"
BOTTOMLESS = "Bottomless Trap Hole"
PRISON = "Dimensional Prison"
MIRROR = "Mirror Force"
OPPRESSION = "Royal Oppression"
WARNING = "Solemn Warning"
JUDGMENT = "Solemn Judgment"
TYPHOON = "Mystical Space Typhoon"
WHIRLWIND = "Black Whirlwind"
DUALITY = "Pot of Duality"
FEATHERS = "Cards for Black Feathers"
DARK_HOLE = "Dark Hole"
REBORN = "Monster Reborn"
ALLURE = "Allure of Darkness"
SILVERWIND = "Blackwing - Silverwind the Ascendant"
CATASTOR = "Ally of Justice Catastor"
ANDROID = "Magical Android"
BRIONAC = "Brionac, Dragon of the Ice Barrier"
BLACK_ROSE = "Black Rose Dragon"
STARDUST = "Stardust Dragon"
GORZ = "Gorz the Emissary of Darkness"

# Cards of the other player that take a monster of mine off the field as they resolve, and
# that a face-down monster escapes.
ESCAPED_FACE_DOWN = {
    BOTTOMLESS,
    "Trap Hole",
    MIRROR,
    "Smashing Ground",
    "Fissure",
    "Hammer Shot",
    "Lightning Vortex",
    "Sakuretsu Armor",
    PRISON,
    'Karakuri Shogun mdl 00 "Burei"',
    "Ally of Justice Catastor",
    "Mind Control",
    "Brain Control",
    "Enemy Controller",
    "Blackwing - Gale the Whirlwind",
    "Shrink",
    "Forbidden Chalice",
    "Effect Veiler",
}
# Cards that destroy or remove monsters whatever their position.
MASS_REMOVAL = {
    DARK_HOLE,
    "Torrential Tribute",
    "Black Rose Dragon",
    "Judgment Dragon",
    "Lightning Vortex",
    MIRROR,
}
BACKROW_REMOVAL = {"Heavy Storm", "Giant Trunade", "Cold Wave"}
SPOT_BACKROW_REMOVAL = {
    TYPHOON,
    "Dust Tornado",
    "Twister",
    "Breaker the Magical Warrior",
    "Lyla, Lightsworn Sorceress",
}


def printed(card):
    return PRINTED.get(card.name) if card is not None and card.name else None


def has(card, flag):
    data = printed(card)
    return bool(data and data[0] & flag)


def is_bw(card):
    return bool(card is not None and card.name and card.name.startswith("Blackwing"))


def is_winged(card):
    data = printed(card)
    return bool(data and data[4] & WINGED_BEAST)


def is_dark(card):
    data = printed(card)
    return bool(data and data[5] & DARK)


def flagged(p, flag):
    """The cards the view marks: `event` (what just happened is about them), `chained`, ..."""
    return [card for card, raw in zip(p.cards, p._view["cards"]) if raw.get(flag)]


def attacked(p):
    return next((card for card in p.cards if card.attacked), None)


def act(p, name):
    return p.find("Activate", name)


def passing(p):
    return p.find("Pass")


def link(p):
    """The last link of the chain being built where it is the other player's, else None."""
    return p.chain[-1] if p.chain and not p.chain[-1].mine else None


def up(cards):
    return [card for card in cards if not card.face_down]


def attackers(cards):
    return [card for card in cards if not card.face_down and card.in_attack]


def best_attack(p):
    """The ATK of my strongest monster in Attack Position."""
    return max((card.attack for card in attackers(p.monsters)), default=0)


def in_hand(p, name):
    return sum(1 for card in p.hand if card.name == name)


def chained(p, name):
    """How many of my cards of this name are on the chain being built."""
    return sum(1 for card in p.chain if card.mine and card.name == name)


def battle(p):
    """Of a battle under way: my monster, theirs (None at a direct attack), whether I attack."""
    attacker = p.attacker
    if attacker is None:
        return None
    other = attacked(p)
    if attacker.mine:
        return attacker, other, True
    return other, attacker, False


def pierces(card):
    return card.name in (BORA, ARMED_WING)


def damage_to_them(mine, theirs, boost=0):
    """Battle damage my attacking monster deals with BOOST more ATK, None where theirs is unknown."""
    attack = mine.attack + boost
    if theirs is None:
        return attack
    if theirs.face_down or theirs.name is None:
        return None
    if theirs.in_attack:
        return max(0, attack - theirs.attack)
    extra = 500 if mine.name == ARMED_WING else 0
    return max(0, attack + extra - theirs.defense) if pierces(mine) else 0


def wins(mine, theirs, boost=0):
    """Whether my monster destroys theirs in this battle and stays, None where unknown."""
    if theirs is None or theirs.face_down or theirs.name is None:
        return None
    attack = mine.attack + boost + (500 if mine.name == ARMED_WING and not theirs.in_attack else 0)
    return attack > (theirs.attack if theirs.in_attack else theirs.defense)


# --- more of what a decision says ------------------------------------------------------------

HINTS = {
    1: "Release",
    2: "Discard",
    3: "Destroy",
    4: "Banish",
    5: "ToGraveyard",
    6: "ReturnToHand",
    7: "AddToHand",
    8: "ToDeck",
    9: "Summon",
    10: "SpecialSummon",
    11: "Set",
    13: "SynchroMaterial",
    16: "FaceUp",
    22: "AttackTarget",
    23: "Target",
    26: "Other",
}

# Cards of theirs that hold my deck down for as long as they stay on the field.
FLOODGATES = {
    "Necrovalley",
    OPPRESSION,
    "Skill Drain",
    "Gravity Bind",
    "Level Limit - Area B",
    "Messenger of Peace",
    "Macro Cosmos",
    "Dimensional Fissure",
    "Gateway of the Six",
    "Six Samurai United",
    "Burden of the Mighty",
    "Solidarity",
    "Future Fusion",
    WHIRLWIND,
    "Swords of Revealing Light",
    "Safe Zone",
    "Call of the Haunted",
    "Royal Decree",
    "Nightmare's Steelcage",
    "The Sanctuary in the Sky",
    "Dragon Ravine",
    "Scrap Factory",
}
# Monsters whose summon is worth a negation by itself.
BOSSES = {
    "Judgment Dragon",
    DAD,
    "Master Hyperion",
    "Archlord Kristya",
    "Trishula, Dragon of the Ice Barrier",
    "XX-Saber Gottoms",
    "Gladiator Beast Heraklinos",
    "Gladiator Beast Gyzarus",
    STARDUST,
    "Scrap Dragon",
    "Legendary Six Samurai - Shi En",
    BLACK_ROSE,
    "Machina Fortress",
    "Chaos Sorcerer",
    "Caius the Shadow Monarch",
    "Light and Darkness Dragon",
    "Tytannial, Princess of Camellias",
    "Infernity Doom Dragon",
    "Hundred Eyes Dragon",
    "Mist Wurm",
    "Colossal Fighter",
    "Thought Ruler Archfiend",
    "Goyo Guardian",
    BRIONAC,
    ARMOR_MASTER,
    SILVERWIND,
    "Naturia Beast",
    "Naturia Barkion",
    "Naturia Landoise",
    "Arcanite Magician",
    "Red Dragon Archfiend",
    "Gaia Knight, the Force of Earth",
}
# Monsters that do their harm as they are summoned: destroying them afterwards is too late.
HARM_AS_SUMMONED = {
    "Trishula, Dragon of the Ice Barrier",
    BLACK_ROSE,
    "Caius the Shadow Monarch",
    "Mist Wurm",
    "Gladiator Beast Gyzarus",
    "Arcanite Magician",
    "Judgment Dragon",
}
# Monsters that are only ever Special Summoned.
SPECIAL_ONLY = {
    "Judgment Dragon",
    DAD,
    "Master Hyperion",
    "Chaos Sorcerer",
    "Machina Fortress",
    "Archlord Kristya",
    "Gorz the Emissary of Darkness",
    "Tragoedia",
    "Cyber Dragon",
    "The Agent of Miracles - Jupiter",
    "Reborn Tengu",
    "XX-Saber Faultroll",
}
# Cards of theirs that take the monster of mine they target.
REMOVES_ITS_TARGET = {
    "Caius the Shadow Monarch",
    "Compulsory Evacuation Device",
    "Mind Control",
    "Brain Control",
    "Enemy Controller",
    ICARUS,
    "Raigeki Break",
    "Phoenix Wing Wind Blast",
    "Soul Taker",
    "Karma Cut",
    DAD,
    "Ryko, Lightsworn Hunter",
    "Snipe Hunter",
    "Man-Eater Bug",
    "Old Vindictive Magician",
    "Scrap Dragon",
    "Creature Swap",
    "Smashing Ground",
    "Gladiator Beast Gyzarus",
    "Gladiator Beast Murmillo",
    "Brionac, Dragon of the Ice Barrier",
    "Trishula, Dragon of the Ice Barrier",
    "Divine Wrath",
    "Blackwing - Gale the Whirlwind",
}
# Monsters whose effect a Book of Moon sets off when they are attacked face-down.
FLIPS = {
    "Ryko, Lightsworn Hunter",
    "Gravekeeper's Spy",
    "Gravekeeper's Guard",
    "Snowman Eater",
    "Morphing Jar",
    "Man-Eater Bug",
    "Penguin Soldier",
    "Super-Nimble Mega Hamster",
    "Old Vindictive Magician",
    "Dekoichi the Battlechanted Locomotive",
    "Magician of Faith",
    "Cyber Jar",
    "Night Assailant",
    "Hane-Hane",
    "Worm Linx",
    "Worm Yagan",
    "Worm Xex",
}
SHRUGS_OFF_TRAPS = {"Legendary Six Samurai - Shi En", STARDUST, "Naturia Beast", "Naturia Barkion"}
COMES_BACK = {
    "Reborn Tengu",
    "Treeborn Frog",
    "Ronintoadin",
    "Glow-Up Bulb",
    "Dandylion",
    "Spore",
    "Plaguespreader Zombie",
}
MY_TRAPS = (WARNING, BOTTOMLESS, PRISON, MIRROR, ICARUS, JUDGMENT, OPPRESSION)


def hint(p):
    return HINTS.get(int(p._view["question"]["hint"]), "")


def raw(p, choice):
    """The view's own row of a choice's card, with its marks, None where it has none."""
    card = p._view["choices"][choice.number].get("card")
    if card and card.get("card", -1) >= 0:
        return p._view["cards"][card["card"]]
    return None


def full(p, choice):
    """A choice's card as the position shows it, with its ATK, DEF and marks."""
    card = p._view["choices"][choice.number].get("card")
    if card and card.get("card", -1) >= 0:
        return p.cards[card["card"]]
    return choice.card


def marked(p, choice, mark):
    row = raw(p, choice)
    return bool(row and row.get(mark))


def acting(p):
    """The card the question is about: the attacker choosing its target, the monster summoned."""
    card = p._view.get("acting")
    if card and card.get("card", -1) >= 0:
        return p.cards[card["card"]]
    return None


def subject(p):
    """The name of the card a Yes or No, or a battle position, is asked about."""
    code = int(p._view["question"].get("subject") or 0)
    return p._words.card(code) if code else None


def my_link(p, name):
    """Whether the last link of the chain is my card of this name."""
    return bool(p.chain) and p.chain[-1].mine and p.chain[-1].name == name


def their_last_link(p):
    """The last link of theirs on the chain, under my own if I have answered already."""
    return next((card for card in reversed(p.chain) if not card.mine), None)


def selecting(p, what, name=None):
    """Whether this is a pick of cards of this kind (`Destroy`, `Target`, ...) for my card NAME."""
    if p.kind not in ("SelectCards", "SelectToggle") or hint(p) != what:
        return False
    return name is None or my_link(p, name)


def toggles(p):
    return [choice for choice in p.choices if choice.kind == "Toggle" and choice.card is not None]


def likeliest(choices):
    return max(choices, key=lambda choice: choice.chance, default=None)


def top(choices, key):
    """The best of these by KEY, the network's likelier of two that are equal."""
    return max(choices, key=lambda choice: (key(choice), choice.chance), default=None)


def plan(p):
    """What the rules mean to do over this turn's next decisions."""
    return p.memory.setdefault("plan", {})


def stays(card):
    """A Spell or Trap that remains on the field once played."""
    data = printed(card)
    return bool(data and data[0] & (CONTINUOUS | EQUIP | FIELD))


def kaluts(p, card):
    """How many Kaluts in my hand could join this monster's battle."""
    return in_hand(p, KALUT) if is_bw(card) else 0


def outcome(mine, theirs, kalut=0):
    """My monster's battle with theirs: 1 it destroys theirs and stays, 0 neither side gains,
    -1 it is lost or I take the damage; None where theirs is face-down."""
    if theirs.face_down or theirs.name is None:
        return None
    if mine.name == CATASTOR and not is_dark(theirs):
        return 1
    attack = mine.attack + 1400 * kalut
    if mine.name == ARMED_WING and not theirs.in_attack:
        attack += 500
    against = theirs.attack if theirs.in_attack else theirs.defense
    if attack > against:
        return 1
    if attack == against or mine.name == ARMOR_MASTER:
        return 0
    return -1


def ready(p):
    """My monsters that can still attack this turn."""
    return [card for card in attackers(p.monsters) if card.can_attack]


def strongest(cards):
    return max(cards, key=lambda card: card.attack, default=None)


def their_cards(p):
    return p.their_monsters + p.their_backrow


def doomed(p):
    """The monsters of mine that the last link of theirs takes as it resolves."""
    about = their_last_link(p)
    if about is None or about.name is None:
        return []
    mine, name = p.monsters, about.name
    face_up = up(mine)
    if name in (DARK_HOLE, "Torrential Tribute", BLACK_ROSE, "Judgment Dragon"):
        return list(mine)
    if name == MIRROR:
        return attackers(mine)
    if name == "Lightning Vortex":
        return face_up
    if name in (BOTTOMLESS, "Trap Hole"):
        least = 1500 if name == BOTTOMLESS else 1000
        return [
            card
            for card in flagged(p, "event")
            if card.mine and card.location == "MonsterZone" and card.attack >= least
        ]
    if name == "Fissure":
        return [min(face_up, key=lambda card: card.attack)] if face_up else []
    if name == "Hammer Shot":
        standing = attackers(mine)
        return [strongest(standing)] if standing else []
    if name in (PRISON, "Sakuretsu Armor"):
        return [p.attacker] if p.attacker is not None and p.attacker.mine else []
    if name == "Smashing Ground":
        return [max(face_up, key=lambda card: card.defense)] if face_up else []
    if name in REMOVES_ITS_TARGET:
        return [card for card in mine if card.targeted]
    return []


def wipes_their_monsters(p):
    """Whether a link of the chain destroys their monsters anyway."""
    return any(card.name in (DARK_HOLE, "Torrential Tribute", BLACK_ROSE) for card in p.chain)


def lethal_attack(p):
    fight = their_attack(p)
    return fight is not None and attack_is_lethal(p, *fight)


# --- what the other player does: summons and attacks ---------------------------------------


def their_summon(p):
    """The monster the other player has just summoned, where the window is about one."""
    if p.kind != "Chain" or p.chain:
        return None
    summoned = [
        c
        for c in flagged(p, "event")
        if not c.mine and c.location == "MonsterZone" and not c.face_down
    ]
    return strongest(summoned)


def their_attack(p):
    """Of an attack of theirs under way: the attacker and what it attacks (None: directly)."""
    fight = battle(p) if p.kind == "Chain" else None
    if fight is None or fight[2] or fight[1] is None:
        return None
    return fight[1], fight[0]


def waiting_stronger(p, attacker):
    """Another monster of theirs in Attack Position, stronger than the one attacking now."""
    return [
        card
        for card in attackers(p.their_monsters)
        if card is not attacker and card.attack > attacker.attack
    ]


def attack_is_lethal(p, attacker, target):
    if target is None:
        return attacker.attack >= p.life
    if target.face_down or not target.in_attack:
        return False
    return attacker.attack - target.attack >= p.life


def worth(p, choice):
    """How much a card offered to my removal is worth taking: -1 mine, 0 nothing, up to 4."""
    card = full(p, choice)
    if card.mine:
        return -1
    if card.location == "SpellTrapZone":
        if card.face_down:
            return 2
        if card.name in FLOODGATES:
            return 4
        if marked(p, choice, "chained") and not stays(card):
            return 0
        return 2 if stays(card) else 0
    if card.location != "MonsterZone":
        return 1
    if card.face_down:
        return 2
    if wipes_their_monsters(p):
        return 0
    if card.attacking or card.name in BOSSES or card.attack >= 2400:
        return 4
    if card.attack >= 1900:
        return 3
    return 0 if has(card, TOKEN) else 1


# --- 0. what is kept from one decision to the next ---------------------------------------------


def rule_0_notes(p):
    """Keeps the turn's plan apart from the last turn's; decides nothing."""
    memory = p.memory
    if memory.get("turn") != p.turn:
        memory["turn"] = p.turn
        memory["plan"] = {}


# --- 1. what is never done -----------------------------------------------------------------------
# A ban refuses choices. Its rule answers where the network's first choice is refused, with
# the network's likeliest choice that no ban of this file refuses.

BANS = []


def allowed(p):
    return [choice for choice in p.choices if not any(refuses(p, choice) for refuses in BANS)]


def ban(refuses):
    BANS.append(refuses)

    def rule(p):
        if not refuses(p, p.network):
            return None
        return likeliest(allowed(p))

    rule.__doc__ = refuses.__doc__
    return rule


def _my_own_card_destroyed(p, choice):
    """Removal of mine is never aimed at a card of mine while one of theirs can be chosen."""
    if p.kind != "SelectCards" or choice.kind != "Toggle" or hint(p) != "Destroy":
        return False
    if not p.chain or not p.chain[-1].mine or not choice.card.mine:
        return False
    return any(not other.card.mine for other in toggles(p))


def _spent_card_destroyed(p, choice):
    """Removal of mine is not aimed at a Spell or Trap on the chain that leaves the field anyway."""
    if p.kind != "SelectCards" or choice.kind != "Toggle" or hint(p) != "Destroy":
        return False
    if not p.chain or not p.chain[-1].mine:
        return False
    card = full(p, choice)
    if card.mine or card.location != "SpellTrapZone" or card.face_down or card.name is None:
        return False
    return marked(p, choice, "chained") and not stays(card)


def _book_on_my_own_monster(p, choice):
    """Book of Moon turns a monster of mine down only to save it from a card of theirs."""
    if not selecting(p, "Target", BOOK) or choice.kind != "Toggle" or not choice.card.mine:
        return False
    return their_last_link(p) is None


def _typhoon_with_nothing_to_hit(p, choice):
    """Mystical Space Typhoon is not played while they have no Spell or Trap on the field."""
    if choice.kind != "Activate" or p.kind not in ("Chain", "Idle") or not choice.names(TYPHOON):
        return False
    return not p.their_backrow


def _icarus_without_two_targets(p, choice):
    """Icarus Attack is not played where it must destroy a card of mine."""
    if choice.kind != "Activate" or p.kind not in ("Chain", "Idle") or not choice.names(ICARUS):
        return False
    return len(their_cards(p)) < 2 and not lethal_attack(p)


def _dark_hole_when_ahead(p, choice):
    """Dark Hole is not played where it costs me more monsters than it costs them."""
    if choice.kind != "Activate" or p.kind != "Idle" or not choice.names(DARK_HOLE):
        return False
    mine, theirs = p.monsters, p.their_monsters
    if not theirs or len(mine) > len(theirs):
        return True
    if len(mine) < len(theirs) or any(card.face_down for card in theirs):
        return False
    return best_attack(p) > max(card.attack for card in theirs)


def _negation_of_my_own_play(p, choice):
    """Solemn Judgment, Solemn Warning and Royal Oppression are never used on my own play."""
    if p.kind != "Chain" or choice.kind != "Activate":
        return False
    if not (choice.names(JUDGMENT) or choice.names(WARNING) or choice.names(OPPRESSION)):
        return False
    if p.chain:
        return p.chain[-1].mine
    events = flagged(p, "event")
    return bool(events) and all(card.mine for card in events)


def _attack_that_can_only_lose(p, choice):
    """A monster does not attack where every monster opposite is stronger than it."""
    if p.kind != "Battle" or choice.kind != "Attack":
        return False
    mine, theirs = full(p, choice), p.their_monsters
    if not theirs or any(card.face_down for card in theirs):
        return False
    return all(outcome(mine, card, kaluts(p, mine)) < 0 for card in theirs)


def _target_the_attacker_loses_to(p, choice):
    """An attack is not aimed at a monster the attacker loses to."""
    if not selecting(p, "AttackTarget") or choice.kind != "Toggle":
        return False
    mine, theirs = acting(p), full(p, choice)
    if mine is None or theirs.face_down or theirs.name is None:
        return False
    return outcome(mine, theirs, kaluts(p, mine)) < 0


def _black_rose_wipes_my_own_field(p, choice):
    """Black Rose Dragon does not destroy the field while I have as many cards on it as they do."""
    if p.kind != "Chain" or choice.kind != "Activate" or not choice.names(BLACK_ROSE):
        return False
    mine = len(p.monsters) + len(p.backrow) - 1
    return mine >= len(their_cards(p))


def _brionac_on_what_falls_in_battle(p, choice):
    """Brionac does not return to the hand a monster that mine destroy in battle this turn."""
    if not selecting(p, "ReturnToHand", BRIONAC) or choice.kind != "Toggle":
        return False
    card = full(p, choice)
    if card.mine:
        return any(not other.card.mine for other in toggles(p))
    if card.location != "MonsterZone" or card.face_down or has(card, SYNCHRO) or has(card, FUSION):
        return False
    if not p.my_turn or p.phase != "Main1":
        return False
    return any(outcome(mine, card) > 0 for mine in ready(p))


def _blizzard_with_nothing_to_revive(p, choice):
    """Blizzard is not the Normal Summon while it revives nothing and a stronger Blackwing waits."""
    if p.kind != "Idle" or choice.kind != "NormalSummon" or not choice.names(BLIZZARD):
        return False
    if any(is_bw(card) and 0 < card.level <= 4 for card in p.graveyard):
        return False
    return any(
        other.kind == "NormalSummon" and (PRINTED.get(other.card.name) or (0, 0))[1] >= 1700
        for other in p.choices
    )


def _whirlwind_fetches_vayu(p, choice):
    """Black Whirlwind does not fetch Vayu, which belongs in the Graveyard, while it can fetch another."""
    if (
        not selecting(p, "AddToHand", WHIRLWIND)
        or choice.kind != "Toggle"
        or choice.card.name != VAYU
    ):
        return False
    return any(other.card.name != VAYU for other in toggles(p))


def _trap_to_save_a_defender(p, choice):
    """An attack on a face-up Defense Position monster costs no Life Points: Mirror Force and
    Dimensional Prison are kept."""
    if choice.kind != "Activate" or not (choice.names(MIRROR) or choice.names(PRISON)):
        return False
    fight = their_attack(p)
    if not fight or fight[1] is None:
        return False
    target = fight[1]
    return not target.face_down and not target.in_attack and not has(target, SYNCHRO)


rule_never_destroy_my_own_card = ban(_my_own_card_destroyed)
rule_never_destroy_a_spent_card = ban(_spent_card_destroyed)
rule_book_not_on_my_own_monster = ban(_book_on_my_own_monster)
rule_typhoon_needs_something_to_hit = ban(_typhoon_with_nothing_to_hit)
rule_icarus_needs_two_targets = ban(_icarus_without_two_targets)
rule_dark_hole_not_when_ahead = ban(_dark_hole_when_ahead)
rule_never_negate_my_own_play = ban(_negation_of_my_own_play)
rule_no_attack_that_can_only_lose = ban(_attack_that_can_only_lose)
rule_no_target_the_attacker_loses_to = ban(_target_the_attacker_loses_to)
rule_black_rose_spares_my_field = ban(_black_rose_wipes_my_own_field)
rule_brionac_not_on_what_falls_in_battle = ban(_brionac_on_what_falls_in_battle)
rule_blizzard_needs_something_to_revive = ban(_blizzard_with_nothing_to_revive)
rule_whirlwind_does_not_fetch_vayu = ban(_whirlwind_fetches_vayu)
rule_no_trap_to_save_a_defender = ban(_trap_to_save_a_defender)


# --- 2. ending the duel, and not losing it ------------------------------------------------------


def rule_direct_attacks_are_taken(p):
    """With no monster opposite, every monster that can attack does."""
    if p.kind != "Battle" or p.their_monsters or p.network.kind == "Attack":
        return None
    attacks = [choice for choice in p.choices if choice.kind == "Attack"]
    return top(attacks, lambda choice: full(p, choice).attack)


def _ending_attack(p):
    """An attack of mine whose damage reaches their Life Points, and its target."""
    for choice in p.choices:
        if choice.kind != "Attack":
            continue
        mine = full(p, choice)
        for theirs in up(p.their_monsters):
            damage = damage_to_them(mine, theirs, 1400 * kaluts(p, mine))
            if damage is not None and damage >= p.their_life:
                return choice, theirs
    return None


def rule_attack_that_ends_the_duel(p):
    """An attack whose battle damage reaches their Life Points is made."""
    if p.kind != "Battle":
        return None
    found = _ending_attack(p)
    return found[0] if found else None


def rule_target_that_ends_the_duel(p):
    """Of an attack's targets, the one whose battle damage reaches their Life Points."""
    if not selecting(p, "AttackTarget"):
        return None
    mine = acting(p)
    if mine is None:
        return None
    ending = []
    for choice in toggles(p):
        damage = damage_to_them(mine, full(p, choice), 1400 * kaluts(p, mine))
        if damage is not None and damage >= p.their_life:
            ending.append(choice)
    return likeliest(ending)


def rule_kalut_for_lethal(p):
    """Discard Kalut where its 1,400 make this battle's damage reach their Life Points."""
    kalut = act(p, KALUT) if p.kind == "Chain" else None
    fight = battle(p)
    if kalut is None or fight is None:
        return None
    mine, theirs, mine_attacks = fight
    if not mine_attacks or not is_bw(mine):
        return None
    already = 1400 * chained(p, KALUT)
    now, more = damage_to_them(mine, theirs, already), damage_to_them(mine, theirs, already + 1400)
    if now is None or more is None:
        return None
    if now < p.their_life <= more:
        return kalut
    return None


def rule_kalut_to_survive(p):
    """Discard Kalut where the battle damage would end the duel and its 1,400 keep me in it."""
    kalut = act(p, KALUT) if p.kind == "Chain" else None
    fight = their_attack(p)
    if kalut is None or fight is None:
        return None
    attacker, mine = fight
    if mine is None or not is_bw(mine) or mine.face_down or not mine.in_attack:
        return None
    damage = attacker.attack - mine.attack - 1400 * chained(p, KALUT)
    if damage >= p.life > damage - 1400:
        return kalut
    return None


def rule_answer_an_attack_that_ends_the_duel(p):
    """An attack that would take my last Life Points is stopped with what stops it."""
    fight = their_attack(p)
    if fight is None or not attack_is_lethal(p, *fight) or p.network.kind == "Activate":
        return None
    attacker, mine = fight
    if (
        mine is not None
        and is_bw(mine)
        and in_hand(p, KALUT)
        and attacker.attack - mine.attack - 1400 < p.life
    ):
        return None  # Kalut does it in the Damage Step
    for name in (PRISON, BOOK, MIRROR, ICARUS):
        choice = act(p, name)
        if choice is None:
            continue
        if name == ICARUS and len(their_cards(p)) < 2 and not p.monsters + p.backrow:
            continue
        plan(p)["book"] = plan(p)["icarus first"] = "attacker"
        return choice
    return None


# --- 3. Kalut in the other battles -----------------------------------------------------------------


def rule_kalut_turns_the_battle(p):
    """Discard Kalut where my Blackwing would not win the battle without it and does with it."""
    kalut = act(p, KALUT) if p.kind == "Chain" else None
    fight = battle(p)
    if kalut is None or fight is None:
        return None
    mine, theirs, mine_attacks = fight
    if mine is None or theirs is None or not is_bw(mine) or theirs.name is None or theirs.face_down:
        return None
    already = 1400 * chained(p, KALUT)
    if mine_attacks:
        if wins(mine, theirs, already) is False and wins(mine, theirs, already + 1400):
            return kalut
        return None
    # They attack my Blackwing: its ATK counts only in Attack Position.
    if not mine.in_attack or mine.face_down:
        return None
    if theirs.attack >= mine.attack + already and mine.attack + already + 1400 > theirs.attack:
        return kalut
    return None


def rule_kalut_kept(p):
    """Keep Kalut where the battle is won without it and its damage ends nothing."""
    kalut = act(p, KALUT) if p.kind == "Chain" else None
    fight = battle(p)
    if kalut is None or fight is None or p.network is not kalut:
        return None
    mine, theirs, mine_attacks = fight
    if mine is None or not is_bw(mine) or not mine_attacks:
        return None
    already = 1400 * chained(p, KALUT)
    if theirs is None:
        return passing(p) if p.their_life > mine.attack + already + 1400 else None
    if (
        wins(mine, theirs, already)
        and (damage_to_them(mine, theirs, already + 1400) or 0) < p.their_life
    ):
        return passing(p)
    return None


def rule_kalut_not_for_a_lost_battle(p):
    """Keep Kalut where its 1,400 do not turn the battle and I survive it without."""
    kalut = act(p, KALUT) if p.kind == "Chain" else None
    fight = battle(p)
    if kalut is None or fight is None or p.network is not kalut:
        return None
    mine, theirs, mine_attacks = fight
    if mine is None or theirs is None or theirs.face_down or theirs.name is None:
        return None
    reach = mine.attack + 1400 * (chained(p, KALUT) + in_hand(p, KALUT))
    against = theirs.attack if theirs.in_attack else theirs.defense
    if reach > against or (not mine_attacks and not mine.in_attack):
        return None
    if not mine_attacks and theirs.attack - mine.attack >= p.life:
        return None
    return passing(p)


# --- 4. their attacks ----------------------------------------------------------------------------------


def rule_prison_waits_for_the_stronger_attacker(p):
    """Keep Dimensional Prison for the stronger monster that has yet to attack."""
    fight = their_attack(p)
    prison = act(p, PRISON) if fight else None
    if prison is None or p.network is not prison:
        return None
    attacker, target = fight
    if attack_is_lethal(p, attacker, target):
        return None
    if waiting_stronger(p, attacker):
        return passing(p)
    return None


def rule_mirror_force_on_a_full_swing(p):
    """Mirror Force on the first attack of two attackers or more that costs me something."""
    fight = their_attack(p)
    mirror = act(p, MIRROR) if fight else None
    if mirror is None or p.network.kind == "Activate":
        return None
    attacker, mine = fight
    if len(attackers(p.their_monsters)) < 2:
        return None
    if mine is not None and (
        mine.face_down or not mine.in_attack or mine.attack >= attacker.attack
    ):
        return None
    return mirror


def rule_prison_takes_their_strongest(p):
    """Dimensional Prison on their strongest monster as it attacks, where the attack costs me."""
    fight = their_attack(p)
    prison = act(p, PRISON) if fight else None
    if prison is None or p.network.kind == "Activate":
        return None
    attacker, mine = fight
    if attacker.attack < 2000 or waiting_stronger(p, attacker):
        return None
    if mine is not None and (
        mine.face_down or not mine.in_attack or mine.attack >= attacker.attack
    ):
        return None
    if (
        mine is not None
        and is_bw(mine)
        and in_hand(p, KALUT)
        and mine.attack + 1400 > attacker.attack
    ):
        return None
    return prison


def rule_book_stops_a_gladiator(p):
    """Book of Moon on an attacking Gladiator Beast: face-down it neither fights nor tags out."""
    fight = their_attack(p)
    book = act(p, BOOK) if fight else None
    if book is None or p.network.kind == "Activate":
        return None
    attacker, mine = fight
    if not (attacker.name or "").startswith("Gladiator Beast"):
        return None
    if mine is not None and not mine.face_down and mine.strength > attacker.attack:
        return None
    plan(p)["book"] = "attacker"
    return book


# --- 5. their summons --------------------------------------------------------------------------------


def _special(card):
    return has(card, SYNCHRO) or has(card, FUSION) or card.name in SPECIAL_ONLY


def rule_bottomless_before_it_is_destroyed(p):
    """A Bottomless Trap Hole that is itself being destroyed is used now."""
    bottomless = act(p, BOTTOMLESS) if p.kind == "Chain" else None
    if bottomless is None or not full(p, bottomless).targeted:
        return None
    return bottomless


def rule_negate_a_summon_that_does_its_harm_at_once(p):
    """A monster that does its harm as it is summoned is stopped at the summon, not after it."""
    summoned = their_summon(p)
    if summoned is None or summoned.name not in HARM_AS_SUMMONED or p.network.kind == "Activate":
        return None
    warning, oppression, judgment = act(p, WARNING), act(p, OPPRESSION), act(p, JUDGMENT)
    if warning is not None and p.life > 2000:
        return warning
    if oppression is not None and p.life > 800 and _special(summoned):
        return oppression
    if judgment is not None and summoned.name in (
        "Trishula, Dragon of the Ice Barrier",
        "Judgment Dragon",
    ):
        return judgment
    return None


def rule_bottomless_on_strong_summons(p):
    """Bottomless Trap Hole on a summoned monster of 1,900 ATK or more that a Trap can take."""
    bottomless = act(p, BOTTOMLESS) if p.kind == "Chain" else None
    summoned = their_summon(p)
    if (
        bottomless is None
        or summoned is None
        or summoned.name in SHRUGS_OFF_TRAPS
        or summoned.name in COMES_BACK
    ):
        return None
    if summoned.attack >= 1900:
        return bottomless
    return None


def rule_warning_on_a_boss(p):
    """Solemn Warning on the summon of a boss monster, with Life Points to spare."""
    warning = act(p, WARNING) if p.kind == "Chain" else None
    summoned = their_summon(p)
    if warning is None or summoned is None or p.life < 4000 or p.network.kind == "Activate":
        return None
    if summoned.name in BOSSES or summoned.attack >= 2600:
        return warning
    return None


def rule_oppression_on_a_boss(p):
    """Royal Oppression negates the Special Summon of a boss monster."""
    oppression = act(p, OPPRESSION) if p.kind == "Chain" else None
    summoned = their_summon(p)
    if oppression is None or summoned is None or p.life <= 2000 or p.network.kind == "Activate":
        return None
    if _special(summoned) and (summoned.name in BOSSES or summoned.attack >= 2600):
        return oppression
    return None


def rule_judgment_on_a_boss_nothing_else_answers(p):
    """Solemn Judgment on a boss monster's summon where no cheaper card of mine answers it."""
    judgment = act(p, JUDGMENT) if p.kind == "Chain" else None
    summoned = their_summon(p)
    if judgment is None or summoned is None or p.network.kind == "Activate":
        return None
    if summoned.name not in (
        "Judgment Dragon",
        "Trishula, Dragon of the Ice Barrier",
        "Archlord Kristya",
        "Master Hyperion",
        DAD,
    ):
        return None
    if any(act(p, name) is not None for name in (WARNING, OPPRESSION, BOTTOMLESS)):
        return None
    if best_attack(p) > summoned.attack:
        return None
    return judgment


def rule_bottomless_kept_from_what_i_beat(p):
    """Bottomless Trap Hole is kept where a monster of mine beats what they summoned and it is
    no Tuner next to another monster."""
    bottomless = act(p, BOTTOMLESS) if p.kind == "Chain" else None
    summoned = their_summon(p)
    if bottomless is None or summoned is None or p.network is not bottomless:
        return None
    if full(p, bottomless).targeted or summoned.attack >= 1800 or summoned.name in BOSSES:
        return None
    if has(summoned, TUNER) and len(p.their_monsters) > 1:
        return None
    if best_attack(p) > summoned.attack:
        return passing(p)
    return None


# --- 6. their cards on the chain ------------------------------------------------------------------


def rule_icarus_when_its_tribute_is_lost_anyway(p):
    """Chain Icarus Attack to the card that takes a Winged Beast of mine: Tribute that one."""
    icarus = act(p, ICARUS) if p.kind == "Chain" else None
    about = link(p)
    if icarus is None or about is None or p.network.kind == "Activate":
        return None
    lost = [card for card in doomed(p) if is_winged(card) and not card.face_down]
    if not lost:
        return None
    targets = [card for card in their_cards(p)]
    if wipes_their_monsters(p):
        targets = [card for card in p.their_backrow if card.face_down or stays(card)]
    if len(targets) < 2:
        return None
    plan(p)["icarus tribute"] = min(lost, key=lambda card: card.attack).name
    return icarus


def rule_icarus_when_it_is_destroyed_itself(p):
    """Chain an Icarus Attack that is being destroyed, where a small Winged Beast pays for it."""
    icarus = act(p, ICARUS) if p.kind == "Chain" else None
    about = link(p)
    if icarus is None or about is None or p.network.kind == "Activate":
        return None
    storm = (
        about.name in ("Heavy Storm", "Giant Trunade")
        and full(p, icarus).location == "SpellTrapZone"
    )
    if not (full(p, icarus).targeted or storm):
        return None
    small = [
        card for card in p.monsters if is_winged(card) and (card.face_down or card.attack <= 1400)
    ]
    live = [
        card
        for card in their_cards(p)
        if card.location == "MonsterZone" or card.face_down or stays(card)
    ]
    if not small or len(live) < 2:
        return None
    return icarus


def rule_book_dodges_their_removal(p):
    """Chain Book of Moon to the card that takes my best monster face-up and misses it face-down."""
    book = act(p, BOOK) if p.kind == "Chain" else None
    about = link(p)
    if (
        book is None
        or about is None
        or about.name not in ESCAPED_FACE_DOWN
        or p.network.kind == "Activate"
    ):
        return None
    lost = [
        card
        for card in doomed(p)
        if not card.face_down and (card.attack >= 1700 or has(card, SYNCHRO))
    ]
    if about.name in ("Mind Control", "Brain Control", "Enemy Controller", GALE):
        lost = [
            card
            for card in p.monsters
            if card.targeted and not card.face_down and card.attack >= 1700
        ]
    if not lost:
        return None
    best = strongest(lost)
    plan(p)["book"] = ("mine", best.name)
    return book


def rule_typhoon_when_it_is_destroyed_itself(p):
    """Chain a Mystical Space Typhoon that is being destroyed, onto a card of theirs that stays."""
    typhoon = act(p, TYPHOON) if p.kind == "Chain" else None
    about = link(p)
    if typhoon is None or about is None or p.network.kind == "Activate":
        return None
    storm = (
        about.name in ("Heavy Storm", "Giant Trunade")
        and full(p, typhoon).location == "SpellTrapZone"
    )
    if not (full(p, typhoon).targeted or storm):
        return None
    if not any(card.face_down or stays(card) for card in p.their_backrow):
        return None
    return typhoon


def rule_typhoon_answers_a_card_that_must_stay(p):
    """Chain Mystical Space Typhoon to Call of the Haunted or Premature Burial: off the field,
    they bring nothing back."""
    typhoon = act(p, TYPHOON) if p.kind == "Chain" else None
    about = link(p)
    if typhoon is None or about is None or p.network.kind == "Activate":
        return None
    if about.name not in ("Call of the Haunted", "Premature Burial", "Safe Zone"):
        return None
    plan(p)["typhoon"] = about.name
    return typhoon


def rule_judgment_on_what_wipes_my_field(p):
    """Solemn Judgment on the Spell or Trap that takes two cards of mine or more."""
    judgment = act(p, JUDGMENT) if p.kind == "Chain" else None
    about = link(p)
    if judgment is None or about is None or p.network.kind == "Activate":
        return None
    if about.name in ("Heavy Storm", "Giant Trunade"):
        lost = len(p.backrow) - 1
    elif about.name in (DARK_HOLE, "Torrential Tribute", MIRROR, "Lightning Vortex"):
        lost = len(doomed(p))
    else:
        return None
    return judgment if lost >= 2 else None


def rule_judgment_not_on_small_things(p):
    """Half the Life Points are not paid to stop a card that takes nothing of mine."""
    judgment = act(p, JUDGMENT) if p.kind == "Chain" else None
    if judgment is None or p.network is not judgment:
        return None
    about = link(p)
    small = {
        DUALITY,
        "Upstart Goblin",
        "Reinforcement of the Army",
        "Solar Recharge",
        "Charge of the Light Brigade",
        "Gold Sarcophagus",
        "Pot of Avarice",
        "Allure of Darkness",
        "Foolish Burial",
    }
    if about is not None and about.name in small and p.life >= 4000:
        return passing(p)
    return None


def rule_crow_on_what_they_reach_for(p):
    """D.D. Crow banishes the card in their Graveyard that their card is about to use."""
    crow = act(p, CROW) if p.kind == "Chain" else None
    about = link(p)
    if crow is None or about is None or p.network.kind == "Activate":
        return None
    if not any(card.targeted for card in p.their_graveyard):
        return None
    plan(p)["crow"] = True
    return crow


def rule_oppression_on_a_revival(p):
    """Royal Oppression negates Monster Reborn and Call of the Haunted."""
    oppression = act(p, OPPRESSION) if p.kind == "Chain" else None
    about = link(p)
    if oppression is None or about is None or p.life <= 2000 or p.network.kind == "Activate":
        return None
    if about.name in (REBORN, "Call of the Haunted", "Premature Burial"):
        return oppression
    return None


# --- 7. windows with nothing on the chain ----------------------------------------------------------


def rule_typhoon_at_the_end_of_their_turn(p):
    """A set Mystical Space Typhoon is played in their End Phase on a card they have set."""
    if (
        p.kind != "Chain"
        or p.my_turn
        or p.phase != "End"
        or p.chain
        or p.network.kind == "Activate"
    ):
        return None
    typhoon = act(p, TYPHOON)
    if typhoon is None or not any(card.face_down for card in p.their_backrow):
        return None
    return typhoon


def rule_typhoon_with_an_empty_hand(p):
    """With no card left in hand, a Mystical Space Typhoon takes a card they have set."""
    if p.kind != "Chain" or p.chain or p.hand or p.network.kind == "Activate":
        return None
    typhoon = act(p, TYPHOON)
    if typhoon is None or not any(card.face_down for card in p.their_backrow):
        return None
    return typhoon


# --- 8. my Main Phase: the order of plays -----------------------------------------------------------


def _first(p, *kinds):
    """Whether the network's first choice is of one of these kinds."""
    return p.network.kind in kinds


def rule_typhoon_removes_a_floodgate(p):
    """A card of theirs that holds my deck down is destroyed before anything else is played."""
    if p.kind != "Idle" or p.phase != "Main1":
        return None
    typhoon = act(p, TYPHOON)
    held = [
        card
        for card in p.their_backrow
        if not card.face_down and card.name in FLOODGATES and card.name != "Call of the Haunted"
    ]
    if typhoon is None or not held:
        return None
    plan(p)["typhoon"] = held[0].name
    return typhoon


def rule_whirlwind_before_the_summon(p):
    """Black Whirlwind goes down before the Normal Summon it searches from."""
    if p.kind != "Idle" or p.summon_used:
        return None
    whirlwind = act(p, WHIRLWIND)
    if whirlwind is None or not _first(p, "NormalSummon") or not is_bw(p.network.card):
        return None
    return whirlwind


def rule_whirlwind_played_not_set(p):
    """Black Whirlwind is played face-up, not set."""
    if p.kind != "Idle" or not _first(p, "SetSpellTrap") or not p.network.names(WHIRLWIND):
        return None
    return act(p, WHIRLWIND)


def rule_duality_first_on_the_opening_turn(p):
    """On the first turn Pot of Duality is played before the summon and the sets."""
    if (
        p.kind != "Idle"
        or p.turn != 1
        or not _first(p, "NormalSummon", "SetMonster", "SetSpellTrap")
    ):
        return None
    return act(p, DUALITY)


def rule_duality_before_ending(p):
    """A Pot of Duality that can still be played is played before the turn ends."""
    if p.kind != "Idle":
        return None
    if _first(p, "EndTurn") or (_first(p, "SetSpellTrap") and p.network.names(DUALITY)):
        return act(p, DUALITY)
    return None


def rule_allure_before_the_summon(p):
    """Allure of Darkness draws before the Normal Summon, with two DARK monsters in hand."""
    if p.kind != "Idle" or not _first(
        p, "NormalSummon", "SetMonster", "SetSpellTrap", "EndTurn", "EnterBattle"
    ):
        return None
    darks = [card for card in p.hand if has(card, MONSTER) and is_dark(card)]
    if len(darks) < 2:
        return None
    return act(p, ALLURE)


def rule_feathers_before_ending(p):
    """Cards for Black Feathers is played before the turn ends, with a Blackwing to spare."""
    if p.kind != "Idle" or not _first(p, "EndTurn"):
        return None
    wings = [card for card in p.hand if is_bw(card)]
    if len(wings) < 2 and not in_hand(p, VAYU):
        return None
    return act(p, FEATHERS)


def _unbeaten(p):
    """Their face-up monsters that none of my monsters ready to attack destroys in battle."""
    mine = ready(p)
    return [
        wall
        for wall in up(p.their_monsters)
        if not any(outcome(card, wall, kaluts(p, card)) > 0 for card in mine)
    ]


def rule_gale_joins_against_a_wall(p):
    """Gale is Special Summoned where a monster of theirs stands that none of mine beats."""
    if p.kind != "Idle" or p.phase != "Main1" or not _first(p, "EnterBattle", "EndTurn"):
        return None
    gale = p.find("SpecialSummon", GALE)
    if gale is None or not _unbeaten(p):
        return None
    return gale


def rule_gale_halves_before_battle(p):
    """Gale halves a monster none of mine beats before the Battle Phase."""
    if p.kind != "Idle" or p.phase != "Main1" or not _first(p, "EnterBattle", "EndTurn"):
        return None
    gale = act(p, GALE)
    if gale is None or full(p, gale).location != "MonsterZone" or not _unbeaten(p):
        return None
    return gale


def rule_vayu_summons_from_the_graveyard(p):
    """Vayu's Synchro Summon from the Graveyard is made before the battle or the end of the turn."""
    if p.kind != "Idle" or not _first(p, "EnterBattle", "EndTurn"):
        return None
    vayu = act(p, VAYU)
    if vayu is None or full(p, vayu).location != "Graveyard":
        return None
    if any(card.name == OPPRESSION and not card.face_down for card in p.their_backrow):
        return None
    darks = sum(1 for card in p.graveyard if is_dark(card))
    if in_hand(p, DAD) and darks == 3:
        return None
    return vayu


def rule_dark_armed_is_summoned(p):
    """Dark Armed Dragon is Special Summoned when it can be."""
    if p.kind != "Idle" or not _first(p, "EnterBattle", "EndTurn"):
        return None
    return p.find("SpecialSummon", DAD)


def rule_dark_armed_clears_the_way(p):
    """Dark Armed Dragon destroys a set card or a monster it cannot beat before it attacks."""
    if p.kind != "Idle" or p.phase != "Main1" or not _first(p, "EnterBattle"):
        return None
    dragon = act(p, DAD)
    if dragon is None or full(p, dragon).location != "MonsterZone":
        return None
    hidden = any(card.face_down for card in their_cards(p))
    wall = any(card.strength >= 2800 for card in up(p.their_monsters))
    return dragon if hidden or wall else None


def rule_sirocco_breaks_a_wall(p):
    """Sirocco gathers the Blackwings' ATK in one of them where none beats their monster alone
    and the one that gathers it does."""
    if p.kind != "Idle" or p.phase != "Main1" or not _first(p, "EnterBattle", "EndTurn"):
        return None
    sirocco = act(p, SIROCCO)
    walls = _unbeaten(p)
    if sirocco is None or full(p, sirocco).location != "MonsterZone" or not walls:
        return None
    if len(walls) < len(p.their_monsters):
        return None  # another monster of theirs falls to a single attack: the network's call
    wings = [card for card in up(p.monsters) if is_bw(card)]
    total = sum(card.attack for card in wings) + sum(
        card.attack for card in up(p.their_monsters) if is_bw(card)
    )
    wall = max(walls, key=lambda card: card.strength)
    if total <= wall.strength:
        return None
    return sirocco


def rule_book_opens_the_way(p):
    """Book of Moon turns down a monster none of mine beats face-up and one of mine beats face-down."""
    if (
        p.kind != "Idle"
        or p.phase != "Main1"
        or p.turn < 2
        or not _first(p, "EnterBattle", "EndTurn")
    ):
        return None
    book = act(p, BOOK)
    mine = ready(p)
    if book is None or not mine or any(card.face_down for card in p.their_monsters):
        return None
    for wall in sorted(_unbeaten(p), key=lambda card: -card.attack):
        if not wall.in_attack or wall.name in FLIPS:
            continue
        if any(card.attack > wall.defense for card in mine):
            plan(p)["book"] = ("theirs", wall.name)
            plan(p)["booked"] = wall.defense
            return book
    return None


def rule_enter_battle_after_the_book(p):
    """With their monster turned down by Book of Moon, the Battle Phase is entered."""
    if p.kind != "Idle" or p.phase != "Main1" or "booked" not in plan(p):
        return None
    if sum(1 for card in p.their_monsters if card.face_down) != 1:
        return None
    if not any(card.attack > plan(p)["booked"] for card in ready(p)):
        return None
    return p.find("EnterBattle")


def rule_set_traps_before_ending(p):
    """A Trap, a Book of Moon or a Mystical Space Typhoon in hand is set before the turn ends,
    up to three set cards."""
    if p.kind != "Idle" or not _first(p, "EndTurn") or len(p.backrow) >= 3:
        return None
    sets = [
        choice
        for choice in p.choices
        if choice.kind == "SetSpellTrap" and choice.card.name in MY_TRAPS + (BOOK, TYPHOON)
    ]
    return likeliest(sets)


def rule_enter_battle_with_a_winning_attack(p):
    """The Battle Phase is entered where an attack of mine is free or wins its battle."""
    if p.kind != "Idle" or p.phase != "Main1" or p.turn < 2 or not _first(p, "EndTurn"):
        return None
    mine = ready(p)
    if not mine:
        return None
    if not p.their_monsters or any(
        outcome(card, wall) == 1 for card in mine for wall in up(p.their_monsters)
    ):
        return p.find("EnterBattle")
    return None


def rule_small_monsters_turn_to_defense(p):
    """Before the turn ends, a monster weaker than their strongest attacker turns to Defense
    Position, unless Kalut in hand covers it."""
    if p.kind != "Idle" or not _first(p, "EndTurn"):
        return None
    threat = strongest(attackers(p.their_monsters))
    if threat is None:
        return None
    turned = []
    for choice in p.choices:
        if choice.kind != "ChangePosition":
            continue
        card = full(p, choice)
        if card.face_down or not card.in_attack or card.attack >= threat.attack:
            continue
        if is_bw(card) and in_hand(p, KALUT) and card.attack + 1400 > threat.attack:
            continue
        turned.append(choice)
    return min(turned, key=lambda choice: full(p, choice).attack, default=None)


# --- 9. the Extra Deck ----------------------------------------------------------------------------------


def rule_armor_master_over_black_rose(p):
    """Of the Level 7 Synchros, Armor Master unless Black Rose Dragon's wipe is wanted."""
    if p.kind != "Idle" or not _first(p, "SpecialSummon") or not p.network.names(BLACK_ROSE):
        return None
    if len(their_cards(p)) > len(p.monsters) + len(p.backrow):
        return None
    return p.find("SpecialSummon", ARMOR_MASTER)


def rule_brionac_over_armed_wing_against_a_wall(p):
    """Of the Level 6 Synchros, Brionac where a monster stands that Armed Wing does not beat."""
    if p.kind != "Idle" or not _first(p, "SpecialSummon") or not p.network.names(ARMED_WING):
        return None
    if not p.hand:
        return None
    wall = any(card.strength >= (2300 if card.in_attack else 2800) for card in up(p.their_monsters))
    return p.find("SpecialSummon", BRIONAC) if wall else None


def rule_catastor_against_what_is_too_strong(p):
    """Of the Level 5 Synchros, Catastor where a monster that is not DARK out-fights mine."""
    if p.kind != "Idle" or not _first(p, "SpecialSummon") or not p.network.names(ANDROID):
        return None
    wall = any(card.strength >= 2400 and not is_dark(card) for card in up(p.their_monsters))
    return p.find("SpecialSummon", CATASTOR) if wall else None


# --- 10. picks: Tributes, targets, searches ----------------------------------------------------------


def rule_icarus_tributes_what_is_lost(p):
    """Icarus Attack's Tribute is the Winged Beast that is being lost anyway."""
    if not selecting(p, "Release", ICARUS):
        return None
    lost, named = doomed(p), plan(p).get("icarus tribute")
    picks = [
        choice
        for choice in toggles(p)
        if full(p, choice) in lost
        or full(p, choice).attacked
        or (named and choice.card.name == named)
    ]
    return min(picks, key=lambda choice: full(p, choice).attack, default=None)


def rule_icarus_tributes_the_smallest(p):
    """Otherwise Icarus Attack's Tribute is the smallest Winged Beast, never a Synchro before another."""
    if not selecting(p, "Release", ICARUS):
        return None
    return min(
        toggles(p),
        key=lambda choice: (has(full(p, choice), SYNCHRO), full(p, choice).attack, -choice.chance),
        default=None,
    )


def rule_icarus_destroys_the_attacker(p):
    """Icarus Attack played on an attack destroys the attacker first."""
    if not selecting(p, "Destroy", ICARUS):
        return None
    return next(
        (choice for choice in toggles(p) if full(p, choice).attacking and not choice.card.mine),
        None,
    )


def _better_worth(p):
    """The pick of most worth, where the network's own is of less."""
    picks = toggles(p)
    if not picks or p.network.kind != "Toggle":
        return None
    best = max(worth(p, choice) for choice in picks)
    if worth(p, p.network) >= best:
        return None
    return top(picks, lambda choice: worth(p, choice))


def rule_icarus_destroys_what_matters(p):
    """Icarus Attack destroys a boss, an attacker or a card that stays before a small monster."""
    return _better_worth(p) if selecting(p, "Destroy", ICARUS) else None


def rule_typhoon_destroys_what_was_planned(p):
    """Mystical Space Typhoon destroys the card it was played for."""
    name = plan(p).get("typhoon") if selecting(p, "Destroy", TYPHOON) else None
    if name is None:
        return None
    return next(
        (choice for choice in toggles(p) if choice.card.name == name and not choice.card.mine), None
    )


def rule_typhoon_destroys_what_matters(p):
    """Mystical Space Typhoon destroys a card that holds my deck down before a set card."""
    return _better_worth(p) if selecting(p, "Destroy", TYPHOON) else None


def rule_dark_armed_destroys_what_it_cannot_beat(p):
    """Dark Armed Dragon destroys what it cannot beat in battle, then set cards, then the rest."""
    if not selecting(p, "Destroy", DAD) or p.network.kind != "Toggle":
        return None

    def value(choice):
        card = full(p, choice)
        if card.mine:
            return -1
        if card.location == "MonsterZone" and not card.face_down:
            return 4 if card.strength >= 2800 or card.name in SHRUGS_OFF_TRAPS else 1
        return worth(p, choice) + (1 if card.face_down and card.location == "SpellTrapZone" else 0)

    picks = toggles(p)
    if value(p.network) >= max(value(choice) for choice in picks):
        return None
    return top(picks, value)


KEPT_IN_THE_GRAVEYARD = {
    VAYU: 9,
    ARMOR_MASTER: 8,
    ARMED_WING: 8,
    SILVERWIND: 8,
    SIROCCO: 6,
    SHURA: 5,
    BORA: 5,
    GALE: 4,
    KALUT: 3,
    BLIZZARD: 2,
    CROW: 1,
}


def rule_dark_armed_banishes_what_is_of_no_use(p):
    """Dark Armed Dragon's cost is the DARK monster the Graveyard needs least: Vayu and its
    partners are kept."""
    if not selecting(p, "Banish", DAD) or p.network.kind != "Toggle":
        return None

    def kept(choice):
        return KEPT_IN_THE_GRAVEYARD.get(choice.card.name, 5)

    picks = toggles(p)
    least = min(kept(choice) for choice in picks)
    if kept(p.network) <= least + 2:
        return None
    return top(picks, lambda choice: -kept(choice))


def rule_book_targets_what_was_planned(p):
    """Book of Moon turns down the monster it was played for."""
    aim = plan(p).get("book") if selecting(p, "Target", BOOK) else None
    if aim is None:
        return None
    picks = toggles(p)
    if aim == "attacker":
        return next(
            (choice for choice in picks if full(p, choice).attacking and not choice.card.mine), None
        )
    whose, name = aim
    return next(
        (
            choice
            for choice in picks
            if choice.card.mine == (whose == "mine") and choice.card.name == name
        ),
        None,
    )


def rule_reborn_takes_the_strongest(p):
    """Monster Reborn does not take a small monster while a boss lies in a Graveyard."""
    if not selecting(p, "SpecialSummon", REBORN) or p.network.kind != "Toggle":
        return None
    picks = toggles(p)
    if full(p, p.network).attack >= 1800:
        return None
    best = top(picks, lambda choice: full(p, choice).attack)
    return best if full(p, best).attack >= 2300 else None


def rule_whirlwind_fetches_gale_against_a_wall(p):
    """Black Whirlwind fetches Gale where a monster stands that none of mine beats."""
    if not selecting(p, "AddToHand", WHIRLWIND):
        return None
    gale = next((choice for choice in toggles(p) if choice.card.name == GALE), None)
    walls = [
        wall
        for wall in up(p.their_monsters)
        if not any(outcome(card, wall) > 0 for card in attackers(p.monsters))
    ]
    if gale is None or not walls:
        return None
    wall = max(walls, key=lambda card: card.strength)
    return gale if wall.strength // 2 < best_attack(p) else None


def rule_duality_takes_whirlwind(p):
    """Pot of Duality takes Black Whirlwind while the Normal Summon of a Blackwing is still to come."""
    if not selecting(p, "AddToHand", DUALITY) or p.summon_used:
        return None
    if any(card.name == WHIRLWIND for card in p.backrow + p.hand):
        return None
    if not any(is_bw(card) and card.name not in (VAYU, BLIZZARD) for card in p.hand):
        return None
    return next((choice for choice in toggles(p) if choice.card.name == WHIRLWIND), None)


def rule_duality_takes_a_monster_when_none(p):
    """Pot of Duality takes a Blackwing to summon where the hand and the field hold no monster."""
    if not selecting(p, "AddToHand", DUALITY) or p.monsters:
        return None
    if any(has(card, MONSTER) and card.name not in (CROW, DAD) for card in p.hand):
        return None
    order = (SHURA, BORA, SIROCCO, KALUT, GALE, BLIZZARD)
    picks = [choice for choice in toggles(p) if choice.card.name in order]
    if not picks or p.network in picks:
        return None
    return min(picks, key=lambda choice: order.index(choice.card.name))


def rule_allure_banishes_vayu(p):
    """Allure of Darkness banishes Vayu, of no use in the hand, before a monster that is."""
    if not selecting(p, "Banish", ALLURE):
        return None
    return next((choice for choice in toggles(p) if choice.card.name == VAYU), None)


def rule_feathers_banishes_the_spare(p):
    """Cards for Black Feathers banishes Vayu, or a Blizzard with nothing to revive, first."""
    if not selecting(p, "Banish", FEATHERS):
        return None
    picks = toggles(p)
    vayu = next((choice for choice in picks if choice.card.name == VAYU), None)
    if vayu is not None:
        return vayu
    if any(is_bw(card) and 0 < card.level <= 4 for card in p.graveyard):
        return None
    return next((choice for choice in picks if choice.card.name == BLIZZARD), None)


def rule_gale_halves_what_stands_in_the_way(p):
    """Gale halves a monster none of mine beats, not one that falls in battle already."""
    if not selecting(p, "FaceUp", GALE) or p.network.kind != "Toggle":
        return None
    mine = attackers(p.monsters)

    def beaten(choice):
        return any(outcome(card, full(p, choice)) > 0 for card in mine)

    if not beaten(p.network):
        return None
    walls = [choice for choice in toggles(p) if not choice.card.mine and not beaten(choice)]
    return top(walls, lambda choice: full(p, choice).strength)


def rule_sirocco_gathers_in_the_one_that_pierces(p):
    """Sirocco's ATK goes to Bora against a Defense Position monster, to Shura otherwise."""
    if not selecting(p, "FaceUp", SIROCCO):
        return None
    walls = up(p.their_monsters)
    if not walls:
        return None
    wall = max(walls, key=lambda card: card.strength)
    order = (BORA, ARMED_WING, SHURA) if not wall.in_attack else (SHURA, BORA, SIROCCO)
    picks = [
        choice for choice in toggles(p) if choice.card.name in order and full(p, choice).can_attack
    ]
    if not picks or p.network in picks:
        return None
    return min(picks, key=lambda choice: order.index(choice.card.name))


def rule_crow_banishes_what_they_reach_for(p):
    """D.D. Crow banishes the card their card targets."""
    if not selecting(p, "Banish", CROW):
        return None
    return next(
        (choice for choice in toggles(p) if full(p, choice).targeted and not choice.card.mine), None
    )


def rule_defense_when_outclassed(p):
    """A monster summoned when it cannot attack this turn comes in Defense Position if their
    strongest attacker out-fights it."""
    if p.kind != "Position" or (p.my_turn and p.phase not in ("Main2", "End")):
        return None
    card = acting(p)
    attack = card.attack if card is not None else (PRINTED.get(subject(p)) or (0, 0))[1]
    threat = strongest(attackers(p.their_monsters))
    if threat is None or threat.attack < attack:
        return None
    return p.find("PositionFaceUpDefense")


# --- 11. my Battle Phase -------------------------------------------------------------------------------


def rule_attack_what_was_turned_down(p):
    """The monster turned down by Book of Moon is attacked by the weakest of mine that destroys it."""
    if p.kind != "Battle" or "booked" not in plan(p):
        return None
    if sum(1 for card in p.their_monsters if card.face_down) != 1:
        return None
    able = [
        choice
        for choice in p.choices
        if choice.kind == "Attack" and full(p, choice).attack > plan(p)["booked"]
    ]
    return min(able, key=lambda choice: full(p, choice).attack, default=None)


def rule_target_what_was_turned_down(p):
    """Its target is the monster turned down."""
    if not selecting(p, "AttackTarget") or "booked" not in plan(p):
        return None
    mine = acting(p)
    down = [choice for choice in toggles(p) if full(p, choice).face_down]
    if mine is None or len(down) != 1 or mine.attack <= plan(p)["booked"]:
        return None
    return down[0]


def rule_shura_attacks_first(p):
    """Shura attacks before the others where it destroys a monster: what it summons attacks too."""
    if p.kind != "Battle" or not _first(p, "Attack") or p.network.names(SHURA):
        return None
    shura = p.find("Attack", SHURA)
    if shura is None:
        return None
    mine = full(p, shura)
    if any(outcome(mine, wall) == 1 for wall in up(p.their_monsters)):
        return shura
    return None


def rule_winning_attacks_are_taken(p):
    """The Battle Phase is not left while a monster of mine destroys one of theirs in battle."""
    if p.kind != "Battle" or _first(p, "Attack"):
        return None
    walls = up(p.their_monsters)
    able = [
        choice
        for choice in p.choices
        if choice.kind == "Attack" and any(outcome(full(p, choice), wall) == 1 for wall in walls)
    ]
    return min(able, key=lambda choice: full(p, choice).attack, default=None)


def rule_strongest_monster_an_attacker_beats(p):
    """An attacker takes the strongest monster it destroys where no other of mine could."""
    if not selecting(p, "AttackTarget") or p.network.kind != "Toggle":
        return None
    mine = acting(p)
    if mine is None:
        return None
    others = [card for card in ready(p) if card is not mine]
    chosen = full(p, p.network)
    if chosen.face_down or outcome(mine, chosen) != 1:
        return None
    better = [
        choice
        for choice in toggles(p)
        if not full(p, choice).face_down
        and outcome(mine, full(p, choice)) == 1
        and full(p, choice).strength > chosen.strength
        and not any(outcome(card, full(p, choice)) == 1 for card in others)
        and any(outcome(card, chosen) == 1 for card in others)
    ]
    return top(better, lambda choice: full(p, choice).strength)


# --- a rule that fails answers nothing ------------------------------------------------------------------

FAILED = {}


def _guarded(name, rule):
    def guarded(p):
        try:
            return rule(p)
        except Exception as error:  # noqa: BLE001  a rule that fails leaves the decision to the next
            if name not in FAILED:
                import sys
                import traceback

                FAILED[name] = repr(error)
                print(f"{name} failed: {error!r}\n{traceback.format_exc()}", file=sys.stderr)
            return None

    guarded.__doc__ = rule.__doc__
    guarded.__name__ = name
    return guarded


for _name, _rule in list(globals().items()):
    if _name.startswith("rule_") and callable(_rule):
        globals()[_name] = _guarded(_name, _rule)
