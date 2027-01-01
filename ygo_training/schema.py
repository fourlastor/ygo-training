"""The arrays the policy reads, described: their names, types and shapes,
the limits and vocabularies they obey, and the canonical description a
checkpoint records.

The arrays are built by the crates of ``native/ygo-model-input``
(``input/src/pack.rs``), the one definition of the model's input: for the
duels of the library's pool, and for any decision the library is handed
(``Environment.pack``, ``Environment.batch``).  Python builds none of them.
What is here tells the model how wide its inputs are, and a checkpoint
which input it was trained on, without relying on a Python class or a
version number; ``tests/test_packed.py`` holds it to what the library
builds.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

# Cards a seat can be shown at once: both hands, fields, Graveyards and
# banished piles, and its own Extra Deck.
MAX_CARDS = 160
MAX_HISTORY = 32
MAX_ACTION_MEMBERS = 64
CARD_COMPONENT_VOCAB = 1 << 16
LOCATION_VOCAB = 16
POSITION_VOCAB = 16
PHASE_VOCAB = 16
DECISION_KIND_VOCAB = 16
HINT_VOCAB = 32
ACTION_KIND_VOCAB = 32

# What is known of one card where it lies, beside its printed data.
CARD_STATUS = (
    "known",
    "level",
    "can_attack",
    "battles",
    "counters",
    "coin_tails",
    "coin_heads",
    "selected",
    "attacking",
    "attacked",
    "event",
    "chained",
    "targeted",
)
CARD_STATUS_COUNT = len(CARD_STATUS)

# The cards a decision is about, each in a slot of its own.
CONTEXT_SLOTS = (
    "chain_last",
    "chain_previous",
    "attacker",
    "attack_target",
    "event",
    "subject",
    "acting",
)
CONTEXT_COUNT = len(CONTEXT_SLOTS)

SCALARS = (
    "own_life_points",
    "opponent_life_points",
    "turn",
    "chain_length",
    "opponent_hand",
    "own_deck",
    "opponent_deck",
    "bias",
    "turn_player",
    "own_extra",
    "opponent_extra",
    "own_hand",
    "own_graveyard",
    "opponent_graveyard",
    "own_banished",
    "opponent_banished",
    "summon_used",
    "minimum",
    "maximum",
    "forced",
    "triggers",
    "coin_heads",
    "coin_tails",
    "step",
)
SCALAR_COUNT = len(SCALARS)

ACTION_SCALARS = (
    "has_card",
    "required",
    "value_low",
    "value_high",
    "members",
    "effect_index",
    "names_an_effect",
    "bias",
)
ACTION_SCALAR_COUNT = len(ACTION_SCALARS)

HISTORY_SCALARS = ("effect_index", "bias")
HISTORY_SCALAR_COUNT = len(HISTORY_SCALARS)

# A card's printed data, from its row of the card database: its kind,
# attribute, race, level and up to four set codes; then ATK, DEF, and
# independent monster, Spell and Trap subtype flags.
CATEGORY_COUNT = 8
NUMERIC_COUNT = 17

# What else a player can tell, from format 21, of a seat shown it (``full``,
# `TrainerConfig.seat_view`): what was done to each card and by it since it
# came to lie where it does, and what each holds to; which of a card's effects
# a link of the chain or a question names, and what an answer declares; and
# what a player keeps in mind, a row a note: the effects activated this turn,
# words and numbers shown on a card or a player, declarations and rolls. The
# library packs it in arrays of its own, after the others, and gives such a
# decision each card once (`TOLD_ARRAY_SCHEMA`).
CARD_FACTS = (
    "came_this_turn",
    "turns",
    "set",
    "normal_summoned",
    "special_summoned",
    "flip_summoned",
    "summoned_this_turn",
    "turned_this_turn",
    "negated",
    "materials",
    "cards_on_it",
    "on_a_card",
    "effects_used",
    "foreign",
    "seen",
    "changed",
    "words",
    "turns_counted",
)
CARD_FACT_COUNT = len(CARD_FACTS)
MAX_NOTES = 32
NOTE_SCALARS = (
    "on_the_chain",
    "link",
    "negated",
    "value_small",
    "value_large",
    "notes_since",
)
NOTE_SCALAR_COUNT = len(NOTE_SCALARS)
TOLD_SCALARS = ("own_activations", "opponent_activations", "sum_small", "sum_large", "sum_exact")
TOLD_SCALAR_COUNT = len(TOLD_SCALARS)
NOTE_KIND_VOCAB = 16
# None, then a card's effects by their place among its strings, the last for
# the sixteenth and any after it.
EFFECT_VOCAB = 17
# None, then the engine's own strings by number, the races and the attributes
# by their bits, and numbers (`option` in ``input/src/pack.rs``).
OPTION_VOCAB = 1 + 2048 + 64 + 32 + 128

# Version 2 is built from the view of a ygo-policies seat: what a pilot is
# given at the same decision, with players relative to the seat.  Version 3
# (2026-10-16) is version 2 without the two deck lists, which a copy was
# found to play as well without (experiments/2026-10-15-without-deck-lists.md).
POLICY_INPUT_SCHEMA_VERSION = 3


def _array(dtype: str, *shape: int | str) -> dict[str, Any]:
    return {"dtype": dtype, "shape": list(shape)}


# What every card of the input is made of, by the ends of its arrays' names.
CARD_ARRAYS = ("card", "location", "position", "controller", "categories", "numeric", "status")
# The parts of the input in which a question or an answer names a card.
NAMING = ("context", "action", "action_member")


def _cards(prefix: str, *shape: int | str) -> dict[str, dict[str, Any]]:
    """A card where it lies: what every card of the input is made of."""
    return {
        f"{prefix}card": _array("int64", *shape),
        f"{prefix}location": _array("int64", *shape),
        f"{prefix}position": _array("int64", *shape),
        f"{prefix}controller": _array("int64", *shape),
        f"{prefix}categories": _array("int64", *shape, CATEGORY_COUNT),
        f"{prefix}numeric": _array("float32", *shape, NUMERIC_COUNT),
        f"{prefix}status": _array("float32", *shape, len(CARD_STATUS)),
    }


PACKED_ARRAY_SCHEMA: dict[str, dict[str, Any]] = {
    "state_length": _array("int64", 1),
    **_cards("state_", "cards"),
    **_cards("context_", len(CONTEXT_SLOTS)),
    "context_mask": _array("bool", len(CONTEXT_SLOTS)),
    "phase": _array("int64", 1),
    "decision_kind": _array("int64", 1),
    "decision_hint": _array("int64", 1),
    "scalars": _array("float32", len(SCALARS)),
    "action_kind": _array("int64", "actions"),
    **_cards("action_", "actions"),
    "action_scalars": _array("float32", "actions", len(ACTION_SCALARS)),
    **_cards("action_member_", "actions", "members"),
    "action_member_value": _array("int64", "actions", "members"),
    "action_member_order": _array("float32", "actions", "members"),
    "action_member_mask": _array("bool", "actions", "members"),
    "history_card": _array("int64", "history"),
    "history_location": _array("int64", "history"),
    "history_kind": _array("int64", "history"),
    "history_scalars": _array("float32", "history", len(HISTORY_SCALARS)),
    "history_length": _array("int64", 1),
}


def _named_by_place(schema: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The arrays of ``schema`` with, in place of those of each card that a
    question or an answer names, one of its place."""
    cards = {f"{part}_{name}": (part, name) for part in NAMING for name in CARD_ARRAYS}
    placed = {}
    for key, spec in schema.items():
        part, name = cards.get(key, (None, None))
        if part is None:
            placed[key] = spec
        elif name == "card":
            placed[f"{part}_place"] = spec
    return placed


# The arrays of a decision whose seat is shown all a player can tell. Each of
# its cards is given once: a place is a row of the state's cards counted from
# 1, or below zero, counted from 1 as well, of the cards named that are none of
# those, known by their code alone, and 0 none. ``hold_card`` and ``hold_host``
# are the places of each card that lies under another or holds to it, and of
# that other.
TOLD_ARRAY_SCHEMA: dict[str, dict[str, Any]] = {
    **_named_by_place(PACKED_ARRAY_SCHEMA),
    "state_fact": _array("float32", "cards", len(CARD_FACTS)),
    "hold_card": _array("int64", "holds"),
    "hold_host": _array("int64", "holds"),
    **_cards("named_", "named"),
    "named_length": _array("int64", 1),
    "context_effect": _array("int64", len(CONTEXT_SLOTS)),
    "action_option": _array("int64", "actions"),
    "told_scalars": _array("float32", len(TOLD_SCALARS)),
    "note_kind": _array("int64", "notes"),
    "note_controller": _array("int64", "notes"),
    "note_card": _array("int64", "notes"),
    "note_location": _array("int64", "notes"),
    "note_effect": _array("int64", "notes"),
    "note_option": _array("int64", "notes"),
    "note_scalars": _array("float32", "notes", len(NOTE_SCALARS)),
    "note_length": _array("int64", 1),
}


def canonical_schema_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def schema_digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_schema_json(value).encode("utf8")).hexdigest()


def _arrays(schema: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        key: {"dtype": spec["dtype"], "shape": list(spec["shape"])} for key, spec in schema.items()
    }


def packed_policy_input_schema() -> dict[str, Any]:
    """Return the representation-independent packed-array contract."""

    return {
        "schema_version": POLICY_INPUT_SCHEMA_VERSION,
        "arrays": _arrays(PACKED_ARRAY_SCHEMA),
        "fields": {
            "card_status": list(CARD_STATUS),
            "context": list(CONTEXT_SLOTS),
            "scalars": list(SCALARS),
            "action_scalars": list(ACTION_SCALARS),
            "history_scalars": list(HISTORY_SCALARS),
        },
        "limits": {
            "cards": MAX_CARDS,
            "history": MAX_HISTORY,
            "action_members": MAX_ACTION_MEMBERS,
        },
        "vocabularies": {
            "card_component": CARD_COMPONENT_VOCAB,
            "action_kind": ACTION_KIND_VOCAB,
            "decision_kind": DECISION_KIND_VOCAB,
            "hint": HINT_VOCAB,
            "location": LOCATION_VOCAB,
            "position": POSITION_VOCAB,
            "phase": PHASE_VOCAB,
        },
        "invariants": {
            "source": "the view of a ygo-policies seat",
            "players": "relative to the seat",
            "hidden_card_identity": "absent",
            "zone_number": "absent",
            "combat_values": "current, feature-specific-normalization",
        },
    }


def packed_policy_input_schema_digest() -> str:
    return schema_digest(packed_policy_input_schema())


def told_policy_input_schema() -> dict[str, Any]:
    """The arrays a seat shown all a player can tell is given: described apart
    from the others, whose description every checkpoint before format 21
    holds."""

    return {
        "arrays": _arrays(TOLD_ARRAY_SCHEMA),
        "fields": {
            "card_facts": list(CARD_FACTS),
            "note_scalars": list(NOTE_SCALARS),
            "told_scalars": list(TOLD_SCALARS),
        },
        "limits": {"notes": MAX_NOTES},
        "vocabularies": {
            "note_kind": NOTE_KIND_VOCAB,
            "effect": EFFECT_VOCAB,
            "option": OPTION_VOCAB,
        },
        "invariants": {
            "source": "what a seat was shown and can still tell",
            "place": "a row of the state's cards counted from 1, or below zero of the named "
            "cards counted from 1, 0 for none",
        },
    }


# The views that show all a player can tell (`TrainerConfig.seat_view`): their input
# holds arrays of its own for what lies beyond the table.
FULL_VIEWS = ("full", "certain")


def model_policy_input_schema(
    *, board_representation: str, leave_out: tuple[str, ...] = (), seat_view: str = "shown"
) -> dict[str, Any]:
    """Describe how one model consumes the canonical packed arrays: of a
    model that reads all of them, as it was described before a model could
    leave parts out (`TrainerConfig.leave_out`); and of one that reads all
    a player can tell (`TrainerConfig.seat_view` ``full``), the arrays that
    hold it as well."""

    packed = packed_policy_input_schema()
    described = {
        "schema_version": POLICY_INPUT_SCHEMA_VERSION,
        "packed_schema_digest": schema_digest(packed),
        "packed_schema": packed,
        "board_representation": str(board_representation),
    }
    if leave_out:
        described["leave_out"] = list(leave_out)
    if seat_view in FULL_VIEWS:
        described["told"] = told_policy_input_schema()
    return described


def model_policy_input_schema_digest(
    *, board_representation: str, leave_out: tuple[str, ...] = (), seat_view: str = "shown"
) -> str:
    return schema_digest(
        model_policy_input_schema(
            board_representation=board_representation, leave_out=leave_out, seat_view=seat_view
        )
    )


def cards_named(arrays: Mapping[str, Any], part: str, name: str = "card") -> Any:
    """What ``name`` of `CARD_ARRAYS` is of every card a batch's questions or
    answers name (``part`` of `NAMING`), whatever their seats are shown: the
    batch's own array, and the card at its place of a decision whose seat is
    shown all a player can tell."""

    import numpy as np

    given = arrays.get(f"{part}_{name}")
    place = arrays.get(f"{part}_place")
    if place is None:
        return given
    state, alone = arrays[f"state_{name}"], arrays[f"named_{name}"]
    rows = np.arange(len(place)).reshape(-1, *[1] * (place.ndim - 1))
    at = place.reshape(*place.shape, *[1] * (state.ndim - 2))
    found = np.where(at > 0, state[rows, np.maximum(place, 1) - 1], 0)
    found = np.where(at < 0, alone[rows, np.maximum(-place, 1) - 1], found)
    return (found if given is None else np.where(at == 0, given, found)).astype(state.dtype)


def with_cards_named(arrays: Mapping[str, Any]) -> Mapping[str, Any]:
    """A batch with every card its questions and answers name given beside
    them, as it is to a seat shown less than all a player can tell
    (`cards_named`): for what reads decisions by those arrays, whatever their
    seats are shown. A batch of none shown all of it is given back as it is."""

    if not any(f"{part}_place" in arrays for part in NAMING):
        return arrays
    named = {f"{part}_{name}": (part, name) for part in NAMING for name in CARD_ARRAYS}
    return {**arrays, **{array: cards_named(arrays, *of) for array, of in named.items()}}


def validate_packed_policy_input(packed: Mapping[str, Any], *, told: bool = False) -> None:
    """Fail clearly when a packed record does not satisfy the declared schema:
    with ``told`` that of a seat shown all a player can tell."""

    import numpy as np

    schema = TOLD_ARRAY_SCHEMA if told else PACKED_ARRAY_SCHEMA
    expected_keys = set(schema)
    actual_keys = set(packed)
    if actual_keys != expected_keys:
        raise ValueError(
            "Packed policy input fields differ from schema: "
            f"missing={sorted(expected_keys - actual_keys)}, "
            f"extra={sorted(actual_keys - expected_keys)}"
        )
    dimensions: dict[str, int] = {}
    for key, spec in schema.items():
        value = packed[key]
        if not isinstance(value, np.ndarray):
            raise TypeError(f"Packed field {key!r} is not a NumPy array")
        if str(value.dtype) != spec["dtype"]:
            raise ValueError(
                f"Packed field {key!r} has dtype {value.dtype}, expected {spec['dtype']}"
            )
        shape = spec["shape"]
        if value.ndim != len(shape):
            raise ValueError(f"Packed field {key!r} has rank {value.ndim}, expected {len(shape)}")
        for axis, expected in enumerate(shape):
            actual = int(value.shape[axis])
            if isinstance(expected, int):
                if actual != expected:
                    raise ValueError(
                        f"Packed field {key!r} axis {axis} is {actual}, expected {expected}"
                    )
            elif expected in dimensions and actual != dimensions[expected]:
                raise ValueError(
                    f"Packed dimension {expected!r} is inconsistent at {key!r}: "
                    f"{actual} != {dimensions[expected]}"
                )
            else:
                dimensions[expected] = actual
