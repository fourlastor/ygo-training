"""The digest of an update's records: the same for the same values, whatever objects hold them."""

from __future__ import annotations

import copy

import numpy as np

from ygo_training.checkpoints import records_fingerprint, value_fingerprint


def records(word: str = "chosen") -> list[dict]:
    """Two duels as an update tells them, ``word`` the name of the second's answer."""
    return [
        {
            "episode_index": 0,
            "winner": 1,
            "terminal": True,
            "steps": [{"chosen": 3, "value": 0.25}],
        },
        {
            "episode_index": 1,
            "winner": None,
            "terminal": False,
            "steps": [{word: 3, "value": 0.25}],
        },
    ]


def test_the_same_values_have_the_same_digest_whatever_objects_hold_them() -> None:
    first = records()
    # One object in two places, and equal ones: told apart by neither.
    shared = {"chosen": 70_000, "value": 0.1}
    once = [shared, shared]
    twice = [{"chosen": 70_000, "value": 0.1}, copy.deepcopy(shared)]
    assert records_fingerprint(first) == records_fingerprint(copy.deepcopy(first))
    # A word written in the code, which Python holds once, and one made as the program runs.
    assert records_fingerprint(first) == records_fingerprint(records("CHOSEN".lower()))
    assert records_fingerprint(once) == records_fingerprint(twice)


def test_a_value_changed_changes_the_digest() -> None:
    digests = {records_fingerprint(records())}
    for place, name, value in ((0, "winner", 0), (1, "terminal", True), (1, "steps", [])):
        changed = records()
        changed[place][name] = value
        digests.add(records_fingerprint(changed))
    nearly = records()
    nearly[0]["steps"][0]["value"] = float(np.nextafter(0.25, 1.0))
    digests.add(records_fingerprint(nearly))
    assert len(digests) == 5


def test_records_of_anything_else_are_given_to_the_slower_digest() -> None:
    # What the quick one cannot write, a path here, is left to the other to take or refuse.
    held = {"weights": np.arange(3.0), "at": 2}
    assert len(records_fingerprint(held)) == len(value_fingerprint(held)) == 64
