"""The parts of tools/card_identities.py, each apart from the records and the networks."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from tools import card_identities as identities

# Mirror Force's record as the recorder writes it (8fc80404), its runs shortened.
MIRROR_FORCE = {
    "code": 44095762,
    "effects": [
        {
            "category": 1,
            "code": 1130,
            "functions": ["condition", "target", "operation"],
            "id": 1,
            "range": 266,
            "registered": "card",
            "type": 26,
            "runs": {
                "asked": [
                    ["IsTurnPlayer", 1],
                    ["exists", ["zones", 0, 0, 4, ["filter", 1], None], 1],
                ],
                "outcomes": [
                    {
                        "ended": "ok",
                        "events": [
                            ["activated"],
                            ["info", 1, ["zones", 0, 0, 4, ["filter", 1], None], 1, 0, 0],
                            ["resolves"],
                            ["do", "Destroy", ["zones", 0, 0, 4, ["filter", 1], None], 64],
                        ],
                        "runs": 4,
                    },
                    {"ended": "condition", "events": [], "runs": 4},
                ],
            },
        }
    ],
    "filters": [
        {
            "complete": True,
            "errors": 0,
            "runs": 2,
            "terms": [[[["IsAttackPos", ["candidate", 1]], True]]],
        }
    ],
}


def test_a_record_is_named_by_the_recipe() -> None:
    bag = identities.names(MIRROR_FORCE)
    for name in (
        "type:26",
        "type:1",
        "type:3",
        "type:4",
        "event:1130",
        "type×event:26:1130",
        "registered:card",
        "category:0",
        "range:1",
        "range:3",
        "range:8",
        "function:condition",
        "function:operation",
        "ask:IsTurnPlayer",
        "ask:exists",
        "ask:zones",
        "ask:filter",
        "ended:ok",
        "ended:condition",
        "event:activated",
        "event:resolves",
        "event:info",
        "info:1",
        "do:Destroy",
        "do:Destroy:zones",
        "do:Destroy:filter",
        "filter:IsAttackPos",
        "filter:candidate",
    ):
        assert bag[name] >= 1, name
    # The zones call appears three times in the runs: in a question, an info and an action.
    assert bag["zones:0:4"] == 3
    # No number of the record is a name, but bits, events and locations.
    assert not any(name.endswith((":44095762", ":64")) for name in bag)


def test_an_effect_made_as_it_resolves_is_named_as_made() -> None:
    made = {
        "code": 100,
        "functions": ["target"],
        "range": 4,
        "registered": ["card", ["this"]],
        "target_range": [4, 4],
        "type": 2,
        "value": 200,
    }
    bag = Counter(identities.event_names(["effect", "on card", ["this"], made]))
    for name in (
        "event:effect",
        "made:on card",
        "made type:2",
        "made event:100",
        "made type×event:2:100",
        "made registered:card",
        "made range:2",
        "made function:target",
        "made target range:4:4",
        "made value:number",
    ):
        assert bag[name] == 1, name


def test_a_pick_is_named_by_its_purpose_and_what_it_picks_among() -> None:
    bag = Counter(
        identities.event_names(["pick", "Target", 0, 1, ["zones", 0, 16, 0, ["filter", 1]], 1])
    )
    assert bag["pick:Target"] == 1
    assert bag["pick:zones"] == 1
    assert bag["pick:filter"] == 1


def test_a_declared_effect_names_its_limits_and_procedure() -> None:
    bag = Counter(
        identities.effect_names(
            {
                "type": 1,
                "code": None,
                "registered": "card",
                "procedure": "Auxiliary.AddLavaProcedure",
                "engine": True,
                "count_limit": [1, 12345, None],
                "value": ["max", ["zones", 0, 4, 4]],
                "property2": 2147483648,
            }
        )
    )
    assert bag["procedure:Auxiliary.AddLavaProcedure"] == 1
    assert bag["engine"] == 1
    assert bag["count limit:1"] == 1
    assert bag["count limit:code"] == 1
    assert bag["value:max"] == 1 and bag["value:zones"] == 1
    assert bag["property2:31"] == 1
    assert bag["event:None"] == 1


def test_record_vectors_set_each_number_to_mean_0_spread_1() -> None:
    bags = [
        Counter({"a": 1, "b": 2}),
        Counter({"a": 1, "b": 2}),
        Counter({"c": 1}),
        Counter({"a": 3, "c": 1, "d": 1}),
        Counter({"d": 2, "e": 1}),
    ]
    vectors = identities.record_vectors(bags, width=3)
    assert vectors.shape == (5, 3)
    np.testing.assert_allclose(vectors.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(vectors.std(axis=0), 1.0, atol=1e-9)
    # Two records alike are alike.
    np.testing.assert_allclose(vectors[0], vectors[1], atol=1e-9)


def test_the_deal_keeps_a_group_in_one_fold_and_the_folds_even() -> None:
    groups = [f"archetype {k % 7}" for k in range(70)] + [f"name {k}" for k in range(130)]
    folds = identities.deal(groups, 10, 2012)
    for group in set(groups):
        assert len({int(folds[at]) for at, found in enumerate(groups) if found == group}) == 1
    sizes = np.bincount(folds, minlength=10)
    assert sizes.max() - sizes.min() <= 10
    assert (identities.deal(groups, 10, 2012) == folds).all()
    assert not (identities.deal(groups, 10, 2013) == folds).all()


def test_the_fits_find_a_linear_map_and_nothing_in_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 6))
    groups = [f"group {k // 4}" for k in range(400)]
    folds = identities.deal(groups, 10, 2012)
    signal = x @ rng.normal(size=(6, 3)) + 0.1 * rng.normal(size=(400, 3))
    noise = rng.normal(size=(400, 3))
    (guess_signal, guess_noise), chosen = identities.predicted(x, [signal, noise], groups, folds)
    assert identities.r2(signal, guess_signal) > 0.95
    assert identities.r2(noise, guess_noise) < 0.02
    assert len(chosen[0]) == 10


def test_a_weight_counts_a_card_as_often() -> None:
    rng = np.random.default_rng(1)
    y, guess = rng.normal(size=(20, 4)), rng.normal(size=(20, 4))
    weights = np.ones(20)
    weights[3] = 3.0
    twice = np.concatenate([y, y[[3, 3]]]), np.concatenate([guess, guess[[3, 3]]])
    assert identities.r2(y, guess, weights) == pytest.approx(identities.r2(*twice))


def test_the_bootstrap_reads_each_draw_as_r2_does() -> None:
    rng = np.random.default_rng(2)
    y, guess = rng.normal(size=(30, 4)), rng.normal(size=(30, 4))
    groups = [f"group {k // 3}" for k in range(30)]
    drawn = identities.Bootstrap(groups, draws=5, seed=7)
    found = drawn.r2s(y, {"guess": guess})["guess"]
    for draw in range(5):
        assert found[draw] == pytest.approx(identities.r2(y, guess, drawn.weights[draw]))


def test_the_marks_are_read_as_written() -> None:
    # Reading 1: the bar is a tenth of the text's gain, or 0.005.
    assert identities.beside_text(0.02, 0.005, 0.10) == ("adds", pytest.approx(0.01))
    assert identities.beside_text(0.008, 0.002, 0.10)[0] == "not decided"
    assert identities.beside_text(0.002, 0.002, 0.10)[0] == "adds nothing"
    assert identities.beside_text(0.006, 0.001, 0.01) == ("adds", 0.005)
    assert identities.beside_text(0.004, 0.003, 0.01)[0] == "not decided"
    # Reading 2.
    assert identities.in_place_of_text(0.01, 0.004) == "better"
    assert identities.in_place_of_text(-0.01, 0.004) == "worse"
    assert identities.in_place_of_text(0.005, 0.004) == "as good"


def test_retrieval_finds_a_card_by_its_own_target() -> None:
    rng = np.random.default_rng(3)
    y = rng.normal(size=(50, 8))
    assert identities.retrieval(y, y) == {"median rank": 1.0, "first ten": 1.0}
    assert identities.retrieval(y, rng.normal(size=(50, 8)))["median rank"] > 5


def test_the_untrained_rows_are_the_networks_draws() -> None:
    import torch

    from ygo_training.model import PolicyValueNet

    torch.manual_seed(identities.SEED)
    narrow = PolicyValueNet().card_identity.low.weight.detach().numpy()
    torch.manual_seed(identities.SEED)
    wide = PolicyValueNet(192, 384).card_identity.low.weight.detach().numpy()
    np.testing.assert_array_equal(identities.untrained_low(96), narrow)
    widened = identities.untrained_low(192, 96)
    np.testing.assert_array_equal(widened[:, :48], narrow)
    np.testing.assert_array_equal(widened[:, 48:], wide[:, 48:])


def test_the_key_part_of_the_movement_is_removed() -> None:
    rng = np.random.default_rng(4)
    untrained = rng.normal(size=(1 << 16, 6))
    codes = list(range(1, 301))
    meaning = rng.normal(size=(300, 6))
    low = untrained.copy()
    # Each row moved by its meaning and by a part of its key undone.
    low[1:301] = untrained[1:301] * 0.7 + meaning
    reading = rng.normal(size=(5, 6))
    found, share = identities.targets(low, untrained, reading, codes)
    np.testing.assert_allclose(found["raw"], (low[1:301] - untrained[1:301]) @ reading.T)
    np.testing.assert_allclose(found["whole"], low[1:301] @ reading.T)
    # What is left is the meaning, but for the little of it the keys happen to predict.
    left = found["movement"] - found["movement"].mean(axis=0)
    true = meaning @ reading.T - (meaning @ reading.T).mean(axis=0)
    assert np.corrcoef(left.ravel(), true.ravel())[0, 1] > 0.98
    assert 0.0 < share < 1.0
