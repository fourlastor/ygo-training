"""What a network reads of an answer's members and of the effect it names, from
checkpoint format 18 (docs/gen-3-candidates.md, 18): a member's value read as the
input gives an answer's own, capped at 16 and divided by 16, and the effect as one of
sixteen, each a row of a table of its own; the input the same. Its checkpoints say so,
load only into a network that reads as they do, and go on and are measured as any
run's."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.views import (
    ACTIVATE,
    MONSTER,
    MONSTER_ZONE,
    OTHER_MONSTER,
    PASS,
    SELECT_CARDS,
    TOGGLE,
    batched,
    card,
    choice,
    named,
    view,
)
from ygo_training.card_rows import database_codes
from ygo_training.checkpoints import (
    ANSWER_READING,
    ANSWERS_FORMAT,
    FORMAT_VERSION,
    ROWS_FORMAT,
    answer_reading,
    load,
    load_inference_model,
    save,
    saved_answer_reading,
)
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.model import (
    ACTION_EFFECT,
    EFFECT_KINDS,
    EFFECT_WIDTH,
    HISTORY_EFFECT,
    PolicyValueNet,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint
import widen_checkpoint

built = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)
# A description names a card's effect as the card's code shifted past its
# index among the card's effects (`input/src/pack.rs`).
EFFECT_INDEX_BITS = 20
READINGS = [
    {"member_values": "levels"},
    {"effect_index": "kinds"},
    {"member_values": "levels", "effect_index": "kinds"},
]


def summed(values: list[int]) -> dict:
    """A selection of a sum's members, by their values: two of the seat's
    monsters named by the first answer, the second effect of a card named by
    the other; and an answer of the history, the third effect of a card."""
    return view(
        cards=[card(MONSTER), card(OTHER_MONSTER)],
        question={**view()["question"], "kind": SELECT_CARDS, "minimum": 1, "maximum": 2},
        choices=[
            choice(
                TOGGLE,
                named(0),
                members=[named(0, value=values[0]), named(1, OTHER_MONSTER, value=values[1])],
            ),
            choice(
                ACTIVATE,
                named(1, OTHER_MONSTER),
                description=(OTHER_MONSTER << EFFECT_INDEX_BITS) + 1,
            ),
            choice(PASS),
        ],
        history=[
            {
                "kind": ACTIVATE,
                "code": MONSTER,
                "location": MONSTER_ZONE,
                "description": (MONSTER << EFFECT_INDEX_BITS) + 2,
            }
        ],
    )


def network(**reading) -> PolicyValueNet:
    torch.manual_seed(3)
    return PolicyValueNet(**reading).eval()


def test_a_member_s_value_is_read_whole_or_capped_at_16_in_sixteenths():
    values = torch.tensor([4, 4 + (8 << 16), 40, 0])
    low, high = network()._member_values(values, torch.float32)
    assert low.tolist() == pytest.approx([4 / 65535, 4 / 65535, 40 / 65535, 0.0])
    assert high.tolist() == pytest.approx([0.0, 8 / 65535, 0.0, 0.0])
    low, high = network(member_values="levels")._member_values(values, torch.float32)
    # A level 4 as an answer's own card reads it, and a value past 16 as 16.
    assert low.tolist() == [0.25, 0.25, 1.0, 0.0]
    assert high.tolist() == [0.0, 0.5, 0.0, 0.0]


def test_an_effect_is_one_of_sixteen_as_the_input_gives_its_index():
    given = torch.tensor([index / 15 for index in range(EFFECT_KINDS)], dtype=torch.float32)
    assert PolicyValueNet.effect_kinds(given).tolist() == list(range(EFFECT_KINDS))
    # As the library packs them: the second answer names its card's effect 1,
    # the history's answer its card's effect 2, the others none.
    packed = batched(summed([4, 3]))
    answers = PolicyValueNet.effect_kinds(packed["action_scalars"][0, :, ACTION_EFFECT])
    assert answers.tolist() == [0, 1, 0]
    history = PolicyValueNet.effect_kinds(packed["history_scalars"][0, :, HISTORY_EFFECT])
    assert history.tolist() == [2]


def test_members_read_in_levels_change_only_the_answers_with_members_of_a_value():
    whole, levels = network(), network(member_values="levels")
    for name, value in whole.state_dict().items():
        assert torch.equal(levels.state_dict()[name], value), name
    with torch.no_grad():
        valued = batched(summed([4, 3]))
        logits, _ = whole(valued)
        theirs, _ = levels(valued)
        # The first answer, of the members, reads otherwise; the others and the
        # value as they were.
        assert not torch.equal(logits[0, 0], theirs[0, 0])
        assert torch.equal(logits[0, 1:], theirs[0, 1:])
        assert torch.equal(whole(valued)[1], levels(valued)[1])
        # Members of no value read 0 either way.
        unvalued = batched(summed([0, 0]))
        for ours, theirs_ in zip(whole(unvalued), levels(unvalued), strict=True):
            assert torch.equal(ours, theirs_)


def test_a_network_of_effect_kinds_begins_as_the_one_that_reads_a_number():
    number, kinds = network(), network(effect_index="kinds")
    ours, theirs = number.state_dict(), kinds.state_dict()
    assert [name for name in theirs if name not in ours] == ["effect_embedding.weight"]
    assert theirs["effect_embedding.weight"].shape == (EFFECT_KINDS, EFFECT_WIDTH)
    widened = {"action.0.weight": number.card_representation_dim + 24}
    widened["history.weight_ih_l0"] = number.embedding_dim + 16 + 24
    for name, value in ours.items():
        if name in widened:
            at = widened[name]
            assert torch.equal(theirs[name][:, :at], value[:, :at]), name
            assert not theirs[name][:, at : at + EFFECT_WIDTH].any(), name
            assert torch.equal(theirs[name][:, at + EFFECT_WIDTH :], value[:, at:]), name
        else:
            assert torch.equal(theirs[name], value), name
    with torch.no_grad():
        batch = batched(summed([4, 3]), view())
        (logits, value), (their_logits, their_value) = number(batch), kinds(batch)
    # The same answers, to the rounding of a wider layer's sums.
    assert torch.equal(torch.isfinite(logits), torch.isfinite(their_logits))
    shown = torch.isfinite(logits)
    assert torch.allclose(logits[shown], their_logits[shown], rtol=0, atol=1e-6)
    assert torch.allclose(value, their_value, rtol=0, atol=1e-6)


def test_the_effect_s_columns_learn_from_the_first_step_and_its_table_after():
    kinds = network(effect_index="kinds").train()
    optimizer = torch.optim.SGD(kinds.parameters(), lr=0.1)
    batch = batched(summed([4, 3]), view())
    at = kinds.card_representation_dim + 24
    for made in range(2):
        optimizer.zero_grad()
        logits, value = kinds(batch)
        (logits[torch.isfinite(logits)].sum() + value.sum()).backward()
        columns = kinds.action[0].weight.grad[:, at : at + EFFECT_WIDTH]
        assert columns.any()
        assert kinds.history.weight_ih_l0.grad[:, -EFFECT_WIDTH - 2 : -2].any()
        # Read through columns of 0 at first, the table is moved from the second.
        assert bool(kinds.effect_embedding.weight.grad.any()) == (made > 0)
        optimizer.step()


@pytest.mark.parametrize("reading", READINGS)
@pytest.mark.parametrize("rows", [False, True])
def test_a_checkpoint_that_reads_answers_otherwise_is_format_18_and_plays_as_it_was(
    tmp_path, reading, rows
):
    torch.manual_seed(3)
    codes = database_codes(ROOT) if rows else None
    model = PolicyValueNet(identity_codes=codes, **reading)
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    payload = torch.load(path, weights_only=False)
    assert payload["format_version"] == ANSWERS_FORMAT == 18
    assert saved_answer_reading(payload["metadata"]) == {**ANSWER_READING, **reading}
    described = json.loads(path.with_suffix(".pt.json").read_text())
    assert described["format_version"] == 18
    for name, value in reading.items():
        assert described[name] == value
    loaded, _ = load_inference_model(path)
    assert answer_reading(loaded) == answer_reading(model)
    assert loaded.card_rows == ("cards" if rows else "halves")
    model.eval()
    with torch.no_grad():
        batch = batched(summed([4, 3]), view())
        for ours, theirs in zip(model(batch), loaded(batch), strict=True):
            assert torch.equal(ours, theirs)
    # Not exported: a forward pass written elsewhere reads an answer as before.
    with pytest.raises(ValueError, match="not exported"):
        export_checkpoint.export(path, tmp_path / "exported", tmp_path / "vectors")
    with pytest.raises(ValueError, match="not widened"):
        widen_checkpoint.widened(loaded, 192, 384, 2012)


def test_a_network_that_reads_answers_as_before_keeps_its_format_and_says_nothing(tmp_path):
    for codes, version in ((None, FORMAT_VERSION), (database_codes(ROOT), ROWS_FORMAT)):
        model = PolicyValueNet(identity_codes=codes)
        path = tmp_path / f"model-{version:05d}.pt"
        save(path, model, torch.optim.Adam(model.parameters()), version, {})
        payload = torch.load(path, weights_only=False)
        assert payload["format_version"] == version
        assert not {"member_values", "effect_index"} & set(payload["metadata"])
        assert answer_reading(load_inference_model(path)[0]) == ANSWER_READING


def test_a_network_loads_only_a_checkpoint_that_reads_answers_as_it_does(tmp_path):
    plain, levels, kinds = (
        PolicyValueNet(),
        PolicyValueNet(member_values="levels"),
        PolicyValueNet(effect_index="kinds"),
    )
    paths = {}
    for name, model in (("plain", plain), ("levels", levels), ("kinds", kinds)):
        paths[name] = tmp_path / f"{name}.pt"
        save(paths[name], model, torch.optim.Adam(model.parameters()), 1, {})
    with pytest.raises(ValueError, match="reads an answer as"):
        load(paths["plain"], PolicyValueNet(member_values="levels"))
    with pytest.raises(ValueError, match="reads an answer as"):
        load(paths["levels"], PolicyValueNet())
    with pytest.raises(ValueError, match="reads an answer as"):
        load(paths["kinds"], PolicyValueNet(member_values="levels", effect_index="kinds"))
    load(paths["levels"], PolicyValueNet(member_values="levels"))
    load(paths["kinds"], PolicyValueNet(effect_index="kinds"))


def test_a_run_s_reading_of_answers_is_one_it_knows():
    with pytest.raises(ValueError, match="member_values is one of"):
        TrainerConfig(member_values="halves")
    with pytest.raises(ValueError, match="effect_index is one of"):
        TrainerConfig(effect_index="embedded")
    with pytest.raises(ValueError, match="read as one of"):
        PolicyValueNet(effect_index="embedded")


@pytest.mark.integration
@built
def test_a_run_that_reads_answers_otherwise_goes_on_and_is_measured(tmp_path):
    """With AdamW and no clip beside: what the three screens of 2026-12-16 run."""
    run = tmp_path / "run"
    common = ["--device", "cpu", "--workers", "2", "--pool-threads", "2", "--pool-slots", "2"]
    trained = [
        sys.executable,
        "-m",
        "ygo_training",
        "train",
        *common,
        "--duels",
        "2",
        "--updates",
        "1",
        "--ppo-epochs",
        "1",
        "--minibatch",
        "64",
        "--seed",
        "45",
        "--opponents",
        "monarch",
        "--eval-every",
        "0",
        "--member-values",
        "levels",
        "--effect-index",
        "kinds",
        "--weight-decay",
        "0.01",
        "--max-grad-norm",
        "0",
        "--run",
        str(run),
    ]
    for more in ([], ["--continue"]):
        subprocess.run(
            [*trained, *more], cwd=ROOT, text=True, capture_output=True, timeout=300, check=True
        )
    for version in (0, 1):
        described = json.loads((run / "checkpoints" / f"model-{version:05d}.pt.json").read_text())
        assert described["format_version"] == 18
        assert (described["member_values"], described["effect_index"]) == ("levels", "kinds")
    recorded = json.loads((run / "run.json").read_text())
    assert (recorded["weight_decay"], recorded["max_grad_norm"]) == (0.01, 0.0)
    payload = torch.load(run / "checkpoints" / "model-00001.pt", weights_only=False)
    groups = payload["optimizer"]["param_groups"]
    assert sorted(group["weight_decay"] for group in groups) == [0.0, 0.01]
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "name": "tiny",
                "primary": "blackwing-vs-monarch",
                "cases": [
                    {
                        "name": "blackwing-vs-monarch",
                        "learner": "blackwing",
                        "opponent": "monarch",
                        "games": 2,
                    }
                ],
            }
        )
    )
    measured = tmp_path / "measured.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ygo_training",
            "evaluate-suite",
            *common,
            "--seed",
            "45",
            "--suite",
            str(suite),
            "--output",
            str(measured),
            str(run / "checkpoints" / "model-00001.pt"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=300,
        check=True,
    )
    record = json.loads(measured.read_text())["records"][0]
    assert record["checkpoint_step"] == 2
    assert record["evaluation"]["games"] == 2
