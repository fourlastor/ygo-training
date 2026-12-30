"""A network whose answers read the cards themselves (`train --answer-layers`, checkpoint
format 23): before it is scored each answer reads every card of the state apart and every
other answer, over layers of attention; what it reads is added to it and begins at 0, so
the network begins as the one without, a trained network given it included. Its checkpoints
say so and load only into a network alike."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.test_answer_reading import summed
from tests.views import MONSTER, OTHER_MONSTER, batched, card, library, view
from ygo_training.__main__ import _told_as
from ygo_training.checkpoints import (
    FORMAT_VERSION,
    READING_FORMAT,
    load,
    load_inference_model,
    save,
    saved_answer_layers,
)
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.graphs import Graphs
from ygo_training.model import (
    ATTENDED_WIDTH,
    READING_ANSWERS,
    PolicyValueNet,
    ReadingAnswers,
    _ReadingLayer,
)
from ygo_training.muon import matrices

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint
import widen_checkpoint

GEN_3 = {"member_values": "levels", "effect_index": "kinds"}
ATTENDING = {**GEN_3, "board_representation": "attended-mean"}
built = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)


def network(**settings) -> PolicyValueNet:
    torch.manual_seed(3)
    return PolicyValueNet(**settings).eval()


def moved(model: PolicyValueNet) -> PolicyValueNet:
    """``model`` once what its answers read is added to them."""
    torch.manual_seed(7)
    with torch.no_grad():
        model.reading_answers.read.weight.copy_(
            torch.randn_like(model.reading_answers.read.weight) * 0.1
        )
    return model


def tensors(arrays: dict) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(array) for name, array in arrays.items()}


@pytest.mark.parametrize(
    "shape",
    [{}, GEN_3, {**GEN_3, "seat_view": "full"}, {**GEN_3, "layer_norm": True}, ATTENDING],
)
def test_it_begins_as_the_network_without_and_answers_as_it(shape):
    without, reading = network(**shape), network(answer_layers=2, **shape)
    ours, theirs = without.state_dict(), reading.state_dict()
    for name, value in ours.items():
        assert torch.equal(theirs[name], value), name
    assert {name.split(".")[0] for name in set(theirs) - set(ours)} == {"reading_answers"}
    batch = batched(summed([4, 3]), view())
    if shape.get("seat_view") != "full":
        with torch.no_grad():
            for mine, other in zip(without(batch), reading(batch), strict=True):
                assert torch.equal(mine, other)
    assert not hasattr(without, "reading_answers") and without.answer_layers == 0


def test_a_layer_of_answers_that_read_is_multihead_attention_s_sums():
    torch.manual_seed(5)
    layer = _ReadingLayer(96, 4)
    # Begun as `nn.MultiheadAttention` begins its weights.
    for part in (layer.asks, layer.keys, layer.values):
        assert not part.bias.any() and part.weight.abs().max() <= (6 / (96 + 3 * 96)) ** 0.5
        assert part.weight.abs().max() > 0.95 * (6 / (96 + 3 * 96)) ** 0.5
    attention = nn.MultiheadAttention(96, 4, batch_first=True)
    parts = (layer.asks, layer.keys, layer.values)
    with torch.no_grad():
        for part in (*parts, layer.attend_out):
            part.bias.copy_(torch.randn(96) * 0.1)
        attention.in_proj_weight.copy_(torch.cat([part.weight for part in parts]))
        attention.in_proj_bias.copy_(torch.cat([part.bias for part in parts]))
        attention.out_proj.weight.copy_(layer.attend_out.weight)
        attention.out_proj.bias.copy_(layer.attend_out.bias)
    x, cards = torch.randn(3, 5, 96), torch.randn(3, 7, 96)
    telling = torch.rand(3, 12) < 0.6
    telling[:, 0] = True
    with torch.no_grad():
        asking = layer.first(x)
        told = torch.cat((cards, asking), dim=1)
        expected = x + attention(asking, told, told, key_padding_mask=~telling)[0]
        expected = expected + layer.forward_layers(layer.second(expected))
        assert torch.allclose(layer(x, cards, telling), expected, atol=1e-5, rtol=0)


def test_an_answer_reads_the_cards_there_are_and_the_answers_offered_and_nothing_else():
    torch.manual_seed(5)
    reading = ReadingAnswers(172, 192, 2)
    nn.init.normal_(reading.read.weight)
    answers, cards = torch.randn(2, 4, 384), torch.randn(2, 6, 172)
    offered = torch.tensor([[True, True, True, False], [True, False, False, False]])
    present = torch.tensor([[True] * 5 + [False], [True, True] + [False] * 4])
    with torch.no_grad():
        read = reading(answers, offered, cards, present)
        # What is not there tells nothing.
        others = answers.clone(), cards.clone()
        others[0][~offered], others[1][~present] = 9.0, -9.0
        again = reading(others[0], offered, others[1], present)
        assert torch.allclose(again[offered], read[offered], atol=1e-5, rtol=0)
        # Another card, and another answer offered, do.
        for place in (0, 1):
            others = answers.clone(), cards.clone()
            others[place][0, 1] += 1.0
            again = reading(others[0], offered, others[1], present)
            assert not torch.allclose(again[0, 0], read[0, 0], atol=1e-3, rtol=0)
            assert torch.allclose(again[1, 0], read[1, 0], atol=1e-5, rtol=0)
        # A state of no card is read by its answers alone, and a row of
        # neither, as one a batch is filled out with, without a hole.
        none = reading(answers, offered, cards[:, :0], present[:, :0])
        assert torch.isfinite(none).all()
        assert torch.isfinite(reading(answers, offered & False, cards, present & False)).all()
    assert torch.equal(present, torch.tensor([[True] * 5 + [False], [True, True] + [False] * 4]))


def test_answers_read_the_cards_once_those_have_read_each_other():
    model = moved(network(answer_layers=2, **ATTENDING))
    asked = []
    model.reading_answers.register_forward_pre_hook(lambda _, given: asked.append(given))
    batch = batched(summed([4, 3]), view(cards=[card(MONSTER), card(OTHER_MONSTER)]), view())
    with torch.no_grad():
        model(batch)
        _, tokens, _ = model.encode_state(batch)
    _, _, cards, present = asked[0]
    with torch.no_grad():
        assert torch.equal(cards, model.attended_cards.each(tokens, present))
    assert cards.shape[:2] == tokens.shape[:2] and cards.shape[2] == ATTENDED_WIDTH
    # Without, they are the cards as they lie.
    plain = moved(network(answer_layers=2, **GEN_3))
    plain.reading_answers.register_forward_pre_hook(lambda _, given: asked.append(given))
    with torch.no_grad():
        plain(batch)
        assert torch.equal(asked[1][2], plain.encode_state(batch)[1])
    # What a decision has none of, its cards, leaves no hole.
    with torch.no_grad():
        logits, value = model(batched(view(cards=[])))
    assert torch.isfinite(logits[0]).any() and torch.isfinite(value).all()


def test_the_answers_of_a_card_named_from_thousands_read_the_cards_alone():
    torch.manual_seed(5)
    reading = ReadingAnswers(172, 192, 2)
    nn.init.normal_(reading.read.weight)
    many = READING_ANSWERS + 6
    answers, cards = torch.randn(3, many, 384), torch.randn(3, 6, 172)
    offered = torch.arange(many) < torch.tensor([[many], [READING_ANSWERS], [3]])
    present = torch.ones(3, 6, dtype=torch.bool)
    taken = []
    for layer in reading.layers:
        layer.register_forward_pre_hook(lambda _, given: taken.append(given[2].shape))
    with torch.no_grad():
        read = reading(answers, offered, cards, present)
        # However many there are, each reads no more than the cards and so many answers.
        assert taken == [(3, 6 + READING_ANSWERS)] * 2
        others = answers.clone()
        others[:, 1] += 1.0
        again = reading(others, offered, cards, present)
        assert torch.allclose(again[0, 0], read[0, 0], atol=1e-4, rtol=0)
        for row in (1, 2):
            assert not torch.allclose(again[row, 0], read[row, 0], atol=1e-3, rtol=0)
        # By a decision's own answers, not by those its batch is filled out to.
        for row, count in ((0, many), (1, READING_ANSWERS), (2, 3)):
            alone = reading(
                *(answers[row : row + 1, :count], offered[row : row + 1, :count]),
                *(cards[row : row + 1], present[row : row + 1]),
            )
            assert torch.allclose(alone[0], read[row, :count], atol=1e-4, rtol=0)


def test_every_weight_of_it_learns_and_the_value_reads_what_it_did():
    model = moved(network(answer_layers=2, **GEN_3)).train()
    batch = batched(summed([4, 3]), view(cards=[card(MONSTER), card(OTHER_MONSTER)]), view())
    logits, value = model(batch)
    assert torch.equal(torch.isfinite(logits), batch["action_mask"].bool())
    without = network(**GEN_3)
    with torch.no_grad():
        plain, same = without(batch)
    # To the rounding a pass with a gradient has of one without.
    assert torch.allclose(same, value, atol=1e-6, rtol=0)
    assert not torch.allclose(plain[0, :3], logits[0, :3], atol=1e-4, rtol=0)
    logits[torch.isfinite(logits)].pow(2).sum().backward()
    for name, weight in model.reading_answers.named_parameters():
        assert weight.grad is not None and weight.grad.any(), name
        assert torch.isfinite(weight.grad).all(), name
    # From its first step what it reads by is moved too: its last layer alone at first.
    first = network(answer_layers=2, **GEN_3).train()
    first(batch)[0][batch["action_mask"].bool()].pow(2).sum().backward()
    assert first.reading_answers.read.weight.grad.any()
    assert not first.reading_answers.layers[0].asks.weight.grad.any()
    # Muon's are its layers' matrices beside those there were.
    more = len(list(matrices(model))) - len(list(matrices(without)))
    assert more == 3 + 2 * 6


@pytest.mark.parametrize("shape", [{}, ATTENDING])
def test_a_decision_reads_the_same_alone_and_filled_out_as_a_call_from_graphs(shape):
    model = moved(network(answer_layers=2, **shape))
    decisions = [summed([4, 3]), view(), summed([1, 2])]
    arrays = library().batch(decisions)
    with torch.no_grad():
        logits, value = model(tensors(arrays))
        for row, decision in enumerate(decisions):
            alone, worth = model(tensors(library().batch([decision])))
            many = int(torch.isfinite(alone).sum())
            assert torch.allclose(alone[0, :many], logits[row, :many], atol=1e-5, rtol=0)
            assert torch.allclose(worth[0], value[row], atol=1e-5, rtol=0)
    graphs = Graphs(model, "cpu", largest=4)
    graphs.begin_update()
    # Three decisions filled out to four, the cards of each state to 96.
    made = graphs.answer(arrays)
    assert made is not None
    there = torch.isfinite(logits)
    answers = logits.shape[1]
    assert torch.equal(torch.isfinite(made[0][:, :answers]), there)
    assert torch.allclose(made[0][:, :answers][there], logits[there], atol=1e-5, rtol=0)
    assert torch.allclose(made[1], value, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "shape", [GEN_3, {**GEN_3, "layer_norm": True, "seat_view": "kept"}, ATTENDING]
)
def test_a_checkpoint_of_it_is_format_23_and_plays_as_it_was(tmp_path, shape):
    model = moved(network(answer_layers=2, **shape))
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    described = json.loads(path.with_suffix(".pt.json").read_text())
    assert described["format_version"] == READING_FORMAT == 23
    assert described["answer_layers"] == 2
    assert described.get("layer_norm", False) == shape.get("layer_norm", False)
    loaded, payload = load_inference_model(path)
    assert loaded.answer_layers == saved_answer_layers(payload["metadata"]) == 2
    with torch.no_grad():
        batch = batched(summed([4, 3]), view())
        for ours, theirs in zip(model(batch), loaded(batch), strict=True):
            assert torch.equal(ours, theirs)
    # A measure builds its network as the checkpoint's.
    assert _told_as([path])["answer_layers"] == 2
    save(path, network(answer_layers=1), torch.optim.Adam(model.parameters()), 1, {})
    # A pass written elsewhere may read as it does, but not the one an ONNX graph is made of.
    with pytest.raises(ValueError, match="'answer_layers': 1.*not exported"):
        export_checkpoint.read_as_ever(load_inference_model(path)[0], path)
    with pytest.raises(ValueError, match="not widened"):
        widen_checkpoint.widened(network(answer_layers=1), 192, 384, 2012)


def test_a_network_loads_only_a_checkpoint_whose_answers_read_as_its_own(tmp_path):
    paths = {}
    for layers in (0, 1, 2):
        model = network(answer_layers=layers)
        paths[layers] = tmp_path / f"{layers}.pt"
        save(paths[layers], model, torch.optim.Adam(model.parameters()), 1, {})
        load(paths[layers], network(answer_layers=layers))
    payload = torch.load(paths[0], weights_only=False)
    assert payload["format_version"] == FORMAT_VERSION
    assert "answer_layers" not in payload["metadata"]
    for theirs, mine in ((0, 2), (2, 0), (1, 2)):
        with pytest.raises(ValueError, match="answers of the checkpoint's network"):
            load(paths[theirs], network(answer_layers=mine))


def test_a_trained_network_is_made_to_read_the_cards_and_plays_as_it_did(tmp_path):
    narrow = network(seat_view="kept", **GEN_3)
    optimizer = torch.optim.Adam(narrow.parameters(), lr=1e-3)
    batch = batched(summed([4, 3]), view())
    logits, value = narrow(batch)
    (logits[torch.isfinite(logits)].pow(2).sum() + value.sum()).backward()
    optimizer.step()
    before = tmp_path / "before.pt"
    save(before, narrow, optimizer, 7, {"model_parameter_count": 1.0})
    after = tmp_path / "after.pt"
    subprocess.run(
        [
            *(sys.executable, str(ROOT / "tools" / "widen_checkpoint.py"), str(before)),
            *("--answer-layers", "2", "--output", str(after)),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        timeout=120,
    )
    wide, payload = load_inference_model(after)
    assert wide.answer_layers == 2 and wide.seat_view == "kept" and payload["step"] == 7
    assert payload["metadata"].get("model_parameter_count") != 1.0
    with torch.no_grad():
        for ours, theirs in zip(narrow(batch), wide(batch), strict=True):
            assert torch.equal(ours, theirs)
    # Its optimizer goes on: the weights it had with their moments, the new ones with none.
    going_on = torch.optim.Adam(wide.parameters())
    load(after, wide, going_on)
    assert going_on.param_groups[0]["lr"] == 1e-3
    kept = dict(wide.named_parameters())
    assert torch.equal(
        going_on.state[kept["score.0.weight"]]["exp_avg"],
        optimizer.state[dict(narrow.named_parameters())["score.0.weight"]]["exp_avg"],
    )
    assert not any(
        going_on.state.get(weight)
        for name, weight in kept.items()
        if name.startswith("reading_answers.")
    )
    with pytest.raises(ValueError, match="is not made"):
        widen_checkpoint.reading_cards(wide, 2, 2012)


def test_training_is_told_of_it():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    assert trainer_config(parser().parse_args(["train", "--answer-layers", "2"])).answer_layers == 2
    assert trainer_config(parser().parse_args(["train"])).answer_layers == 0
    with pytest.raises(ValueError, match="answer_layers"):
        TrainerConfig(answer_layers=1, critic=True, card_rows="cards")
    with pytest.raises(ValueError, match="answer_layers"):
        TrainerConfig(answer_layers=-1)
    with pytest.raises(ValueError, match="answer_layers"):
        PolicyValueNet(answer_layers=-1)


@pytest.mark.integration
@built
def test_a_run_of_it_goes_on_and_what_its_answers_read_by_moves(tmp_path):
    run = tmp_path / "run"
    trained = [
        *(sys.executable, "-m", "ygo_training", "train", "--device", "cpu", "--workers", "2"),
        *("--pool-threads", "2", "--pool-slots", "2", "--duels", "2", "--updates", "1"),
        *("--ppo-epochs", "1", "--minibatch", "64", "--seed", "45", "--opponents", "monarch"),
        *("--eval-every", "0", "--answer-layers", "2", "--run", str(run)),
    ]
    for more in ([], ["--continue"]):
        subprocess.run(
            [*trained, *more], cwd=ROOT, text=True, capture_output=True, timeout=300, check=True
        )
    states = []
    for version in (0, 1):
        path = run / "checkpoints" / f"model-{version:05d}.pt"
        described = json.loads(path.with_suffix(".pt.json").read_text())
        assert described["format_version"] == 23 and described["answer_layers"] == 2
        states.append(torch.load(path, weights_only=False)["model"])
    for name in ("reading_answers.read.weight", "reading_answers.layers.1.values.weight"):
        assert not torch.equal(states[0][name], states[1][name]), name
