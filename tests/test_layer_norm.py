"""A network whose layers are normalised (`train --layer-norm`, checkpoint format 22): what each
layer before a ReLU gives keeps one size, whatever the size of what it reads; its weights begin
as those of the network without; its checkpoints say so and load only into a network alike."""

import json
import sys
from pathlib import Path

import pytest
import torch

from tests.views import MONSTER, OTHER_MONSTER, batched, card, view
from ygo_training.checkpoints import (
    FORMAT_VERSION,
    NORMED_FORMAT,
    load,
    load_inference_model,
    save,
    saved_layer_norm,
)
from ygo_training.config import TrainerConfig
from ygo_training.model import NormedLinear, PolicyValueNet
from ygo_training.muon import matrices

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint
import widen_checkpoint

GEN_3 = {"member_values": "levels", "effect_index": "kinds"}


def network(**settings) -> PolicyValueNet:
    torch.manual_seed(3)
    return PolicyValueNet(**settings).eval()


@pytest.mark.parametrize("shape", [{}, GEN_3, {**GEN_3, "seat_view": "full"}])
def test_it_begins_with_the_weights_of_the_network_without(shape):
    ours, theirs = network(**shape).state_dict(), network(layer_norm=True, **shape).state_dict()
    for name, value in ours.items():
        assert torch.equal(theirs[name], value), name
    new = set(theirs) - set(ours)
    assert {name.rsplit(".", 1)[1] for name in new} == {"gain", "shift", "weight", "bias"}
    assert {name for name in new if name.endswith((".weight", ".bias"))} == {
        "board_norm.weight",
        "board_norm.bias",
    }
    # Every layer that a ReLU follows, and no other: not the scores nor the value.
    normed = {name.removesuffix(".gain") for name in new if name.endswith(".gain")}
    assert normed == {
        *("card_numeric.0", "card_numeric.2", "placed_card_encoder.0", "context_encoder.0"),
        *("action_member_encoder.0", "state.0", "state.2", "action.0", "score.0", "value.0"),
        *(("note_encoder.0",) if shape.get("seat_view") == "full" else ()),
    }


def test_what_a_layer_gives_keeps_one_size_whatever_it_reads():
    layer = NormedLinear.of(torch.nn.Linear(40, 24))
    plain = torch.nn.Linear(40, 24)
    plain.weight, plain.bias = layer.weight, layer.bias
    given = torch.randn(7, 3, 40)
    for size in (0.01, 1.0, 100.0):
        found = layer(given * size)
        assert found.mean(-1).abs().max() < 1e-5
        assert (found.std(-1, unbiased=False) - 1.0).abs().max() < 1e-2
        raw = plain(given * size)
        assert torch.allclose(found, torch.nn.functional.layer_norm(raw, (24,)), rtol=0, atol=1e-6)


def test_it_answers_as_a_network_does_and_every_weight_of_it_learns():
    model = network(layer_norm=True, **GEN_3).train()
    cards = [card(MONSTER), card(OTHER_MONSTER)]
    batch = batched(view(cards=cards), view(life_points=[2000, 7000]))
    logits, value = model(batch)
    assert torch.equal(torch.isfinite(logits), batch["action_mask"].bool())
    assert value.abs().max() <= 1.0
    (logits[torch.isfinite(logits)].pow(2).sum() + value.pow(2).sum()).backward()
    for part in (model.state, model.action, model.score, model.value):
        assert part[0].gain.grad.any() and part[0].shift.grad.any() and part[0].weight.grad.any()
    assert model.board_norm.weight.grad.any()
    # Muon's are the matrices of the same layers as without, and none of what normalises them.
    theirs = matrices(network(**GEN_3))
    assert sorted(map(tuple, (w.shape for w in matrices(model)))) == sorted(
        map(tuple, (w.shape for w in theirs))
    )


def test_a_checkpoint_of_it_is_format_22_and_plays_as_it_was(tmp_path):
    model = network(layer_norm=True, seat_view="kept", **GEN_3)
    with torch.no_grad():
        for weight in model.parameters():
            weight.add_(torch.randn_like(weight) * 0.01)
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    described = json.loads(path.with_suffix(".pt.json").read_text())
    assert described["format_version"] == NORMED_FORMAT == 22
    assert described["layer_norm"] is True and described["seat_view"] == "kept"
    loaded, payload = load_inference_model(path)
    assert loaded.layer_norm and saved_layer_norm(payload["metadata"])
    with torch.no_grad():
        for ours, theirs in zip(model(batched(view())), loaded(batched(view())), strict=True):
            assert torch.equal(ours, theirs)
    with pytest.raises(ValueError, match="not widened"):
        widen_checkpoint.widened(network(layer_norm=True), 192, 384, 2012)
    save(path, network(layer_norm=True), torch.optim.Adam(model.parameters()), 1, {})
    with pytest.raises(ValueError, match="normalises what its layers give"):
        export_checkpoint.export(path, tmp_path / "exported", tmp_path / "vectors")


def test_one_shown_what_its_seat_keeps_is_made_to_read_all_a_player_can_tell():
    narrow = network(layer_norm=True, seat_view="kept", **GEN_3)
    wide = widen_checkpoint.seeing_all(narrow, 2012)
    assert wide.layer_norm and wide.seat_view == "full"
    assert torch.equal(wide.state[0].gain, narrow.state[0].gain)


def test_a_network_loads_only_a_checkpoint_whose_layers_are_as_its_own(tmp_path):
    paths = {}
    for normed in (False, True):
        model = network(layer_norm=normed)
        paths[normed] = tmp_path / f"{normed}.pt"
        save(paths[normed], model, torch.optim.Adam(model.parameters()), 1, {})
        load(paths[normed], network(layer_norm=normed))
    payload = torch.load(paths[False], weights_only=False)
    assert payload["format_version"] == FORMAT_VERSION and "layer_norm" not in payload["metadata"]
    for theirs, mine in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="layers of the checkpoint's network"):
            load(paths[theirs], network(layer_norm=mine))


def test_training_is_told_of_it():
    from tests.test_cli import parser
    from ygo_training.__main__ import trainer_config

    assert trainer_config(parser().parse_args(["train", "--layer-norm"])).layer_norm
    assert not trainer_config(parser().parse_args(["train"])).layer_norm
    with pytest.raises(ValueError, match="layer_norm"):
        TrainerConfig(layer_norm=True, critic=True, card_rows="cards")
