"""A state that reads the cards of the seat's view once each has read the others,
from checkpoint format 19 (docs/gen-3-candidates.md, 1;
experiments/2026-12-16-attention-block-screen.md): each card brought to 96 numbers,
two layers of four heads with LayerNorm and residual connections, a LayerNorm after
them, then their mean, read by the state in place of the plain mean of the cards.
The input is the same. Its checkpoints say so, load only into a network that reads
its board as they do, and go on and are measured as any run's."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.test_answer_reading import summed
from tests.views import batched, library, view
from ygo_training.__main__ import _told_as
from ygo_training.checkpoints import (
    ATTENDED_FORMAT,
    answer_reading,
    load,
    load_inference_model,
    save,
)
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.graphs import Graphs
from ygo_training.model import (
    ATTENDED_HEADS,
    ATTENDED_LAYERS,
    ATTENDED_WIDTH,
    AttendedCards,
    PolicyValueNet,
    _AttendingLayer,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint
import widen_checkpoint

built = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)


def network(**built_as) -> PolicyValueNet:
    torch.manual_seed(3)
    return PolicyValueNet(**built_as).eval()


def tensors(arrays: dict) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(array) for name, array in arrays.items()}


def test_the_block_is_the_one_screened():
    block = network(board_representation="attended-mean").attended_cards
    assert (ATTENDED_WIDTH, ATTENDED_LAYERS, ATTENDED_HEADS) == (96, 2, 4)
    assert len(block.layers) == 2 and block.down.out_features == 96
    assert all(layer.heads == 4 for layer in block.layers)
    assert all(layer.forward_layers[0].out_features == 192 for layer in block.layers)


def test_a_layer_of_cards_that_read_each_other_is_multihead_attention_s_sums():
    torch.manual_seed(5)
    layer = _AttendingLayer(96, 4)
    # Begun as `nn.MultiheadAttention` begins its weights.
    assert not layer.attend_in.bias.any() and not layer.attend_out.bias.any()
    assert layer.attend_in.weight.abs().max() <= (6 / (96 + 3 * 96)) ** 0.5
    attention = nn.MultiheadAttention(96, 4, batch_first=True)
    with torch.no_grad():
        attention.in_proj_weight.copy_(layer.attend_in.weight)
        attention.in_proj_bias.copy_(torch.randn(3 * 96) * 0.1)
        layer.attend_in.bias.copy_(attention.in_proj_bias)
        attention.out_proj.weight.copy_(layer.attend_out.weight)
        attention.out_proj.bias.copy_(torch.randn(96) * 0.1)
        layer.attend_out.bias.copy_(attention.out_proj.bias)
    x = torch.randn(3, 7, 96)
    attending = torch.tensor([[True] * 7, [True] * 3 + [False] * 4, [False, True] + [False] * 5])
    with torch.no_grad():
        read = layer.first(x)
        expected = x + attention(read, read, read, key_padding_mask=~attending)[0]
        expected = expected + layer.forward_layers(layer.second(expected))
        assert torch.allclose(layer(x, attending), expected, atol=1e-5, rtol=0)


def test_a_network_whose_cards_attend_begins_as_the_one_that_reads_their_mean():
    mean, attended = network(), network(board_representation="attended-mean")
    ours, theirs = mean.state_dict(), attended.state_dict()
    added = [name for name in theirs if name not in ours]
    assert added and all(name.startswith("attended_cards.") for name in added)
    card = mean.card_representation_dim
    for name, value in ours.items():
        if name == "state.0.weight":
            replaced = theirs[name]
            assert replaced.shape == (len(value), value.shape[1] - card + ATTENDED_WIDTH)
            assert torch.equal(replaced[:, ATTENDED_WIDTH:], value[:, card:])
            drawn = replaced[:, :ATTENDED_WIDTH]
            assert drawn.any() and drawn.abs().max() <= replaced.shape[1] ** -0.5
        else:
            assert torch.equal(theirs[name], value), name


def test_every_weight_of_the_block_learns_and_a_state_of_no_card_reads_nothing():
    attended = network(board_representation="attended-mean").train()
    batch = batched(summed([4, 3]), view())
    # The second decision has no card in its state, as a row a batch is
    # filled out with.
    assert batch["state_lengths"].tolist() == [2, 0]
    logits, value = attended(batch)
    assert torch.isfinite(value).all()
    assert torch.equal(torch.isfinite(logits), batch["action_mask"]), (
        "an answer offered has a score, and only those"
    )
    (logits[torch.isfinite(logits)].sum() + value.sum()).backward()
    for name, parameter in attended.attended_cards.named_parameters():
        assert parameter.grad is not None and parameter.grad.any(), name
        assert torch.isfinite(parameter.grad).all(), name
    assert attended.state[0].weight.grad[:, :ATTENDED_WIDTH].any()
    # A state of no card reads 0, as the plain mean reads it.
    block = attended.attended_cards
    nothing = block(torch.randn(2, 3, block.down.in_features), torch.zeros(2, 3, dtype=torch.bool))
    assert torch.equal(nothing, torch.zeros(2, ATTENDED_WIDTH))
    none = block(torch.randn(2, 0, block.down.in_features), torch.zeros(2, 0, dtype=torch.bool))
    assert none.shape == (2, ATTENDED_WIDTH) and not none.any()


def test_a_decision_reads_the_same_alone_and_filled_out_as_a_call_from_graphs():
    attended = network(board_representation="attended-mean")
    arrays = library().batch([summed([4, 3]), view(), summed([1, 2])])
    with torch.no_grad():
        logits, value = attended(tensors(arrays))
    graphs = Graphs(attended, "cpu", largest=4)
    graphs.begin_update()
    # Three decisions filled out to four, the cards of each state to 96.
    made = graphs.answer(arrays)
    assert made is not None
    there = torch.isfinite(logits)
    answers = logits.shape[1]
    assert torch.equal(torch.isfinite(made[0][:, :answers]), there)
    assert torch.allclose(made[0][:, :answers][there], logits[there], atol=1e-5, rtol=0)
    assert torch.allclose(made[1], value, atol=1e-5, rtol=0)


@pytest.mark.parametrize("reading", [{}, {"member_values": "levels", "effect_index": "kinds"}])
def test_a_checkpoint_whose_cards_attend_is_format_19_and_plays_as_it_was(tmp_path, reading):
    model = network(board_representation="attended-mean", **reading)
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    payload = torch.load(path, weights_only=False)
    assert payload["format_version"] == ATTENDED_FORMAT == 19
    assert payload["metadata"]["board_representation"] == "attended-mean"
    described = json.loads(path.with_suffix(".pt.json").read_text())
    assert described["format_version"] == 19
    loaded, _ = load_inference_model(path)
    assert loaded.board_representation == "attended-mean"
    assert answer_reading(loaded) == answer_reading(model)
    with torch.no_grad():
        batch = batched(summed([4, 3]), view())
        for ours, theirs in zip(model(batch), loaded(batch), strict=True):
            assert torch.equal(ours, theirs)
    # A measure builds its network as the checkpoint's, as wide and reading
    # answers as it does.
    told = _told_as([path])
    assert told["board_representation"] == "attended-mean"
    assert {name: told[name] for name in reading} == reading
    with pytest.raises(ValueError, match="expected 'mean-pool'"):
        load(path, PolicyValueNet(**reading), expected_board_representation="mean-pool")
    # Not exported: a forward pass written elsewhere reads the plain mean.
    with pytest.raises(ValueError, match="not exported"):
        export_checkpoint.export(path, tmp_path / "exported", tmp_path / "vectors")
    with pytest.raises(ValueError, match="not widened"):
        widen_checkpoint.widened(loaded, 192, 384, 2012)


def test_a_run_s_board_is_one_it_knows():
    assert TrainerConfig(board_representation="attended-mean").board_representation == (
        "attended-mean"
    )
    with pytest.raises(ValueError, match="board_representation is one of"):
        TrainerConfig(board_representation="attention")
    with pytest.raises(ValueError, match="Unknown board representation"):
        PolicyValueNet(board_representation="attention")
    assert isinstance(network(board_representation="attended-mean").attended_cards, AttendedCards)
    assert not hasattr(network(), "attended_cards")


@pytest.mark.integration
@built
def test_a_run_whose_cards_attend_goes_on_and_is_measured_as_its_checkpoint(tmp_path):
    """The measure names no board: it reads the checkpoint's."""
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
        "--board-representation",
        "attended-mean",
        "--run",
        str(run),
    ]
    for more in ([], ["--continue"]):
        subprocess.run(
            [*trained, *more], cwd=ROOT, text=True, capture_output=True, timeout=300, check=True
        )
    for version in (0, 1):
        described = json.loads((run / "checkpoints" / f"model-{version:05d}.pt.json").read_text())
        assert described["format_version"] == 19
        assert described["board_representation"] == "attended-mean"
    first = torch.load(run / "checkpoints" / "model-00000.pt", weights_only=False)["model"]
    last = torch.load(run / "checkpoints" / "model-00001.pt", weights_only=False)["model"]
    assert not torch.equal(
        first["attended_cards.layers.0.attend_in.weight"],
        last["attended_cards.layers.0.attend_in.weight"],
    )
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
