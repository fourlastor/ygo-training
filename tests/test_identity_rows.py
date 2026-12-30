"""A card's identity as a row of its own, from checkpoint format 17
(docs/gen-3-candidates.md, 15): made of the two halves it replaces, a network
of a row each begins as the network of halves, every other weight the same;
a code it has no row of reads zeros; its checkpoints keep its cards, load
only into a network of the same, and go on and are measured as any run's."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.views import ACTIVATE, MONSTER, OTHER_MONSTER, PASS, batched, card, choice, named, view
from ygo_training.card_rows import database_codes
from ygo_training.card_table import DESCRIPTIONS, CardTable
from ygo_training.checkpoints import (
    FORMAT_VERSION,
    ROWS_FORMAT,
    card_options,
    load,
    load_inference_model,
    save,
    saved_card_options,
    saved_card_rows,
)
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY
from ygo_training.model import CardIdentityEmbedding, CardRowEmbedding, PolicyValueNet
from ygo_training.ppo_trainer import PpoTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint

CODES = database_codes(ROOT)
built = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)
TOLD = [{}, {"descriptions": True, "hide_identities": 0.25}]


def shown() -> dict:
    """A decision with two cards of the seat on the field, each named by an answer."""
    return view(
        cards=[card(MONSTER), card(OTHER_MONSTER, attacking=True)],
        choices=[
            choice(ACTIVATE, named(0)),
            choice(ACTIVATE, named(1, OTHER_MONSTER)),
            choice(PASS),
        ],
    )


def halves(seed: int = 3, width: int = 12) -> CardIdentityEmbedding:
    torch.manual_seed(seed)
    return CardIdentityEmbedding(width)


def test_the_cards_are_every_card_of_the_databases_and_0_in_order():
    assert int(CODES[0]) == 0
    assert bool((CODES[1:] > CODES[:-1]).all())
    assert {MONSTER, OTHER_MONSTER} <= set(CODES.tolist())
    # Some 14,700 cards, against 65,536 rows of each half.
    assert 10_000 < len(CODES) < 20_000


def test_a_card_s_row_is_its_two_halves_and_a_code_without_one_reads_zeros():
    made = halves()
    rows = CardRowEmbedding.of_halves(made, torch.tensor([0, 5, 70_000, 123_456]))
    asked = torch.tensor([[5, 6, 70_000, 2**31, 0, 123_456]])
    with torch.no_grad():
        read, expected = rows(asked), made(asked)
    for at in (0, 2, 4, 5):
        assert torch.equal(read[0, at], expected[0, at])
    assert not read[0, 1].any() and not read[0, 3].any()
    # The row of zeros never learns.
    rows(asked).mul(torch.randn(1, 6, 12)).sum().backward()
    assert rows.table.weight.grad is not None
    assert not rows.table.weight.grad[-1].any()
    assert rows.table.weight.grad[:-1].any()


def test_cards_out_of_order_without_0_or_past_32_bits_are_refused():
    for codes in ([5, 0], [0, 5, 5], [5, 7], [0, 2**32]):
        with pytest.raises(ValueError):
            CardRowEmbedding(torch.tensor(codes), 4)


def test_a_network_of_a_row_each_begins_as_the_network_of_halves():
    torch.manual_seed(3)
    of_halves = PolicyValueNet().eval()
    torch.manual_seed(3)
    of_rows = PolicyValueNet(identity_codes=CODES).eval()
    assert of_halves.card_rows == "halves" and of_rows.card_rows == "cards"
    theirs = of_rows.state_dict()
    for name, value in of_halves.state_dict().items():
        if not name.startswith("card_identity."):
            assert torch.equal(theirs[name], value), name
    with torch.no_grad():
        asked = CODES.reshape(1, -1)
        assert torch.equal(of_rows.card_identity(asked), of_halves.card_identity(asked))
        batch = batched(shown(), view())
        for ours, theirs_ in zip(of_halves(batch), of_rows(batch), strict=True):
            assert torch.equal(ours, theirs_)
    # Some 2.4 million weights where the halves have 7.2.
    assert sum(value.numel() for value in of_rows.parameters()) < 0.4 * sum(
        value.numel() for value in of_halves.parameters()
    )


@pytest.mark.parametrize("told", TOLD)
def test_a_checkpoint_of_a_row_each_is_format_17_and_loads_to_play_as_it_was(tmp_path, told):
    table = CardTable.read(DESCRIPTIONS) if told else None
    torch.manual_seed(3)
    model = PolicyValueNet(cards=table, identity_codes=CODES, **told)
    with torch.no_grad():
        # A row learnt away from its halves.
        model.card_identity.table.weight[1].add_(1.0)
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    payload = torch.load(path, weights_only=False)
    assert payload["format_version"] == ROWS_FORMAT == 17
    assert saved_card_rows(payload["metadata"]) == "cards"
    assert saved_card_options(payload["metadata"]) == card_options(model)
    described = json.loads(path.with_suffix(".pt.json").read_text())
    assert described["format_version"] == 17 and described["card_rows"] == "cards"
    loaded, _ = load_inference_model(path)
    assert loaded.card_rows == "cards"
    assert torch.equal(loaded.card_identity.codes, CODES)
    model.play()
    model.eval()
    with torch.no_grad():
        for ours, theirs in zip(model(batched(shown())), loaded(batched(shown())), strict=True):
            assert torch.equal(ours, theirs)
    # Not as an ONNX graph; and a network told more of a card is not exported at all.
    with pytest.raises(ValueError, match="'card_rows': 'cards'.*not exported"):
        export_checkpoint.read_as_ever(loaded, path)
    if told:
        with pytest.raises(ValueError, match="told of a card beside its input"):
            export_checkpoint.export(path, tmp_path / "exported")


def test_a_network_of_a_row_each_loads_only_a_checkpoint_of_the_same_cards(tmp_path):
    torch.manual_seed(3)
    of_rows = PolicyValueNet(identity_codes=CODES)
    of_halves = PolicyValueNet()
    rows_path, halves_path = tmp_path / "model-00001.pt", tmp_path / "model-00002.pt"
    save(rows_path, of_rows, torch.optim.Adam(of_rows.parameters()), 1, {})
    save(halves_path, of_halves, torch.optim.Adam(of_halves.parameters()), 2, {})
    assert torch.load(halves_path, weights_only=False)["format_version"] == FORMAT_VERSION
    with pytest.raises(ValueError, match="as cards, this one as halves"):
        load(rows_path, PolicyValueNet())
    with pytest.raises(ValueError, match="as halves, this one as cards"):
        load(halves_path, PolicyValueNet(identity_codes=CODES))
    with pytest.raises(ValueError, match="a row for each of"):
        load(rows_path, PolicyValueNet(identity_codes=CODES[:-1]))
    load(rows_path, PolicyValueNet(identity_codes=CODES))


def test_a_run_s_cards_are_named_only_for_rows():
    with pytest.raises(ValueError, match="card_rows is one of"):
        TrainerConfig(card_rows="pairs")
    with pytest.raises(ValueError, match="identity_codes names"):
        TrainerConfig(identity_codes="model-00001.pt")


def config(**more) -> TrainerConfig:
    """A small run whose games the model plays, against pilots and itself."""
    return TrainerConfig(
        workers=2,
        duels=4,
        device="cpu",
        seed=29,
        opponent_decks=["monarch", "gishki"],
        self_play_duels=2,
        pool_threads=2,
        pool_slots=2,
        minibatch=32,
        ppo_epochs=1,
        **more,
    )


@built
@pytest.mark.integration
def test_a_run_of_a_row_each_plays_its_first_games_as_a_run_of_halves(tmp_path):
    """Its first games are the same; what it learns from them is its own, and
    a run of its checkpoint goes on with its cards."""
    torch.set_num_threads(2)
    with (
        PpoTrainer(ROOT, config(card_rows="cards")) as of_rows,
        PpoTrainer(ROOT, config()) as of_halves,
    ):
        assert of_rows.model.card_rows == "cards"
        first = of_rows.train_update(tmp_path / "rows-1.pt", 1)
        second = of_halves.train_update(tmp_path / "halves-1.pt", 1)
        assert first["rollout_decision_fingerprint"] == second["rollout_decision_fingerprint"]
        assert first["model_parameter_count"] == sum(
            value.numel() for value in of_rows.model.parameters()
        )
        assert first["model_parameter_count"] < second["model_parameter_count"]
    assert torch.load(tmp_path / "rows-1.pt", weights_only=False)["format_version"] == 17
    with PpoTrainer(
        ROOT, config(card_rows="cards", identity_codes=str(tmp_path / "rows-1.pt"))
    ) as goes_on:
        load(tmp_path / "rows-1.pt", goes_on.model, goes_on.optimizer)
        goes_on.train_update(None, 2)


@built
@pytest.mark.integration
def test_a_network_of_a_row_each_is_held_against_a_learner_of_halves(tmp_path):
    """As an exploiter, which starts as batch seven, plays its victim; and as
    a network measured against its point before."""
    torch.set_num_threads(2)
    torch.manual_seed(41)
    held = PolicyValueNet(identity_codes=CODES)
    path = tmp_path / "held.pt"
    save(path, held, torch.optim.Adam(held.parameters()), 7, {})
    with PpoTrainer(ROOT, config(opponent_checkpoint=str(path))) as trainer:
        assert trainer.model.card_rows == "halves"
        assert trainer.held is not None and trainer.held.card_rows == "cards"
        assert torch.equal(trainer.held.card_identity.codes.cpu(), CODES)
        trainer.train_update()


@pytest.mark.integration
@built
def test_a_run_of_a_row_each_goes_on_and_is_measured(tmp_path):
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
        "--card-rows",
        "cards",
        "--run",
        str(run),
    ]
    for more in ([], ["--continue"]):
        subprocess.run(
            [*trained, *more],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=300,
            check=True,
        )
    # The second goes on from the first's checkpoint, with its cards.
    for version in (0, 1):
        described = json.loads((run / "checkpoints" / f"model-{version:05d}.pt.json").read_text())
        assert described["format_version"] == 17
        assert described["card_rows"] == "cards"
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
