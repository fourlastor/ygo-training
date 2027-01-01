"""A network shown the other player's cards that follow by elimination from those its seat
was shown (experiments/2027-01-01-shown-what-elimination-tells.md): what its checkpoint
says, how its seats are set, and where it is refused.  What the seat is shown is held to the
duel in crates/ygo-env/src/recall_check.rs."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training.checkpoints import CERTAIN_FORMAT, load_inference_model, save
from ygo_training.model import PolicyValueNet
from ygo_training.pool import DuelPool, seat_of

ROOT = Path(__file__).resolve().parents[1]


def network(view: str) -> PolicyValueNet:
    torch.manual_seed(5)
    return PolicyValueNet(embedding_dim=8, hidden_dim=16, seat_view=view)


def written(path: Path) -> Path:
    model = network("certain")
    save(path, model, torch.optim.Adam(model.parameters()), 7, {})
    return path


def test_its_checkpoint_says_what_it_is_shown(tmp_path: Path):
    path = written(tmp_path / "model.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format_version"] == CERTAIN_FORMAT == 25
    assert payload["metadata"]["seat_view"] == "certain"
    assert load_inference_model(path)[0].seat_view == "certain"


def test_it_has_the_weights_of_a_network_shown_all_a_player_can_tell():
    certain, full = network("certain").state_dict(), network("full").state_dict()
    assert certain.keys() == full.keys()
    assert all(torch.equal(certain[name], full[name]) for name in full)


def test_it_is_refused_a_seat_in_a_room(tmp_path: Path):
    done = subprocess.run(
        [sys.executable, "-m", "ygo_training", "edopro", str(written(tmp_path / "model.pt"))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0 and "what elimination tells" in done.stderr


@pytest.mark.integration
def test_its_seats_are_full_ones():
    """Until a card is worked out it is shown what a full seat is, array for array."""
    rounds = []
    for view in ("certain", "full"):
        seat = seat_of(network(view))
        setup = {"seed": 3, "decks": ["blackwing", "monarch"], "seats": [seat, seat], "limit": 60}
        with DuelPool(ROOT, threads=1, slots=1) as pool:
            pool.submit([setup])
            rounds.append({name: np.array(held) for name, held in pool.step([]).arrays.items()})
    assert rounds[0].keys() == rounds[1].keys()
    assert all(np.array_equal(rounds[0][name], rounds[1][name]) for name in rounds[0])
