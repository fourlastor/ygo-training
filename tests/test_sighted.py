"""A network that sees the hidden cards, for training and its measures only
(experiments/2026-12-30-an-opponent-that-sees-the-cards.md): what its seat is shown,
what its checkpoint says, how one is made of a trained network, and where it is refused."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training.checkpoints import SIGHTED_FORMAT, load_inference_model, save
from ygo_training.model import PolicyValueNet
from ygo_training.pool import DuelPool, seat_of

ROOT = Path(__file__).resolve().parents[1]
HAND, THEIRS = 2, 1


def written(path: Path, view: str = "shown") -> PolicyValueNet:
    torch.manual_seed(5)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16, seat_view=view)
    optimizer = torch.optim.Adam(model.parameters())
    save(path, model, optimizer, 7, {})
    return model


def test_its_checkpoint_says_what_it_sees(tmp_path: Path):
    written(tmp_path / "model.pt", "sighted")
    payload = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)
    assert payload["format_version"] == SIGHTED_FORMAT == 24
    assert payload["metadata"]["seat_view"] == "sighted"
    assert load_inference_model(tmp_path / "model.pt")[0].seat_view == "sighted"


def test_it_is_made_of_a_trained_network_with_its_weights(tmp_path: Path):
    def made(view: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "tools/widen_checkpoint.py", str(tmp_path / f"{view}.pt")]
            + ["--seat-view", "sighted", "--output", str(tmp_path / f"{view}-sighted.pt")],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    before = written(tmp_path / "shown.pt")
    done = made("shown")
    assert done.returncode == 0, done.stderr
    after, payload = load_inference_model(tmp_path / "shown-sighted.pt")
    assert after.seat_view == "sighted" and payload["step"] == 7
    old, new = before.state_dict(), after.state_dict()
    assert set(old) == set(new) and all(torch.equal(old[name], new[name]) for name in old)
    written(tmp_path / "kept.pt", "kept")
    refused = made("kept")
    assert refused.returncode != 0 and "not one shown 'kept'" in refused.stderr


@pytest.mark.integration
def test_the_other_players_hand_is_named_to_it_and_to_no_other_seat():
    sighted, plain = (
        PolicyValueNet(embedding_dim=8, hidden_dim=16, seat_view=view)
        for view in ("sighted", "shown")
    )
    seats = [seat_of(sighted), seat_of(plain)]
    setups = [{"seed": 3, "decks": ["blackwing", "monarch"], "seats": seats, "limit": 60}]
    named, held = {0: 0, 1: 0}, {0: 0, 1: 0}
    with DuelPool(ROOT, threads=1, slots=1) as pool:
        pool.submit(setups)
        round_ = pool.step([])
        while not round_.finished:
            cards, whose, where = (
                np.asarray(round_.arrays[f"state_{name}"])
                for name in ("card", "controller", "location")
            )
            theirs = (whose == THEIRS) & (where == HAND)
            for row, player in enumerate(round_.player.tolist()):
                named[player] += int((cards[row][theirs[row]] > 0).sum())
                held[player] += int(theirs[row].sum())
            round_ = pool.step(np.zeros(len(round_), dtype=np.int64))
    # Every card of theirs in the hand, at each of its decisions.
    assert named[0] == held[0] > 0
    assert named[1] == 0 and held[1] > 0


def test_it_is_refused_a_seat_in_a_room(tmp_path: Path):
    written(tmp_path / "model.pt", "sighted")
    done = subprocess.run(
        [sys.executable, "-m", "ygo_training", "edopro", str(tmp_path / "model.pt")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0 and "never seated in a room" in done.stderr


def test_it_is_put_nowhere_for_others_to_play(tmp_path: Path):
    written(tmp_path / "sighted.pt", "sighted")
    written(tmp_path / "shown.pt")
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        found = {}
        for name in ("hf_models", "export_checkpoint"):
            spec = importlib.util.spec_from_file_location(name, ROOT / f"tools/{name}.py")
            assert spec is not None and spec.loader is not None
            found[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(found[name])
    finally:
        sys.path.remove(str(ROOT / "tools"))
    assert found["hf_models"].network(tmp_path / "shown.pt") > 0
    with pytest.raises(SystemExit, match="sees the hidden cards"):
        found["hf_models"].network(tmp_path / "sighted.pt")
    sighted = load_inference_model(tmp_path / "sighted.pt")[0]
    with pytest.raises(ValueError, match="more than a pilot is shown"):
        found["export_checkpoint"].exportable(sighted, tmp_path / "sighted.pt")
