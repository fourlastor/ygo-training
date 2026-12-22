"""A network trained on what its seat keeps of the other player's cards, from
checkpoint format 20 (experiments/2026-12-17-kept-cards-and-belief-head.md):
the cards the seat was shown and can still tell apart, as the policies'
projection keeps them (`Projection::observation_kept`), shown to the network's
seat in training and at play (`SeatSetup::kept` in crates/ygo-env). The input's
arrays are the same. Its checkpoints say so, load only into a network built as
they say, are seated so wherever they play, and are not exported."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ygo_training.__main__ import _told_as
from ygo_training.checkpoints import KEPT_FORMAT, load, load_inference_model, save
from ygo_training.config import TrainerConfig
from ygo_training.environment import LIBRARY, Environment
from ygo_training.model import PolicyValueNet
from ygo_training.pool import _setups

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint

built = pytest.mark.skipif(
    not (ROOT / LIBRARY).exists(), reason="the environment is not built: cargo build --release"
)


def test_a_checkpoint_trained_on_what_its_seat_keeps_is_format_20(tmp_path):
    torch.manual_seed(3)
    model = PolicyValueNet(seat_view="kept").eval()
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    payload = torch.load(path, weights_only=False)
    assert payload["format_version"] == KEPT_FORMAT == 20
    assert payload["metadata"]["seat_view"] == "kept"
    assert json.loads(path.with_suffix(".pt.json").read_text())["format_version"] == 20
    loaded, _ = load_inference_model(path)
    assert loaded.seat_view == "kept"
    # A measure builds its network as the checkpoint's, and seats it so.
    assert _told_as([path])["seat_view"] == "kept"
    with pytest.raises(ValueError, match="checkpoints.saved_seat_view"):
        load(path, PolicyValueNet())
    with pytest.raises(ValueError, match="--seat-view kept.*not exported"):
        export_checkpoint.export(path, tmp_path / "exported", tmp_path / "vectors")
    # One shown what a pilot is says nothing of it, as before.
    shown = tmp_path / "model-00002.pt"
    plain = PolicyValueNet().eval()
    save(shown, plain, torch.optim.Adam(plain.parameters()), 2, {})
    assert "seat_view" not in torch.load(shown, weights_only=False)["metadata"]
    assert "seat_view" not in _told_as([shown])
    assert load_inference_model(shown)[0].seat_view == "shown"


def test_a_run_s_seat_view_is_one_it_knows():
    assert TrainerConfig(seat_view="kept").seat_view == "kept"
    with pytest.raises(ValueError, match="seat_view is one of"):
        TrainerConfig(seat_view="whole")
    with pytest.raises(ValueError, match="A seat is shown one of"):
        PolicyValueNet(seat_view="whole")


def test_a_kept_seat_is_the_learner_s_its_past_selves_and_a_held_network_s_trained_on_it():
    seat = {"control": "caller", "kept": True}
    base = {"seed": 7, "opponent": "blackwing", "learner_player": 0}
    games = [
        {**base, "other": "checkpoint", "past_self": 2000},
        {**base, "other": "checkpoint"},
        {**base, "other": "pilot"},
        {**base, "other": "self"},
    ]
    seats = [setup["seats"] for setup in _setups("monarch", games, seat, 4096)]
    assert seats == [
        [seat, {"control": "caller", "kept": True}],
        [seat, {"control": "caller"}],
        [seat, {"control": "pilot"}],
        [seat, seat],
    ]
    # A held network is seated as it was trained, whatever the learner's seat.
    held = PolicyValueNet(seat_view="kept")
    plain = {"control": "caller"}
    seated = _setups("monarch", games[1:2], plain, 4096, held=held)[0]["seats"]
    assert seated == [plain, {"control": "caller", "kept": True}]
    seated = _setups("monarch", games[1:2], plain, 4096, held=PolicyValueNet())[0]["seats"]
    assert seated == [plain, {"control": "caller"}]


@pytest.mark.integration
@built
def test_a_kept_seat_plays_a_duel_and_only_a_caller_s_seat_keeps():
    environment = Environment()
    seats = [{"control": "caller", "kept": True}, {"control": "pilot"}]
    episode = environment.start({"seed": 7, "decks": ["blackwing", "monarch"], "seats": seats})
    for _ in range(4096):
        event = episode.advance()
        if event.get("over") is not None:
            break
        episode.choose(0)
    else:
        raise AssertionError("the duel did not end")
    seats = [{"control": "pilot", "kept": True}, {"control": "pilot"}]
    with pytest.raises(Exception, match="only a caller's seat does"):
        environment.start({"seed": 7, "decks": ["blackwing", "monarch"], "seats": seats})


@pytest.mark.integration
@built
@pytest.mark.parametrize(("seen", "written"), [("kept", 20), ("full", 21)])
def test_a_run_trained_on_more_than_a_pilot_is_shown_goes_on_and_is_measured_with_it(
    tmp_path, seen, written
):
    """What its seat keeps, or all a player can tell (`tests/test_full_view.py`).
    The measure names no view: it reads the checkpoint's."""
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
        "--seat-view",
        seen,
        "--run",
        str(run),
    ]
    for more in ([], ["--continue"]):
        subprocess.run(
            [*trained, *more], cwd=ROOT, text=True, capture_output=True, timeout=300, check=True
        )
    for version in (0, 1):
        described = json.loads((run / "checkpoints" / f"model-{version:05d}.pt.json").read_text())
        assert described["format_version"] == written
        assert described["seat_view"] == seen
    # Going on shown what a pilot is, the run is refused: its network was not.
    refused = subprocess.run(
        [*[part for part in trained if part not in ("--seat-view", seen)], "--continue"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    assert refused.returncode != 0
    assert "saved_seat_view" in refused.stderr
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
    assert record["evaluation"]["games"] == 2


@pytest.mark.integration
@built
def test_a_measure_counts_what_the_kept_view_would_name_at_each_decision(tmp_path):
    """`evaluate-suite --count-kept`: the network's seat shown what it is,
    the count summed in the case's summary over each of its decisions, and
    told by `tools/kept_cards.py`."""
    torch.manual_seed(5)
    model = PolicyValueNet().eval()
    checkpoint = tmp_path / "model-00001.pt"
    save(checkpoint, model, torch.optim.Adam(model.parameters()), 1, {})
    suite = tmp_path / "suite.json"
    case = {"name": "blackwing-vs-monarch", "learner": "blackwing", "opponent": "monarch"}
    suite.write_text(
        json.dumps({"name": "tiny", "primary": case["name"], "cases": [{**case, "games": 4}]})
    )
    measured = {}
    for counted in (False, True):
        output = tmp_path / f"measured-{counted}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ygo_training",
                "evaluate-suite",
                *("--device", "cpu", "--workers", "2", "--pool-threads", "2"),
                *("--pool-slots", "2", "--seed", "45", "--suite", str(suite)),
                *(["--count-kept"] if counted else []),
                "--output",
                str(output),
                str(checkpoint),
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=300,
            check=True,
        )
        measured[counted] = json.loads(output.read_text())["records"][0]["evaluation"]
    # Counting shows the network nothing: the same duels.
    assert measured[True]["outcomes"] == measured[False]["outcomes"]
    assert "kept" not in measured[False]
    kept = measured[True]["kept"]
    decisions = round(measured[True]["mean_decisions"] * measured[True]["games"])
    assert sum(kept["decisions"]) == decisions > 0
    assert all(len(spans) == 6 for spans in kept.values())
    for name in ("hand", "monsters", "spells"):
        assert all(more >= one for more, one in zip(kept["more"], kept[name], strict=True))
    import kept_cards

    told = kept_cards.report(tmp_path / "measured-True.json")
    assert told["decisions"] == decisions
    assert 0 <= told["any"]["share"] <= 1
