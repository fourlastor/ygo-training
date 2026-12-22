"""`tools/web_client_reading.py`: a duel the web client saved, read again
beside other answers, played on from the person's decisions, and judged
where it stopped."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_web_client_duels import needs_the_environment, network, saved_by_a_page
from ygo_training.checkpoints import save
from ygo_training.environment import Environment
from ygo_training.model import PolicyValueNet
from ygo_training.pool import DuelPool, evaluate_games

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "web_client_reading", ROOT / "tools/web_client_reading.py"
)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
# Registered as an import would be, so that its workers find its functions.
sys.modules["web_client_reading"] = tool
SPEC.loader.exec_module(tool)


@pytest.fixture(scope="module")
def environment():
    with Environment(ROOT) as opened:
        yield opened


def kept_as_a_file(tmp_path: Path, saved: dict) -> Path:
    path = tmp_path / "claudi-oh-duel.json"
    path.write_text(json.dumps({"format": 1, "replay": json.dumps(saved)}), encoding="utf8")
    return path


def checkpoint_of(tmp_path: Path, model: torch.nn.Module) -> Path:
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    return path


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("seen", ["shown", "kept", "full"])
def test_a_duel_played_on_from_a_cut_is_the_persons_to_it_and_then_the_answer_named(
    environment, seen
):
    model = network(3, seen)
    saved, record = saved_by_a_page(environment, model, seat=0)
    # Played whole with the person's seat handed over, it is the duel saved:
    # the person's answers as recorded, the network's as the checkpoint gives them.
    views, over = tool.played(environment, model, saved)
    assert over["record"]["responses"] == record["responses"]
    assert views and all(int(view["player"]) == 1 for view in views)
    # The person's decisions are shown as the checkpoint, asked at them, was
    # trained to be.
    assert all(("told" in view) == (seen == "full") for view in views)

    found = tool.departures(environment, model, views)
    assert found, "the pilot and the network part at a command of the pilot's"
    branch = found[0]
    cut = branch["answer"]
    _, theirs = tool.played(
        environment, model, saved, cut=cut, answer="person", shown=branch["view"]
    )
    _, its = tool.played(environment, model, saved, cut=cut, answer="network")
    # Both are the duel saved up to the cut; there one gives the person's
    # answer and the other the checkpoint's, which is another.
    assert theirs["record"]["responses"][: cut + 1] == record["responses"][: cut + 1]
    assert its["record"]["responses"][:cut] == record["responses"][:cut]
    assert its["record"]["responses"][cut] != record["responses"][cut]
    # A playout of a seed is the same playout every time.
    once = tool.played(environment, model, saved, cut=cut, answer="network", sampled=7)[1]
    again = tool.played(environment, model, saved, cut=cut, answer="network", sampled=7)[1]
    assert once["record"]["responses"] == again["record"]["responses"]
    with pytest.raises(ValueError, match="named by the view"):
        tool.played(environment, model, saved, cut=cut, answer="person")


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("seen", ["shown", "full"])
def test_a_duel_the_network_answered_alone_is_played_on_alone(environment, seen):
    model = network(3, seen)
    saved, record = saved_by_a_page(environment, model, seat=1, alone=True)
    # The network places its own cards, as it did on the page: played whole, the duel saved.
    views, over = tool.played(environment, model, saved)
    assert over["record"]["responses"] == record["responses"]
    found = tool.departures(environment, model, views)
    assert found, "the pilot and the network part at a command of the pilot's"
    cut = found[0]["answer"]
    _, theirs = tool.played(
        environment, model, saved, cut=cut, answer="person", shown=found[0]["view"]
    )
    _, its = tool.played(environment, model, saved, cut=cut, answer="network")
    assert theirs["record"]["responses"][: cut + 1] == record["responses"][: cut + 1]
    assert its["record"]["responses"][cut] != record["responses"][cut]


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("seen", ["shown", "full"])
def test_every_reading_is_said(environment, tmp_path, capsys, seen):
    # A checkpoint is loaded at the network's own sizes.
    torch.manual_seed(5)
    model = PolicyValueNet(board_representation="mean-pool", seat_view=seen).eval()
    saved, _ = saved_by_a_page(environment, model, seat=1)
    path = kept_as_a_file(tmp_path, saved)
    checkpoint = checkpoint_of(tmp_path, model)

    tool.beside(argparse.Namespace(checkpoint=checkpoint, saved=[path], other=checkpoint))
    said = capsys.readouterr().out
    # The page's duel stops part of the way: no one has won it.
    assert ": stopped before its end, " in said and " won, " not in said
    told = [line for line in said.splitlines() if "decisions of the network" in line]
    assert len(told) == 1
    # The same checkpoint beside itself answers every decision alike.
    decisions = int(told[0].split()[0])
    assert f"the other checkpoint's in {decisions}" in told[0]
    assert ("the pilot's answer in " in told[0]) == (seen == "shown")
    assert ("no pilot beside it" in told[0]) == (seen == "full")
    assert " NET [" in said
    last = [line for line in said.splitlines() if " NET [" in line][-1]
    its = float(last.split(" ch=")[1].split()[0])

    tool.what_if(
        argparse.Namespace(
            checkpoint=checkpoint, saved=[path], playouts=2, every_kind=False, workers=2
        )
    )
    said = capsys.readouterr().out
    assert "played whole, the duel recorded" in said
    assert " | yours " in said and "/2 (" in said

    # The page's duel stops part of the way, as a surrender leaves one.
    tool.stopped(argparse.Namespace(checkpoint=checkpoint, saved=[path]))
    said = capsys.readouterr().out
    assert "passed over" not in said
    lines = said.splitlines()
    person = [line for line in lines if "chances at their last decision (" in line]
    assert len(person) == 1
    assert 0.0 <= float(person[0].rsplit(": ", 1)[1]) <= 1.0
    # The network's chances where it last answered, told as the person's:
    # the same reading as the last of its decisions read beside.
    theirs = [line for line in lines if "told as the person's: " in line]
    assert len(theirs) == 1
    assert float(theirs[0].rsplit(": ", 1)[1]) == pytest.approx(1.0 - its, abs=0.011)
    assert sum("median" in line and "of 1 duels" in line for line in lines) == 2


def a_game(**changed: Any) -> dict[str, Any]:
    """A game of `seated`, the person in seat 1."""
    game = {
        "record": {
            "decks": [
                {"main": [1, 2, 3, 4, 5, 6], "extra": [9]},
                {"main": [11, 12, 13, 14, 15, 16], "extra": [19, 18]},
            ],
            "seed": [1, 2, 3, 4],
            "responses": [[0, "00000000"]],
            "start_lp": 8000,
        },
        "seat": 1,
        "against": "toon",
        "named": "blackwing",
    }
    return {**game, **changed}


def test_a_pairing_is_dealt_anew_from_its_list_and_each_deal_played_from_both_seats():
    deals = tool.new_deals(a_game(), 2)
    assert len(deals) == 4
    for deal in range(2):
        first, second = deals[2 * deal], deals[2 * deal + 1]
        # The person's Deck at the seat the network plays it from, in both
        # dealt alike, and the network's at the other: one deal, both seats.
        assert (first["learner_player"], second["learner_player"]) == (0, 1)
        assert first["record"]["decks"] == second["record"]["decks"][::-1]
        assert sorted(first["record"]["decks"][0]["main"]) == [11, 12, 13, 14, 15, 16]
        assert sorted(first["record"]["decks"][1]["main"]) == [1, 2, 3, 4, 5, 6]
        assert first["seed"] == second["seed"]
        assert first["record"]["seed"] == second["record"]["seed"] != [1, 2, 3, 4]
        # The rules stay the record's; no answer is given.
        assert first["record"]["start_lp"] == 8000 and first["record"]["responses"] == []
        assert first["alone"] and first["other"] == "checkpoint"
        assert first["opponent"] == "toon" and first["learner"] == "blackwing"
    assert deals[0]["seed"] + 1 == deals[2]["seed"]
    assert deals[0]["record"]["decks"] != deals[2]["record"]["decks"]

    # The same list in another order is dealt the same; against another deck, otherwise.
    record = a_game()["record"]
    reordered = {
        **record,
        "decks": [record["decks"][0], {"main": [16, 15, 14, 13, 12, 11], "extra": [18, 19]}],
    }
    assert tool.new_deals(a_game(record=reordered), 2) == deals
    assert tool.new_deals(a_game(against="pyramid"), 1)[0]["seed"] != deals[0]["seed"]

    # The game's own deal is its record's, its answers left out.
    same = tool.same_deal(a_game())
    assert same["learner_player"] == 1 and same["alone"]
    assert same["record"] == {**record, "responses": []}


def test_the_seated_reading_takes_each_person_alike_and_each_deck_beside():
    def game(file, person, against, seat, result, deck, pool, never):
        return {
            "file": file,
            "person": person,
            "against": against,
            "seat": seat,
            "result": result,
            "pool": pool,
            "never_met": never,
            "pairing": (deck, (), against),
        }

    mine, theirs = (1, 2, 3), (4, 5, 6)
    games = [
        game("a1.json", "A", "toon", 0, 1.0, mine, [None, 0.5], 0.1),
        game("a2.json", "A", "pyramid", 1, 0.0, mine, [None, 0.5], 0.1),
        game("b1.json", "B", "toon", 0, 1.0, theirs, ["heroes", 0.9], 0.0),
        game("b2.json", "B", "toon", 1, None, theirs, ["heroes", 0.9], 0.0),
    ]
    played = {
        "same": [1.0, 1.0, 0.0, 1.0],
        "pairings": {
            (mine, (), "toon"): [1.0, 1.0, 1.0, 0.0],
            (mine, (), "pyramid"): [0.0, 0.0, 1.0, 1.0],
            (theirs, (), "toon"): [1.0, 1.0, 1.0, 1.0],
        },
    }
    told = tool.told_seated(games, played)
    lines = told["text"].splitlines()

    def number(title: str) -> tuple[float, float]:
        """The mean and the standard error told on the line of ``title``."""
        found = [line for line in lines if line.strip().startswith(title + ":")]
        assert len(found) == 1, title
        mean, error = found[0].rsplit(": ", 1)[1].split(" ± ")
        return float(mean), float(error)

    assert "Played to their end: 3 duels of 2 persons" in told["text"]
    # Person A won one of two, B their one: 0.75 each alike, 0.25 apart.
    assert number("the persons won") == pytest.approx((0.75, 0.25))
    # On the same deals the network won both of A's and lost B's.
    assert number("the network in their seats, the same deals") == pytest.approx((0.5, 0.5))
    # With A's deck 0.75 and 0.5 on new deals, with B's 1.
    assert number("the network with their decks, new deals at the same rungs") == pytest.approx(
        (0.8125, 0.1875), abs=0.001
    )
    # The 71 against toon 0.88, against pyramid 0.81: A's 0.845, B's 0.88.
    assert number("the 71 tournament decks against the same rungs") == pytest.approx(
        (0.8625, 0.0175), abs=0.001
    )
    # A's deck 0.22 under the 71 at its rungs, B's 0.12 over.
    assert number("the network with their decks less the 71") == pytest.approx(
        (-0.05, 0.17), abs=0.001
    )
    told_less = [line for line in lines if "the persons' less the network's" in line]
    # The same deals: A's 0 and -1, B's 1; the new deals: A's 0.25 and -0.5, B's 0.
    assert told_less == [
        "    the persons' less the network's: +0.250 ± 0.750",
        "    the persons' less the network's: -0.062 ± 0.062",
    ]
    assert (
        "  the same deals, duels: both won 1, the person alone 1, the network alone 1, "
        "neither 0" in lines
    )
    assert (
        "Stopped before their end: 1 duels; on the same deals the network in their seats won 1"
        in lines
    )
    # A's list against toon 0.75 - 0.88, against pyramid 0.5 - 0.81: -0.22.
    assert "  a list of their own, 10% never met, 2 rungs: -0.220" in lines
    assert "  heroes (90% of it), 0% never met, 1 rung: +0.120" in lines
    assert "  lists of the pool, each deck alike: +0.120 ± 0.000 of 1 decks" in lines
    assert "  lists of their own, each deck alike: -0.220 ± 0.000 of 1 decks" in lines
    # What is kept holds rates and shares, no list.
    kept = told["kept"]
    assert len(kept["games"]) == 4 and len(kept["decks"]) == 2
    assert all("record" not in found and "pairing" not in found for found in kept["games"])
    assert kept["games"][1]["new"] == 0.5 and kept["games"][3]["result"] is None
    assert [round(found["edge"], 3) for found in kept["decks"]] == [0.12, -0.22]
    assert tool.ended(None, 0) is None and tool.ended(2, 1) == 0.5 and tool.ended(1, 1) == 1.0


def test_a_game_alone_has_no_pilot_at_either_seat():
    with pytest.raises(ValueError, match="networks at both seats"):
        evaluate_games(
            None,
            None,
            "cpu",
            learner="blackwing",
            assignments=[
                {"index": 0, "seed": 1, "opponent": "toon", "learner_player": 0, "alone": True}
            ],
            limit=10,
        )


@pytest.mark.integration
@needs_the_environment
@pytest.mark.parametrize("seen", ["shown", "full"])
def test_a_persons_deal_played_again_in_the_pool_is_the_duel_the_network_plays_from_their_seat(
    environment, seen
):
    model = network(3, seen)
    saved, _ = saved_by_a_page(environment, model, seat=1, alone=True)
    # The person's seat handed over at its first question: the network at both seats.
    _, over = tool.played(environment, model, saved, cut=0, answer="network")
    record, names = tool.recorded(environment, saved)
    game = {"record": record["record"], "seat": 0, "against": names[1], "named": names[0]}
    with DuelPool(ROOT, threads=1, slots=4) as pool:
        alone, placed = evaluate_games(
            pool,
            model,
            "cpu",
            learner=names[0],
            assignments=[
                {**tool.same_deal(game), "index": 0, "keep_record": True},
                {**tool.same_deal(game), "index": 1, "alone": False},
            ],
            limit=4096,
            held=model,
        )
    assert alone["record"]["responses"] == over["record"]["responses"]
    # Alone, the network places its own cards; with its pilot beside it, the pilot does. One
    # shown all a player can tell is asked for no zone either way: its seat draws them.
    assert any(asked.startswith("Place:") for asked in alone["learner_answers"]) == (seen != "full")
    assert not any(asked.startswith("Place:") for asked in placed["learner_answers"])
    if seen == "full":
        assert placed["digest"] == alone["digest"]


@pytest.mark.integration
@needs_the_environment
def test_the_seated_reading_is_said(environment, tmp_path, capsys):
    torch.manual_seed(5)
    model = PolicyValueNet(board_representation="mean-pool").eval()
    checkpoint = checkpoint_of(tmp_path, model)
    paths = []
    for name, limit in (("whole", 4096), ("cut", 150)):
        saved, _ = saved_by_a_page(environment, model, seat=1, alone=True, limit=limit)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"format": 1, "replay": json.dumps(saved)}), encoding="utf8")
        paths.append(path)
    index = tmp_path / "index.json"
    index.write_text(
        json.dumps([{"token": path.stem, "browser": "someone"} for path in paths]),
        encoding="utf8",
    )
    output = tmp_path / "seated.json"
    tool.seated(
        argparse.Namespace(
            checkpoint=checkpoint,
            saved=paths,
            index=index,
            trained=tool.TRAINED,
            deals=1,
            limit=4096,
            device="cpu",
            threads=1,
            slots=8,
            torch_threads=1,
            output=output,
        )
    )
    said = capsys.readouterr().out
    lines = said.splitlines()
    assert lines[0].startswith("whole.json: the person first with monarch (0% of its cards")
    assert " against blackwing: " in lines[0] and " on 2 new duels" in lines[0]
    assert lines[1].startswith("cut.json: ") and ": stopped before its end; " in lines[1]
    assert "Played to their end: 1 duels of 1 persons" in said
    assert "Stopped before their end: 1 duels" in said
    # One list against one deck: a single pairing.
    assert "  monarch (100% of it), 0% never met, 1 rung: " in said
    kept = json.loads(output.read_text(encoding="utf8"))
    assert [found["person"] for found in kept["games"]] == ["someone", "someone"]
    assert len(kept["decks"]) == 1
