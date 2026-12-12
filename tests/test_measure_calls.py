"""A measure's games taken forward by the pool's groups, and its calls answered
from graphs of fixed sizes, where its command names them (`pool.evaluate_games`:
``grouped``, ``graphs``, ``held_graphs``; `evaluate-suite --pool-groups`,
`--inference-graphs`). They are the games of every duel taken together and every
call as it is, where no two answers of a decision score the same to their last
digits; with none named, a measure is made as it always was."""

from __future__ import annotations

from pathlib import Path

import pytest

from ygo_training.environment import library_path
from ygo_training.orchestration import evaluation_assignments
from ygo_training.pool import DuelPool, evaluate_games

ROOT = Path(__file__).resolve().parents[1]
OPPONENTS = ["monarch", "heroes", "burn"]


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _built(), reason="the environment is not built: cargo build --release"),
]


def sure(seed: int):
    """A network as it is first drawn, its scores made far apart: no two
    answers score the same to their last digits."""
    import torch

    from ygo_training.model import PolicyValueNet

    torch.manual_seed(seed)
    model = PolicyValueNet()
    with torch.no_grad():
        model.score[-1].weight.mul_(150)
    return model.eval()


def games() -> list[dict]:
    """Games of the learner against each opponent, every other one against a
    checkpoint held in the other seat and the rest against the pilots."""
    return [
        {**game, "other": "checkpoint"} if game["index"] % 2 else game
        for game in evaluation_assignments(OPPONENTS, 4, 2012)
    ]


def played(results: list[dict]) -> list[dict]:
    """A measure's games but for their digests. Answers the network scores exactly alike (in
    the plain measure below, 107 of the 1,908 decisions of two answers or more, two copies of
    one card among them) can be taken the other way where a batch is laid out otherwise, by
    groups or graphs: the digest tells them apart (since 1e516f3b), nothing else of the game
    does."""
    return [{name: value for name, value in result.items() if name != "digest"} for result in results]


def test_a_measure_by_groups_and_graphs_plays_the_games_of_every_call_as_it_is():
    import torch

    from ygo_training.graphs import Graphs

    torch.set_num_threads(2)
    model, held = sure(5), sure(6)

    def measured(pool: DuelPool, **how) -> list[dict]:
        return evaluate_games(
            pool,
            model,
            "cpu",
            learner="blackwing",
            assignments=games(),
            limit=4096,
            held=held,
            **how,
        )

    with DuelPool(ROOT, threads=2, slots=4) as pool:
        plain = measured(pool)
    with DuelPool(ROOT, threads=2, slots=4, groups=2) as pool:
        begun: list[int] = []
        begin = pool.begin

        def counted(group: int, answers=()) -> None:
            begun.append(group)
            begin(group, answers)

        pool.begin = counted  # type: ignore[method-assign]
        graphs = Graphs(model, "cpu", largest=8)
        held_graphs = Graphs(held, "cpu", largest=8)
        fast = measured(pool, grouped=True, graphs=graphs, held_graphs=held_graphs)
        by_groups = len(begun)
        # Not grouped: every duel together, as one group, whatever the pool's.
        together = measured(pool)
    assert played(fast) == played(plain)
    assert together == plain
    assert sum(result["decisions"] for result in plain) > 100
    assert by_groups > 2 and len(begun) == by_groups
    for found in (graphs, held_graphs):
        assert found.failed is None and found.told["answered"] > 0


def test_a_suite_asks_both_networks_as_it_names_them(tmp_path):
    """The trainer a suite plays through takes its pool's groups and answers
    both networks from graphs where the command names them, the held
    checkpoint's as the model's; named as a measure always was, neither."""
    import torch

    from ygo_training.checkpoints import save
    from ygo_training.config import TrainerConfig
    from ygo_training.ppo_trainer import PpoTrainer

    torch.set_num_threads(2)
    held = sure(6)
    path = tmp_path / "held" / "model-00006.pt"
    save(path, held, torch.optim.Adam(held.parameters()), 7, {})

    def config(groups: int, graphs: int) -> TrainerConfig:
        # As `evaluate-suite` makes it (`measured_as_ever`).
        return TrainerConfig(
            workers=2,
            duels=2,
            device="cpu",
            seed=71,
            learner_deck="blackwing",
            opponent_decks=OPPONENTS,
            pool_threads=2,
            pool_slots=4,
            pool_groups=groups,
            pool_groups_over=0,
            inference_graphs=graphs,
            opponent_checkpoint=str(path),
        )

    with (
        PpoTrainer(ROOT, config(1, 0)) as plain,
        PpoTrainer(ROOT, config(2, 8)) as fast,
    ):
        assert plain.held_graphs is None and plain.graphs is None
        assert fast.held_graphs is not None and fast.graphs is not None
        assert fast._pool().groups == 2
        model = sure(5)
        measures = []
        for trainer in (plain, fast):
            trainer.model.load_state_dict(model.state_dict())
            trainer.model.eval()
            measures.append(trainer.evaluate_pool("blackwing", OPPONENTS, 4, 2012, checkpoint=True))
        assert played(measures[0]) == played(measures[1])
        assert fast.graphs.told["answered"] > 0 and fast.held_graphs.told["answered"] > 0
        assert fast.graphs.failed is None and fast.held_graphs.failed is None
