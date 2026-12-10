"""The old decks held to a frozen network's answers in PPO's updates
(experiments/2026-11-02-expanded-pool.md, the batch again in two arms)."""

from __future__ import annotations

import copy
import json

import pytest

torch = pytest.importorskip("torch")
from tests.test_cli import parser
from tests.views import SHOWN, step
from ygo_training.__main__ import trainer_config
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.optimization import FrozenAnswers, PpoOptimizer
from ygo_training.ppo_trainer import teachers_places
from ygo_training.rewards import OutcomeRewardModel

DECKS = ["fresh", "old", "older"]
HELD = ["old", "older"]


def config(**changed) -> TrainerConfig:
    settings = {
        "learner_deck": "fresh",
        "learner_decks": DECKS,
        "opponent_decks": ["burn"],
        "distill_reference": "frozen.pt",
        "distill_weight": 1.0,
        "distill_decks": HELD,
        "ppo_epochs": 1,
        "minibatch": 64,
        **changed,
    }
    return TrainerConfig(**settings)


def optimizer(
    model, reference, lr: float = 1e-3, second=None, device: str = "cpu", **changed
) -> PpoOptimizer:
    if second is not None:
        changed = {
            "distill_second_reference": "champions.pt",
            "distill_second_decks": ["old"],
            **changed,
        }
    made = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters(), lr=lr),
        config(**changed),
        OutcomeRewardModel(),
        device,
    )
    # The steps' decisions are kept where the tests' views are.
    made.kept = SHOWN
    made.reference = reference
    made.second_reference = second
    return made


def shaken(model) -> PolicyValueNet:
    """A copy of the model whose answers are not its own."""
    other = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(0.5 * torch.randn_like(parameter))
    return other


def duel(one: str, two: str, decisions: int = 6) -> dict:
    """A duel of the network against itself, ``one`` in seat 0 and ``two`` in seat 1."""
    return {
        "terminal": True,
        "learner_player": 0,
        "winner": 0,
        "other": "self",
        "learner_deck": one,
        "opponent_deck": two,
        "steps": [step(chosen=index % 2, player=index % 2) for index in range(decisions)],
    }


@pytest.fixture
def model() -> PolicyValueNet:
    torch.manual_seed(2012)
    return PolicyValueNet(embedding_dim=8, hidden_dim=16)


def test_the_decisions_of_a_duel_between_two_held_decks_are_held(model):
    held = optimizer(model, copy.deepcopy(model))
    assert held._distilled(duel("old", "older")) and held._distilled(duel("older", "older"))
    assert not held._distilled(duel("fresh", "old")) and not held._distilled(duel("old", "fresh"))
    # Where no reference is given, nothing is held.
    assert not optimizer(model, None)._distilled(duel("old", "older"))


def test_against_its_own_copy_a_held_decision_diverges_by_nothing(model):
    metrics = optimizer(model, copy.deepcopy(model)).update(
        [duel("old", "older"), duel("fresh", "old")]
    )
    assert metrics["distill_decisions"] == 6.0
    assert metrics["distill_divergence"] == pytest.approx(0.0, abs=1e-6)
    # The term is the reference's own cross-entropy then, summed over the held
    # decisions, over the minibatch's transactions.
    assert metrics["distill_loss"] > 0.0


def test_a_duel_with_a_fresh_deck_adds_nothing(model):
    metrics = optimizer(model, copy.deepcopy(model)).update([duel("fresh", "old")])
    assert metrics["distill_decisions"] == 0.0 and metrics["distill_loss"] == 0.0


def test_the_term_brings_the_model_back_towards_the_reference(model):
    reference = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5 * torch.randn_like(parameter))
    held = optimizer(model, reference, lr=0.01, distill_weight=10.0, entropy_coefficient=0.0)
    first = held.update([duel("old", "older")])["distill_divergence"]
    for _ in range(30):
        last = held.update([duel("old", "older")])["distill_divergence"]
    assert first > 0.0 and last < first / 2


def test_its_settings_go_together(model):
    with pytest.raises(ValueError, match="go together"):
        config(distill_reference=None)
    with pytest.raises(ValueError, match="go together"):
        config(distill_weight=0.0)
    with pytest.raises(ValueError, match="go together"):
        config(distill_decks=None)
    with pytest.raises(ValueError, match="non-negative"):
        config(distill_weight=-1.0)
    with pytest.raises(ValueError, match="among the learner's decks"):
        config(distill_decks=["old", "burn"])
    assert (
        config(distill_reference=None, distill_weight=0.0, distill_decks=None).distill_weight == 0.0
    )


def test_the_command_line_names_them():
    args = parser().parse_args(
        [
            "train",
            "--learner",
            "fresh,old,older",
            "--opponents",
            "burn",
            "--distill-reference",
            "frozen.pt",
            "--distill-weight",
            "1",
            "--distill-decks",
            "old,older",
        ]
    )
    made = trainer_config(args)
    assert (made.distill_reference, made.distill_weight, made.distill_decks) == (
        "frozen.pt",
        1.0,
        ["old", "older"],
    )
    assert made.distill_second_reference is None and made.distill_second_decks is None


# Batch four: the seventy-one held to seventy-one-champions in their duels with
# each other, the other old decks to the start.


def test_a_duel_between_two_of_the_narrower_decks_is_held_to_the_second_network(model):
    held = optimizer(model, copy.deepcopy(model), second=copy.deepcopy(model))
    assert held._held_to(duel("old", "old")) == 1
    assert held._held_to(duel("old", "older")) == 0
    assert held._held_to(duel("older", "older")) == 0
    assert held._held_to(duel("fresh", "old")) is None
    # Without a second network, they are all held to the first.
    assert optimizer(model, copy.deepcopy(model))._held_to(duel("old", "old")) == 0


def test_each_decision_is_asked_of_the_network_its_duel_is_held_to(model):
    # The first network answers as the model does, the second does not: only the
    # decisions of the duel between two of the narrower decks diverge.
    held = optimizer(model, copy.deepcopy(model), second=shaken(model))
    metrics = held.update([duel("old", "old", decisions=4), duel("old", "older")])
    assert metrics["distill_decisions"] == 10.0
    assert metrics["distill_second_decisions"] == 4.0
    assert metrics["distill_second_divergence"] > 0.0
    assert metrics["distill_divergence"] == pytest.approx(
        metrics["distill_second_divergence"] * 4 / 10
    )
    # The other way round, only the duel held to the first network diverges.
    held = optimizer(model, shaken(model), second=copy.deepcopy(model))
    metrics = held.update([duel("old", "old", decisions=4), duel("old", "older")])
    assert metrics["distill_second_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["distill_divergence"] > 0.0


def test_without_a_second_network_the_term_is_as_it_was(model):
    reference = shaken(model)
    one = optimizer(copy.deepcopy(model), reference).update([duel("old", "older")])
    two = optimizer(copy.deepcopy(model), reference, second=copy.deepcopy(model)).update(
        [duel("old", "older")]
    )
    assert "distill_second_decisions" not in one
    assert two["distill_second_decisions"] == 0.0
    for name in ("distill_loss", "distill_divergence", "distill_decisions"):
        assert two[name] == one[name]


def test_the_term_brings_the_narrower_decks_towards_the_second_network(model):
    second = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5 * torch.randn_like(parameter))
    held = optimizer(
        model,
        shaken(model),
        lr=0.01,
        second=second,
        distill_weight=10.0,
        entropy_coefficient=0.0,
    )
    first = held.update([duel("old", "old")])["distill_second_divergence"]
    for _ in range(30):
        last = held.update([duel("old", "old")])["distill_second_divergence"]
    assert first > 0.0 and last < first / 2


def test_the_second_network_goes_with_its_decks_among_the_held_ones():
    with pytest.raises(ValueError, match="go together"):
        config(distill_second_reference="champions.pt")
    with pytest.raises(ValueError, match="go together"):
        config(distill_second_decks=["old"])
    with pytest.raises(ValueError, match="among the distill_decks"):
        config(distill_second_reference="champions.pt", distill_second_decks=["fresh"])
    made = config(distill_second_reference="champions.pt", distill_second_decks=["old"])
    assert made.distill_second_decks == ["old"]


def test_the_command_line_names_the_second_network():
    args = parser().parse_args(
        [
            "train",
            "--learner",
            "fresh,old,older",
            "--opponents",
            "burn",
            "--distill-reference",
            "frozen.pt",
            "--distill-weight",
            "1",
            "--distill-decks",
            "old,older",
            "--distill-second-reference",
            "champions.pt",
            "--distill-second-decks",
            "old",
        ]
    )
    made = trainer_config(args)
    assert (made.distill_second_reference, made.distill_second_decks) == ("champions.pt", ["old"])


# Champions distilled on-policy (experiments/2026-11-17-champions-distilled.md): a
# decision held to a teacher by the deck its seat plays, every other one to the
# reference.


def taught(model, reference, teachers, device: str = "cpu", **changed) -> PpoOptimizer:
    made = optimizer(
        model,
        reference,
        device=device,
        distill_decks=DECKS,
        distill_teachers=[f"teacher-{index}.pt" for index in range(len(teachers))],
        distill_teacher_decks=[["old"], ["older"]][: len(teachers)],
        **changed,
    )
    made.distill_teachers = list(teachers)
    return made


def test_a_seat_playing_a_teachers_deck_is_held_to_that_teacher(model):
    held = taught(model, copy.deepcopy(model), [copy.deepcopy(model), copy.deepcopy(model)])
    assert held._taught_seats(duel("old", "fresh")) == {0: 2}
    assert held._taught_seats(duel("fresh", "older")) == {1: 3}
    assert held._taught_seats(duel("old", "older")) == {0: 2, 1: 3}
    assert held._taught_seats(duel("fresh", "fresh")) == {}
    # Without teachers, nothing is held seat by seat.
    assert optimizer(model, copy.deepcopy(model))._taught_seats(duel("old", "older")) == {}


def test_each_seat_is_asked_of_its_own_teacher(model):
    # The reference answers as the model does and the first teacher does not:
    # only the decisions of the seat playing the first teacher's deck diverge.
    held = taught(model, copy.deepcopy(model), [shaken(model), copy.deepcopy(model)])
    metrics = held.update([duel("old", "fresh")])
    assert metrics["distill_teacher_0_decisions"] == 3.0
    assert metrics["distill_teacher_0_divergence"] > 0.0
    assert metrics["distill_reference_decisions"] == 3.0
    assert metrics["distill_reference_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["distill_teacher_1_decisions"] == 0.0
    assert metrics["distill_decisions"] == 6.0


def test_each_networks_divergence_is_read_from_its_own_decisions(model):
    """Each network's divergence, summed once the update's steps are made, is that
    of its own decisions in every minibatch: only the first teacher's answers are
    not the model's own, and nothing moves the model."""
    held = taught(
        model,
        copy.deepcopy(model),
        [shaken(model), copy.deepcopy(model)],
        lr=0.0,
        minibatch=2,
    )
    metrics = held.update(
        [
            duel("old", "fresh"),
            duel("older", "old"),
            duel("fresh", "older", decisions=5),
            duel("old", "older", decisions=4),
        ]
    )
    assert metrics["ppo_optimizer_steps"] > 2
    assert metrics["distill_teacher_0_divergence"] > 0.0
    assert metrics["distill_reference_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["distill_teacher_1_divergence"] == pytest.approx(0.0, abs=1e-6)
    every = sum(
        metrics[f"distill_{name}_divergence"] * metrics[f"distill_{name}_decisions"]
        for name in ("reference", "teacher_0", "teacher_1")
    )
    assert every == pytest.approx(
        metrics["distill_divergence"] * metrics["distill_decisions"], rel=1e-5
    )


def test_the_teacher_pulls_its_seat_towards_its_answers(model):
    teacher = shaken(model)
    held = taught(
        model,
        copy.deepcopy(model),
        [teacher],
        lr=0.01,
        distill_weight=10.0,
        entropy_coefficient=0.0,
    )
    first = held.update([duel("old", "fresh")])["distill_teacher_0_divergence"]
    for _ in range(30):
        last = held.update([duel("old", "fresh")])["distill_teacher_0_divergence"]
    assert first > 0.0 and last < first / 2


def test_the_teachers_settings_go_together():
    with pytest.raises(ValueError, match="go together"):
        config(distill_teachers=["a.pt"])
    with pytest.raises(ValueError, match="one teacher at most"):
        config(
            distill_decks=DECKS,
            distill_teachers=["a.pt", "b.pt"],
            distill_teacher_decks=[["old"], ["old"]],
        )
    with pytest.raises(ValueError, match="among the distill_decks"):
        config(distill_teachers=["a.pt"], distill_teacher_decks=[["fresh"]])
    with pytest.raises(ValueError, match="do not go together"):
        config(
            distill_teachers=["a.pt"],
            distill_teacher_decks=[["old"]],
            distill_second_reference="champions.pt",
            distill_second_decks=["old"],
        )


def test_the_command_line_reads_the_teachers(tmp_path):
    teachers = tmp_path / "teachers.json"
    teachers.write_text(
        json.dumps(
            [
                {"checkpoint": "one.pt", "decks": ["old"]},
                {"checkpoint": "two.pt", "decks": ["older"]},
            ]
        )
    )
    args = parser().parse_args(
        [
            "train",
            "--learner",
            "fresh,old,older",
            "--opponents",
            "burn",
            "--distill-reference",
            "frozen.pt",
            "--distill-weight",
            "1",
            "--distill-decks",
            "fresh,old,older",
            "--distill-teachers",
            str(teachers),
        ]
    )
    made = trainer_config(args)
    assert made.distill_teachers == ["one.pt", "two.pt"]
    assert made.distill_teacher_decks == [["old"], ["older"]]


# The frozen networks asked once for an update, before its minibatches
# (`PpoOptimizer._frozen_answers`).


def test_answers_asked_before_the_minibatches_are_those_a_minibatch_would_get(model):
    held = taught(model, shaken(model), [shaken(model), shaken(model)])
    duels = [duel("old", "fresh"), duel("older", "old"), duel("old", "older", decisions=4)]
    samples, advantages, _ = held.prepare_samples(duels)
    indices = list(range(len(samples)))
    held._answers = None
    asked = held.objective(samples, advantages, indices)
    held._answers = held._frozen_answers(samples)
    stored = held.objective(samples, advantages, indices)
    held._answers = None
    assert float(stored.distill_loss) == pytest.approx(float(asked.distill_loss), rel=1e-5)
    assert torch.allclose(stored.distill_divergences, asked.distill_divergences, atol=1e-5)
    assert stored.distill_by_network.keys() == asked.distill_by_network.keys()
    for network, part in asked.distill_by_network.items():
        assert torch.allclose(stored.distill_by_network[network], part, atol=1e-5)


def test_scores_recorded_beside_the_answers_stand_in_for_the_networks(model):
    """Played again from a record (`distill_records`), a step keeps the scores its
    network gave its answers: the update is held to them as to that network's, and
    no network is asked."""
    from ygo_training.distill_records import Unasked

    held = taught(model, shaken(model), [shaken(model), shaken(model)])
    duels = [duel("old", "fresh"), duel("older", "old"), duel("old", "older", decisions=4)]
    samples, advantages, _ = held.prepare_samples(duels)
    indices = list(range(len(samples)))
    live = held._frozen_answers(samples)
    asked = held.objective(samples, advantages, indices)
    for index, sample in enumerate(samples):
        if live.offsets[index] >= 0:
            start, length = int(live.offsets[index]), int(live.lengths[index])
            sample.step["frozen_scores"] = live.flat[start : start + length].clone()
    held.reference = Unasked()
    held.distill_teachers = [Unasked(), Unasked()]
    recorded = held._frozen_answers(samples)
    assert recorded.calls == 0
    width = 5
    assert torch.equal(recorded.gathered(indices, width), live.gathered(indices, width))
    held._answers = recorded
    stored = held.objective(samples, advantages, indices)
    held._answers = None
    assert float(stored.distill_loss) == float(asked.distill_loss)
    assert torch.equal(stored.distill_divergences, asked.distill_divergences)
    del samples[0].step["frozen_scores"]
    with pytest.raises(RuntimeError, match="recorded scores and without"):
        held._frozen_answers(samples)


def _one_by_one(held: PpoOptimizer, samples, indices) -> tuple:
    """The distillation's term as it was worked out until 2026-12-07, network by
    network, each with its own gather and its own small operations."""
    from ygo_training import apart

    chunk = [samples[index].step for index in indices]
    distilled = [place for place, step in enumerate(chunk) if step.get("_distilled")]
    logits, _ = apart.called(held.model, held._input(chunk), apart.SCORES)
    networks = [(0, held.reference), (1, held.second_reference)]
    networks += [(2 + index, teacher) for index, teacher in enumerate(held.distill_teachers)]
    crossed_parts, divergence_parts, by_network = [], [], {}
    for held_to, network in networks:
        mine = [place for place in distilled if chunk[place].get("_held_to", 0) == held_to]
        if not mine or network is None:
            continue
        places = torch.tensor(mine)
        with torch.no_grad():
            taught = held._answers.gathered([indices[place] for place in mine], logits.shape[1])
            own = held._teacher_cross_entropy(taught, taught)
        crossed = held._teacher_cross_entropy(logits[places], taught)
        crossed_parts.append(crossed)
        divergence_parts.append((crossed - own).detach())
        by_network[held_to] = divergence_parts[-1]
    transactions = len({step["_transaction_key"] for step in chunk})
    loss = sum(part.sum() for part in crossed_parts) / transactions
    return loss, torch.cat(divergence_parts), by_network


def test_the_networks_terms_worked_out_at_once_are_those_worked_out_one_by_one(model):
    """The term of a minibatch held to many networks, worked out for all of them in
    one call, is what it was network by network: each decision's divergence, each
    network's and the gradient the network gets to the bit, and the loss, one sum
    where it was each network's added up, to its last digits."""
    held = taught(model, shaken(model), [shaken(model), shaken(model)])
    duels = [
        duel("old", "fresh"),
        duel("older", "old"),
        duel("old", "older", decisions=4),
        duel("fresh", "older", decisions=5),
        duel("older", "older", decisions=3),
    ]
    samples, advantages, _ = held.prepare_samples(duels)
    indices = list(range(len(samples)))[::-1]
    held._answers = held._frozen_answers(samples)

    def gradient(loss: torch.Tensor) -> dict[str, torch.Tensor]:
        model.zero_grad()
        loss.backward()
        return {
            name: weight.grad.clone()
            for name, weight in model.named_parameters()
            if weight.grad is not None
        }

    at_once = held.objective(samples, advantages, indices)
    assert len(at_once.distill_by_network) == 3
    one_by_one = _one_by_one(held, samples, indices)
    assert float(at_once.distill_loss.detach()) == pytest.approx(
        float(one_by_one[0].detach()), rel=1e-6
    )
    assert torch.equal(at_once.distill_divergences, one_by_one[1])
    assert at_once.distill_by_network.keys() == one_by_one[2].keys()
    for network, part in one_by_one[2].items():
        assert torch.equal(at_once.distill_by_network[network], part)
    found, expected = gradient(at_once.distill_loss), gradient(one_by_one[0])
    assert found.keys() == expected.keys()
    for name, grad in expected.items():
        assert torch.equal(found[name], grad), name
    held._answers = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="teachers are brought to a card")
def test_teachers_kept_off_the_card_answer_an_update_as_those_it_keeps(model):
    """Teachers kept in the machine's memory and brought to the card in turns
    (`rotation`) answer an update's decisions with the very numbers of teachers
    the card keeps, and are back in their memory after, nothing copied back."""
    from ygo_training.rotation import kept_off_card

    teachers = [shaken(model), shaken(model)]
    reference = shaken(model)
    duels = [duel("old", "fresh"), duel("older", "old"), duel("old", "older", decisions=4)]

    def answered(networks):
        student = copy.deepcopy(model).cuda()
        held = taught(student, copy.deepcopy(reference).cuda(), networks, device="cuda")
        # The decisions given on the card, as a run's pool gives them.
        held.kept = lambda rows: {name: value.cuda() for name, value in SHOWN(rows).items()}
        samples, _, _ = held.prepare_samples(duels)
        return held._frozen_answers(samples)

    kept = [kept_off_card(copy.deepcopy(teacher)) for teacher in teachers]
    homes = [[value.data_ptr() for value in teacher.parameters()] for teacher in kept]
    on_card = answered([copy.deepcopy(teacher).cuda() for teacher in teachers])
    in_turns = answered(kept)
    assert in_turns.calls == on_card.calls
    assert torch.equal(in_turns.offsets, on_card.offsets)
    assert torch.equal(in_turns.lengths, on_card.lengths)
    assert torch.equal(in_turns.flat, on_card.flat)
    assert [[value.data_ptr() for value in teacher.parameters()] for teacher in kept] == homes
    assert all(value.is_pinned() for teacher in kept for value in teacher.parameters())


def test_a_record_plays_a_distillations_duels_and_no_others():
    with pytest.raises(ValueError, match="distill_record plays a distillation"):
        TrainerConfig(workers=2, duels=2, device="cpu", seed=45, distill_record="record")
    with pytest.raises(ValueError, match="one or the other"):
        config(distill_record="record", frozen_play="first")
    with pytest.raises(ValueError, match="floor do not go together"):
        config(distill_record="record", floor=0.1)
    assert config(distill_record="record").distill_record == "record"


def test_an_update_asks_each_frozen_network_once_for_all_its_decisions(model):
    held = taught(model, copy.deepcopy(model), [shaken(model), shaken(model)], minibatch=2)
    metrics = held.update([duel("old", "older"), duel("older", "fresh")])
    # The reference and the two teachers, each asked once although the update's
    # decisions are spread over minibatches of 2.
    assert metrics["distill_frozen_calls"] == 3.0
    assert metrics["distill_teacher_0_decisions"] == 3.0
    assert metrics["distill_teacher_1_decisions"] == 6.0
    assert held._answers is None


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no card"),
        ),
    ],
)
def test_stored_answers_are_padded_to_the_minibatch_and_never_lent_to_others(device):
    answers = FrozenAnswers(
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
        torch.tensor([0, -1, 2]),
        torch.tensor([2, 0, 3]),
        calls=1,
    )
    # Kept on a card, they are gathered there.
    answers.kept_on(device)
    found = answers.gathered([2, 0], 4)
    assert found.device.type == device
    assert found[0, :3].tolist() == [3.0, 4.0, 5.0] and torch.isneginf(found[0, 3])
    assert found[1, :2].tolist() == [1.0, 2.0] and torch.isneginf(found[1, 2:]).all()
    with pytest.raises(RuntimeError, match="held to no network"):
        answers.gathered([1], 4)


def test_teachers_past_those_the_card_keeps_are_kept_in_the_machines_memory():
    resident = TrainerConfig().resident_teachers
    assert resident == 32
    assert teachers_places(resident, "cuda", resident) == ["cuda"] * resident
    assert teachers_places(resident + 2, "cuda", resident) == ["cuda"] * resident + ["cpu"] * 2
    # A run may keep them all on the card, or none.
    assert teachers_places(256, "cuda", 256) == ["cuda"] * 256
    assert teachers_places(2, "cuda", 0) == ["cpu", "cpu"]
    assert teachers_places(0, "cuda", 32) == []


def test_the_teachers_kept_on_the_card_are_a_run_setting():
    def made(*more: str) -> TrainerConfig:
        return trainer_config(
            parser().parse_args(["train", "--learner", "fresh", "--opponents", "burn", *more])
        )

    assert made().resident_teachers == TrainerConfig().resident_teachers
    assert made("--resident-teachers", "256").resident_teachers == 256
    with pytest.raises(ValueError, match="resident_teachers"):
        TrainerConfig(resident_teachers=-1)


def test_what_is_worked_out_ahead_of_a_pass_leaves_the_update_as_it_was(model):
    # A run of a ring prepares the update while it waits its turn
    # (`PpoOptimizer.prepare`, `train --ring-ahead`): the same steps.
    games = [duel("old", "fresh"), duel("fresh", "older"), duel("old", "older")]
    teachers = [shaken(model), shaken(model)]
    reference = copy.deepcopy(model)
    told = []
    left = []
    for ahead in (False, True):
        held = taught(copy.deepcopy(model), reference, teachers)
        asked = []
        whole = held._frozen_answers
        held._frozen_answers = lambda samples, whole=whole, asked=asked: (
            asked.append(len(samples)) or whole(samples)
        )
        if ahead:
            held.prepare(games)
            assert asked == [18]
        held.begin_update(7)
        told.append(held.update(games))
        # Asked once for the update, ahead of it or in it.
        assert asked == [18]
        left.append([parameter.detach().clone() for parameter in held.model.parameters()])
    for one, two in zip(*left, strict=True):
        assert torch.equal(one, two)
    for key in (
        "distill_teacher_0_divergence",
        "distill_teacher_1_divergence",
        "distill_decisions",
    ):
        assert told[0][key] == told[1][key]


def test_what_was_prepared_for_other_games_is_not_taken_up(model):
    held = taught(copy.deepcopy(model), copy.deepcopy(model), [shaken(model)])
    held.prepare([duel("old", "fresh")])
    metrics = held.update([duel("old", "older"), duel("old", "fresh")])
    assert metrics["distill_decisions"] == 12.0
    assert held._prepared is None
