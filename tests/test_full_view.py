"""A network shown all a player can tell, from checkpoint format 21
(docs/gen-3-candidates.md, 22): what its seat keeps of the other player's
cards (format 20) and, in arrays of its own, what was done to each card and by
it, what a card lies under or holds to, what was activated, declared and put on
the table's cards and players, and which effect or option a question names
(`View.told`, `schema.TOLD_ARRAY_SCHEMA`). No pilot sits beside its seat, which
draws the zones its cards go to (`SeatSetup::full` in crates/ygo-env). A network
of an earlier format is given no such array, and is as it was."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.views import (
    ACTIVATE,
    MONSTER,
    OTHER_MONSTER,
    PASS,
    SPELL,
    SPELL_TRAP_ZONE,
    TOGGLE,
    TRAP,
    batched,
    card,
    choice,
    facts,
    library,
    named,
    note,
    told,
    view,
)
from ygo_training import apart
from ygo_training.__main__ import _told_as
from ygo_training.checkpoints import FULL_FORMAT, load, load_inference_model, save
from ygo_training.config import SEAT_VIEWS, TrainerConfig
from ygo_training.critic import SightedCritic
from ygo_training.environment import Environment, library_path
from ygo_training.graphs import WIDTHS, Graphs
from ygo_training.model import NOTE_WIDTH, OPTION_WIDTH, PolicyValueNet
from ygo_training.pool import (
    SHOWN,
    DuelPool,
    _setups,
    one_view,
    seat_of,
    taught_games,
    view_of,
    views_of,
)
from ygo_training.ppo_trainer import PpoTrainer
from ygo_training.schedules import rollout_games
from ygo_training.schema import (
    CARD_FACT_COUNT,
    PACKED_ARRAY_SCHEMA,
    TOLD_ARRAY_SCHEMA,
    TOLD_SCALAR_COUNT,
)
from ygo_training.stacked import Stacked

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import export_checkpoint
import widen_checkpoint

SPEC = importlib.util.spec_from_file_location("told_vectors", ROOT / "tools/model_input_vectors.py")
assert SPEC is not None and SPEC.loader is not None
vectors = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vectors)

# How the network of gen 3 reads the rest of its input.
READS = {"member_values": "levels", "effect_index": "kinds"}


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _built(), reason="the environment is not built: cargo build --release"
)


def drawn(view: str = "full", seed: int = 3, **more: Any) -> PolicyValueNet:
    torch.manual_seed(seed)
    return PolicyValueNet(
        **{"embedding_dim": 16, "hidden_dim": 32, **READS, **more}, seat_view=view
    ).eval()


def reading(**more: Any) -> PolicyValueNet:
    """A network shown all of it whose weights that begin at 0 are drawn too,
    as training moves them: what is told reaches its answers."""
    model = drawn(**more)
    with torch.no_grad():
        for layer, columns in (
            (model.placed_card_encoder[0], CARD_FACT_COUNT),
            (model.context_encoder[0], model.told_effect_embedding.embedding_dim),
            (model.action[0], OPTION_WIDTH),
            (model.state[0], NOTE_WIDTH + TOLD_SCALAR_COUNT),
        ):
            layer.weight[:, -columns:].normal_(std=0.3)
        for layer in (model.holder, model.held):
            layer.weight.normal_(std=0.1)
    return model


def answered(model: PolicyValueNet, *views: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        return model(batched(*views))


# A monster of the seat's with a card under it, a trap that holds to it, a
# monster of the other player's that is in all but its place the first one,
# and two answers that name those two.
CARDS = [
    card(MONSTER),
    card(MONSTER),
    card(TRAP, location=SPELL_TRAP_ZONE),
    card(OTHER_MONSTER, location=8, position=0),
]
CHOICES = [
    choice(ACTIVATE, named(0)),
    choice(ACTIVATE, named(1)),
    choice(TOGGLE, named(2, TRAP, location=SPELL_TRAP_ZONE), members=[named(3, OTHER_MONSTER)]),
    choice(PASS),
]
LINKS = [
    {"code": SPELL, "controller": 1, "source": -1, "targets": []},
    {"code": MONSTER, "controller": 0, "source": 0, "targets": []},
]


def telling(cards: dict[int, dict[str, Any]] | None = None, **fields: Any) -> dict[str, Any]:
    """The decision above, told ``fields`` and ``cards``, facts by the card's place."""
    known = [facts(**(cards or {}).get(place, {})) for place in range(len(CARDS))]
    return view(cards=CARDS, choices=CHOICES, chain=LINKS, told=told(cards=known, **fields))


def test_a_checkpoint_shown_all_a_player_can_tell_is_format_21(tmp_path):
    torch.manual_seed(3)
    model = PolicyValueNet(seat_view="full").eval()
    path = tmp_path / "model-00001.pt"
    save(path, model, torch.optim.Adam(model.parameters()), 1, {})
    payload = torch.load(path, weights_only=False)
    assert payload["format_version"] == FULL_FORMAT == 21
    assert payload["metadata"]["seat_view"] == "full"
    assert json.loads(path.with_suffix(".pt.json").read_text())["format_version"] == 21
    # Its input is described with the arrays only it is given.
    described = payload["metadata"]["policy_input_schema"]
    assert set(described["told"]["arrays"]) == set(TOLD_ARRAY_SCHEMA)
    loaded, _ = load_inference_model(path)
    assert loaded.seat_view == "full" and loaded.reads_told
    for name, weight in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], weight), name
    # A measure builds its network as the checkpoint's, and seats it so.
    assert _told_as([path])["seat_view"] == "full"
    for other in ("shown", "kept"):
        with pytest.raises(ValueError, match="checkpoints.saved_seat_view"):
            load(path, PolicyValueNet(seat_view=other))
    # Its weights are exported for a seat elsewhere that shows it as much, but no ONNX graph is.
    export_checkpoint.exportable(loaded, path)
    with pytest.raises(ValueError, match="'seat_view': 'full'.*not exported"):
        export_checkpoint.read_as_ever(loaded, path)
    # A network of another view is described as it was before.
    for index, other in enumerate(("shown", "kept")):
        plain = PolicyValueNet(seat_view=other)
        save(tmp_path / f"{index}.pt", plain, torch.optim.Adam(plain.parameters()), 1, {})
        saved = torch.load(tmp_path / f"{index}.pt", weights_only=False)["metadata"]
        assert "told" not in saved["policy_input_schema"]
        assert not plain.reads_told


def test_a_run_shown_all_of_it_learns_from_no_pilot():
    assert TrainerConfig(seat_view="full").seat_view == "full"
    with pytest.raises(ValueError, match="a pilot's games teach"):
        TrainerConfig(seat_view="full", imitation_only_updates=1)
    with pytest.raises(ValueError, match="a pilot's games teach"):
        TrainerConfig(seat_view="kept", imitation_only_updates=1)
    with pytest.raises(ValueError, match="no pilot sits beside"):
        TrainerConfig(seat_view="full", teacher_imitation_weight=0.5)
    # A teacher's games, a network's, do.
    copies = {"imitation_only_updates": 1, "imitation_teacher": "a.pt"}
    assert TrainerConfig(seat_view="full", **copies).teachers


def test_each_seat_of_a_duel_is_shown_what_its_network_was_trained_on():
    assert tuple(SHOWN) == SEAT_VIEWS
    seats = {
        "shown": {"control": "caller"},
        "kept": {"control": "caller", "kept": True},
        "full": {"control": "caller", "full": True},
        "sighted": {"control": "caller", "sighted": True},
        "certain": {"control": "caller", "full": True, "certain": True},
    }
    networks = {name: PolicyValueNet(16, 32, seat_view=name) for name in SEAT_VIEWS}
    for name, network in networks.items():
        assert view_of(network) == name and seat_of(network) == seats[name]
    # A network that says nothing of it is shown what a pilot is.
    assert seat_of(object()) == seats["shown"]
    base = {"seed": 7, "opponent": "blackwing", "learner_player": 0}
    games = [
        {**base, "other": "checkpoint", "past_self": 2000},
        {**base, "other": "checkpoint"},
        {**base, "other": "pilot"},
        {**base, "other": "self"},
    ]
    mine = seats["full"]
    for held, theirs in (
        (None, seats["shown"]),
        *((networks[name], seats[name]) for name in seats),
    ):
        found = [setup["seats"] for setup in _setups("monarch", games, mine, 4096, held=held)]
        assert found == [[mine, mine], [mine, theirs], [mine, {"control": "pilot"}], [mine, mine]]


def test_networks_asked_at_the_same_decisions_are_of_one_view():
    """A decision is shown as one seat is shown it: two networks trained on
    different views are never asked at the same one."""
    shown, kept, full = (
        PolicyValueNet(embedding_dim=8, hidden_dim=16, seat_view=seen)
        for seen in ("shown", "kept", "full")
    )
    assert views_of(full, shown, kept, None) == ("full", "shown", "kept", "shown")
    assert one_view(kept) == one_view(kept, kept) == "kept"
    assert one_view(shown, None) == "shown"
    with pytest.raises(
        ValueError, match=r"different views \(full, kept\) are asked at one decision"
    ):
        one_view(kept, full, kept)


def without(item: dict[str, Any]) -> dict[str, Any]:
    """The decision as a seat of another view is shown it."""
    return {name: value for name, value in item.items() if name != "told"}


def shown_alike() -> list[dict[str, Any]]:
    """Decisions that tell all a player can tell but for a card an effect made
    something else and one in whose words a question is asked."""
    return [
        {
            **item,
            "told": {
                **item["told"],
                "words": 0,
                "cards": [{**known, "kind": 0} for known in item["told"]["cards"]],
            },
        }
        for item in vectors.told_by_hand()
    ]


def begins_as(kept: PolicyValueNet, full: PolicyValueNet) -> None:
    """That ``full`` has the weights of ``kept``, what reads more at 0, and its answers."""
    theirs, ours = kept.state_dict(), full.state_dict()
    for name, weight in theirs.items():
        # Each weight as it was, a first layer's with columns after them at 0.
        wide = ours[name]
        assert torch.equal(wide[..., : weight.shape[-1]], weight), name
        assert not wide[..., weight.shape[-1] :].any(), name
    shown = shown_alike()
    plain = [without(item) for item in shown]
    for one, other in zip(answered(kept, *plain), answered(full, *shown), strict=True):
        finite = torch.isfinite(one)
        assert torch.equal(finite, torch.isfinite(other))
        assert torch.allclose(one[finite], other[finite], atol=1e-6, rtol=0)


def test_under_one_seed_it_begins_as_the_network_shown_what_its_seat_keeps():
    """Its answers too, but for a card an effect made something else and one in
    whose words a question is asked, which only it is shown."""
    for more in ({}, {"board_representation": "attended-mean"}):
        begins_as(drawn("kept", **more), drawn("full", **more))


def trained(model: PolicyValueNet, optimizer: torch.optim.Optimizer, items, steps: int) -> None:
    """``steps`` of ``optimizer`` on a loss of the model's answers and values there."""
    for _ in range(steps):
        optimizer.zero_grad()
        logits, value = model(batched(*items))
        scores = logits[torch.isfinite(logits)]
        (((scores - 0.3) ** 2).sum() + ((value - 0.5) ** 2).sum()).backward()
        optimizer.step()


def test_a_trained_network_is_made_to_read_all_of_it_and_goes_on(tmp_path):
    """A network shown what its seat keeps, trained, becomes one shown all a
    player can tell (`tools/widen_checkpoint.py --seat-view full`): it answers as
    it did, and its optimizer goes on where it stood, so that a step moves the
    weights it had as they would have moved."""
    codes = torch.tensor(sorted([0, MONSTER, OTHER_MONSTER, SPELL, TRAP]))
    for more in ({"identity_codes": codes}, {"board_representation": "attended-mean"}):
        kept = drawn("kept", **more)
        optimizer = torch.optim.Adam(kept.parameters(), lr=3e-3)
        plain = [without(item) for item in shown_alike()]
        trained(kept, optimizer, plain, steps=3)
        for group in optimizer.param_groups:
            group["lr"] = 1e-3
        before, after = tmp_path / "kept.pt", tmp_path / "full.pt"
        save(before, kept, optimizer, 7, {"rollouts": 1})
        subprocess.run(
            [sys.executable, str(ROOT / "tools/widen_checkpoint.py"), str(before)]
            + ["--seat-view", "full", "--output", str(after)],
            check=True,
            capture_output=True,
        )
        full, payload = load_inference_model(after)
        assert (payload["format_version"], payload["step"]) == (FULL_FORMAT, 7)
        assert payload["metadata"]["widened_from"]["seat_view"] == "kept"
        assert payload["metadata"]["rollouts"] == 1
        begins_as(kept, full)
        # What trains it goes on: `train --resume` loads it so.
        ours = PolicyValueNet(
            **{"embedding_dim": 16, "hidden_dim": 32, **READS, **more}, seat_view="full"
        ).eval()
        going_on = torch.optim.Adam(ours.parameters())
        load(after, ours, going_on)
        assert going_on.param_groups[0]["lr"] == 1e-3
        stood = {name: weight.clone() for name, weight in kept.named_parameters()}
        trained(kept, optimizer, plain, steps=1)
        trained(ours, going_on, shown_alike(), steps=1)
        weights = dict(ours.named_parameters())
        for name, weight in kept.named_parameters():
            step = weight - stood[name]
            theirs = weights[name][..., : weight.shape[-1]] - stood[name]
            assert (theirs - step).norm() <= 1e-3 * step.norm(), name
        # And what it had no weight for is learned from the first step.
        for layer in (ours.action[0], ours.state[0], ours.placed_card_encoder[0]):
            assert layer.weight[:, -OPTION_WIDTH:].any()


def test_only_a_network_shown_what_its_seat_keeps_is_made_to_read_all_of_it():
    for other in ("shown", "full"):
        with pytest.raises(ValueError, match="shown what its seat keeps"):
            widen_checkpoint.seeing_all(drawn(other), 2012)


# What is told, each thing changed alone.
CHANGES = {
    "turns": {"cards": {0: {"turns": 3}}},
    "came": {"cards": {0: {"came": 3}}},
    "summoned": {"cards": {0: {"summoned": True}}},
    "turned": {"cards": {0: {"turned": True}}},
    "negated": {"cards": {0: {"negated": True}}},
    "used": {"cards": {0: {"used": 1}}},
    "foreign": {"cards": {0: {"foreign": True}}},
    "seen": {"cards": {0: {"seen": True}}},
    "words on a card": {"cards": {0: {"words": 1}}},
    "turns counted": {"cards": {0: {"count": 2}}},
    "attached": {"cards": {2: {"holds": 0}}},
    "under": {"cards": {3: {"holds": 0}}},
    "a note": {"notes": [note(1, code=SPELL)]},
    "activations": {"activated": [1, 0]},
    "a link's effect": {"links": [0, (MONSTER << 20) + 1]},
    "words of the question": {"words": (SPELL << 20) + 2},
    "a sum": {"sum": 8},
    "an exact sum": {"sum": 8, "exact": True},
}


@pytest.mark.parametrize("changed", CHANGES)
def test_everything_told_reaches_the_answers_of_a_network_that_reads_it(changed):
    plain, other = telling(), telling(**CHANGES[changed])
    model = reading()
    logits, value = answered(model, plain)
    moved, worth = answered(model, other)
    assert not torch.allclose(logits, moved, atol=1e-6)
    assert not torch.allclose(value, worth, atol=1e-7)
    # A network of another view answers its own decision beside this one in a
    # batch as it does alone.
    for name in ("shown", "kept"):
        blind = drawn(name)
        own = answered(blind, without(plain))
        for one, two in zip(own, answered(blind, without(plain), other), strict=True):
            assert torch.allclose(one[0], two[0], atol=1e-6)


def test_an_option_tells_two_answers_of_one_card_apart():
    """Two answers that name the same card and differ in the words of the
    engine's they are given in, or in what they declare."""
    model, blind = reading(), drawn("kept")
    for declares, first, second in ((0, 1_150, 1_160), (1, 1, 2), (2, 16, 32), (3, 7, 8)):
        shown = view(
            choices=[choice(TOGGLE, description=first), choice(TOGGLE, description=second)],
            told=told(declares=declares),
        )
        logits = answered(model, shown)[0][0]
        assert abs(float(logits[0] - logits[1])) > 1e-5
        logits = answered(blind, without(shown))[0][0]
        assert float(logits[0]) == pytest.approx(float(logits[1]), abs=1e-6)


def test_a_card_an_answer_names_is_read_as_it_lies_in_the_state():
    """Two monsters alike to the last number score alike as two answers of one
    kind; what was done to one, or what holds to it, tells them apart."""
    model = reading()
    logits = answered(model, telling())[0][0]
    assert float(logits[0]) == pytest.approx(float(logits[1]), abs=1e-6)
    for changed in ("negated", "attached", "under"):
        logits = answered(model, telling(**CHANGES[changed]))[0][0]
        assert abs(float(logits[0] - logits[1])) > 1e-5, changed


def test_a_card_reads_the_one_it_lies_under_and_those_that_lie_under_it():
    model = reading()
    batch = batched(telling(), telling(cards={3: {"holds": 0}}), telling(cards={3: {"holds": 1}}))
    with torch.no_grad():
        _, alone, _ = model.encode_state({name: array[:1] for name, array in batch.items()})
        _, tokens, _ = model.encode_state(batch)
    assert torch.allclose(tokens[0], alone[0], atol=1e-6)
    # Under the first: the first and the card under it read each other, the
    # rest nothing; under the second, as much of the second.
    for index, host in ((1, 0), (2, 1)):
        changed = (tokens[index] - tokens[0]).abs().amax(-1) > 1e-5
        assert changed.tolist() == [place in (host, 3) for place in range(4)]
    # The fourth card under the first, and the third held to it too.
    cards = torch.randn(1, 4, tokens.shape[-1])
    with torch.no_grad():
        found = model._holding(cards, torch.tensor([[3, 4, 0]]), torch.tensor([[1, 1, 0]]))[0]
        both = model.held(cards[0, 2]) + model.held(cards[0, 3])
        host = model.holder(cards[0, 0])
    assert torch.allclose(found[0], cards[0, 0] + both, atol=1e-5)
    assert torch.allclose(found[1], cards[0, 1], atol=1e-6)
    assert torch.allclose(found[2:], cards[0, 2:] + host, atol=1e-5)


def test_the_order_of_the_cards_and_of_their_notes_does_not_matter():
    """But for how long ago a note was made, which its numbers tell."""
    model = reading()
    known = {0: {"used": 1}, 1: {"negated": True}, 2: {"holds": 0}, 3: {"holds": 1}}
    first = telling(cards=known)
    order = [3, 1, 0, 2]
    place = {before: after for after, before in enumerate(order)}
    shown = first["told"]["cards"]
    turned = {
        **first,
        "cards": [CARDS[before] for before in order],
        "chain": [LINKS[0], {**LINKS[1], "source": place[0]}],
        "choices": [
            choice(ACTIVATE, named(place[0])),
            choice(ACTIVATE, named(place[1])),
            choice(
                TOGGLE,
                named(place[2], TRAP, location=SPELL_TRAP_ZONE),
                members=[named(place[3], OTHER_MONSTER)],
            ),
            choice(PASS),
        ],
        "told": {
            **first["told"],
            "cards": [
                {**shown[before], "holds": place.get(shown[before]["holds"], -1)}
                for before in order
            ],
        },
    }
    for one, two in zip(answered(model, first), answered(model, turned), strict=True):
        assert torch.allclose(one, two, atol=1e-5)


def test_a_decision_scores_the_same_alone_as_in_a_batch_of_any_view():
    """Beside decisions that tell more, less, and nothing at all, as a pool
    whose duels seat networks of several views gives them."""
    model = reading()
    shown = [*vectors.told_by_hand(), telling(notes=[note(9, description=1_160)] * 5)]
    untold = view(cards=CARDS, choices=CHOICES)
    batch = batched(*shown, untold)
    with torch.no_grad():
        logits, values = model(batch)
    for index, item in enumerate(shown):
        alone, worth = answered(model, item)
        offered = len(item["choices"])
        assert torch.allclose(logits[index, :offered], alone[0, :offered], atol=1e-4, rtol=1e-5)
        assert torch.allclose(values[index], worth[0], atol=1e-5)
    # What the arrays of one kind of decision alone give the other is zeros.
    lengths = {"note_length": "note_lengths", "named_length": "named_lengths"}
    for name in set(TOLD_ARRAY_SCHEMA) - set(PACKED_ARRAY_SCHEMA):
        assert not batch[lengths.get(name, name)][-1].any(), name
    for name in set(PACKED_ARRAY_SCHEMA) - set(TOLD_ARRAY_SCHEMA):
        assert not batch[name][:-1].any(), name


def test_a_decision_shown_without_it_is_refused():
    with pytest.raises(ValueError, match="pool.seat_of"):
        answered(drawn(), view())
    with pytest.raises(ValueError, match="pool.seat_of"):
        drawn().encode_state(batched(view(), view()))


def test_the_calls_of_fixed_sizes_the_stack_and_the_split_give_the_model_s_answers():
    models = {"blackwing": reading(seed=3), "monarch": reading(seed=4)}
    model = models["blackwing"]
    shown = [telling(**changed) for changed in CHANGES.values()]
    arrays = library().batch(shown[:7])
    given = {name: torch.from_numpy(array) for name, array in arrays.items()}
    with torch.no_grad():
        logits, values = model(given)
    # Filled out to the sizes of a graph.
    graphs = Graphs(model, "cpu", largest=8)
    made = graphs.answer(arrays)
    assert made is not None and made[0].shape == (7, WIDTHS["action"])
    offered = torch.isfinite(logits)
    assert torch.allclose(made[0][:, : logits.shape[1]][offered], logits[offered], atol=1e-4)
    assert torch.allclose(made[1], values, atol=1e-5)
    # Two networks of one shape, their weights stacked, each its own decisions.
    decks = np.asarray(["blackwing", "monarch"] * 4)[:7]
    for largest in (0, 8):
        stacked = Stacked(models, "cpu", **({"largest": largest} if largest else {}))
        if largest:
            stacked.begin_update()
        ours = stacked.answer(arrays, decks)
        for deck, network in models.items():
            rows = torch.from_numpy(np.flatnonzero(decks == deck))
            with torch.no_grad():
                own = network({name: array[rows] for name, array in given.items()})[0]
            there = torch.isfinite(own)
            assert torch.allclose(ours[rows][:, : own.shape[1]][there], own[there], atol=1e-4)
    # A decision of many answers, each a card of its own to name, given apart
    # from the others with all of those cards.
    codes = range(1_000, 1_000 + apart.WIDE + 3)
    cards = [named(0), named(1), *(named(-1, code, location=0, position=0) for code in codes)]
    many = {
        **telling(cards={0: {"negated": True}}),
        "choices": [choice(ACTIVATE, each) for each in cards],
    }
    whole = library().batch([shown[0], many, shown[1]])
    parts = apart.parts(whole)
    assert parts is not None and whole["named_card"].shape == (3, len(codes) + 1)
    assert [part["named_card"].shape for _, part in parts] == [(2, 1), (1, len(codes) + 1)]
    tensors = {name: torch.from_numpy(array) for name, array in whole.items()}
    seen = []

    def network(part: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(tuple(part["named_card"].shape))
        return model(part)

    with torch.no_grad():
        called = apart.called(network, tensors, apart.SCORES)
    assert seen == [(2, 1), (1, len(codes) + 1)]
    with torch.no_grad():
        split = apart.answered(model, whole, "cpu")
        together = model(tensors)
    for found in (split, called):
        for one, two in zip(found, together, strict=True):
            there = torch.isfinite(two)
            assert torch.equal(torch.isfinite(one), there)
            assert torch.allclose(one[there], two[there], atol=1e-4)


def test_a_critic_that_sees_the_hidden_cards_reads_what_is_told_of_both_decisions():
    critic = SightedCritic.from_policy(reading(), warm=True).eval()
    with torch.no_grad():
        critic.value[0].weight.normal_(std=0.1)
        plain, other = batched(telling()), batched(telling(cards={0: {"negated": True}}))
        first = critic(plain, plain)
        assert not torch.allclose(critic(other, plain), first, atol=1e-7)
        assert not torch.allclose(critic(plain, other), first, atol=1e-7)


def test_every_weight_that_reads_it_learns():
    """The parts that begin at 0 have a gradient from the first step, and what
    is read through them from the second."""
    model = drawn().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    batch = batched(*vectors.told_by_hand(), *(telling(**changed) for changed in CHANGES.values()))
    offered = batch["action_mask"]
    before = {name: weight.detach().clone() for name, weight in model.named_parameters()}
    for _ in range(3):
        optimizer.zero_grad()
        logits, values = model(batch)
        (logits[offered].square().sum() + values.square().sum()).backward()
        optimizer.step()
    known = PolicyValueNet(16, 32, **READS, seat_view="kept").state_dict()
    fresh = [name for name in before if name not in known]
    assert len(fresh) == 7
    for name in fresh:
        assert not torch.equal(before[name], dict(model.named_parameters())[name]), name
    for layer in ("placed_card_encoder", "context_encoder", "action", "state"):
        name = f"{layer}.0.weight"
        columns = model.get_parameter(name).shape[1] - known[name].shape[1]
        assert columns > 0 and model.get_parameter(name)[:, -columns:].any(), name


@pytest.mark.integration
def test_its_seat_plays_with_no_pilot_beside_it_and_only_a_caller_s_seat_does():
    environment = Environment()
    seats = [{"control": "caller", "full": True}, {"control": "caller"}]
    episode = environment.start({"seed": 7, "decks": ["blackwing", "monarch"], "seats": seats})
    asked = [0, 0]
    for index in range(4096):
        event = episode.advance()
        if event.get("over") is not None:
            break
        shown = event["decision"]
        player = int(shown["player"])
        asked[player] += 1
        # The other seat, shown what a pilot is, has its pilot beside it.
        assert ("told" in shown) == (player == 0) == (shown["label"] is None)
        if player == 0:
            assert len(shown["told"]["cards"]) == len(shown["cards"])
        episode.choose(index % len(shown["choices"]))
    else:
        raise AssertionError("the duel did not end")
    assert min(asked) > 5
    seats = [{"control": "pilot", "full": True}, {"control": "pilot"}]
    with pytest.raises(Exception, match="only a caller's seat does"):
        environment.start({"seed": 7, "decks": ["blackwing", "monarch"], "seats": seats})


@pytest.mark.integration
def test_networks_of_several_views_meet_in_a_pool_each_shown_its_own():
    """Duels of the network shown all of it against one shown what a pilot is,
    as a measure against another checkpoint seats them."""
    torch.set_num_threads(2)
    full, shown = reading(), drawn("shown")
    games = [
        {
            "seed": 60 + index,
            "opponent": "monarch",
            "learner_player": index % 2,
            "other": "checkpoint",
        }
        for index in range(4)
    ]
    met = {"told": 0, "untold": 0}
    with DuelPool(ROOT, threads=1, slots=4) as pool:
        first = pool.submit(_setups("blackwing", games, seat_of(full), 4096, held=shown))
        answers: Any = ()
        while True:
            round_ = pool.step(answers)
            if not len(round_):
                break
            learner = np.asarray([games[duel - first]["learner_player"] for duel in round_.duel])
            mine = learner == round_.player
            met["told"] += int(mine.sum())
            met["untold"] += int((~mine).sum())
            # Its pilot is asked beside the network shown what a pilot is alone.
            assert (round_.label[mine] == -1).all() and (round_.label[~mine] >= 0).all()
            assert ("state_fact" in round_.arrays) == bool(mine.any())
            if mine.any():
                assert not round_.arrays["state_fact"][~mine].any()
                assert not round_.arrays["note_lengths"][~mine].any()
            answers = np.zeros(len(round_), dtype=np.uint32)
            for rows, network in ((mine, full), (~mine, shown)):
                if rows.any():
                    given = {name: array[rows] for name, array in round_.arrays.items()}
                    with torch.no_grad():
                        logits, _ = apart.answered(network, given, "cpu")
                    answers[rows] = logits.argmax(-1).numpy()
    assert min(met.values()) > 20


@pytest.mark.integration
def test_a_teacher_s_games_are_shown_as_it_is_and_played_again_in_the_same_seats():
    torch.set_num_threads(2)
    teacher = reading()
    games = rollout_games(11 * 1024, 2, ["monarch", "burn"])
    how = {"learner": "blackwing", "games": games, "limit": 4096}
    with DuelPool(ROOT, threads=1, slots=2) as pool:
        with pytest.raises(ValueError, match="played by teachers trained on"):
            taught_games(pool, {"blackwing": teacher}, "cpu", **how, view="shown")
        with pytest.raises(ValueError, match="played by teachers trained on"):
            taught_games(pool, {"blackwing": teacher, "burn": drawn("kept")}, "cpu", **how)
        trajectories, _ = taught_games(pool, {"blackwing": teacher}, "cpu", **how)
        steps = [step for trajectory in trajectories for step in trajectory["steps"]]
        assert len(steps) > 20 and not any("pilot_chosen" in step for step in steps)
        assert pool.batch([step["row"] for step in steps])["note_lengths"].any()
        given = [[step["chosen"] for step in trajectory["steps"]] for trajectory in trajectories]
        again, _ = taught_games(pool, {}, "cpu", **how, played=given, view="full")
        assert [one["digest"] for one in again] == [one["digest"] for one in trajectories]


@pytest.mark.integration
def test_a_run_learns_from_no_network_of_another_view(tmp_path):
    """One decision is kept as one seat saw it: a teacher of another view, or
    a network the run is held to, would be asked at what it never saw."""
    path = tmp_path / "model-00001.pt"
    other = PolicyValueNet(seat_view="kept")
    save(path, other, torch.optim.Adam(other.parameters()), 1, {})
    common = {
        "workers": 1,
        "duels": 2,
        "device": "cpu",
        "opponent_decks": ["monarch"],
        "pool_threads": 1,
        "pool_slots": 2,
        "seat_view": "full",
    }
    with pytest.raises(ValueError, match="one does not learn from the other"):
        PpoTrainer(
            ROOT,
            TrainerConfig(**common, imitation_only_updates=1, imitation_teacher=str(path)),
        )
