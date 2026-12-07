"""Card identity tables kept to the rows of the cards duels show (`card_rows`):
a network kept to them answers as the whole tables do, learns as they do, and
writes and reads its tables and its optimizer's moments whole; a network that
does not learn writes nothing."""

from __future__ import annotations

import copy
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import torch

from ygo_training import checkpoints
from ygo_training.card_rows import (
    CardRows,
    clip_grad_norm_,
    database_rows,
    parameter_count,
    whole_optimizer,
)
from ygo_training.checkpoints import value_fingerprint
from ygo_training.config import TrainerConfig
from ygo_training.environment import CARDS_DATABASE, EXTRA_CARDS, library_path
from ygo_training.model import CardIdentityEmbedding, PolicyValueNet
from ygo_training.ppo_trainer import PpoTrainer, parameter_groups
from ygo_training.rotation import in_turns, kept_off_card
from ygo_training.schema import CARD_COMPONENT_VOCAB

ROOT = Path(__file__).resolve().parents[1]
CARD = pytest.mark.skipif(not torch.cuda.is_available(), reason="networks are brought to a card")


def _built() -> bool:
    try:
        library_path(ROOT)
    except FileNotFoundError:
        return False
    return True


built = pytest.mark.skipif(
    not _built(), reason="the environment is not built: cargo build --release"
)


def database_codes() -> list[int]:
    with closing(sqlite3.connect(f"file:{ROOT / CARDS_DATABASE}?mode=ro", uri=True)) as database:
        return sorted(code for (code,) in database.execute("SELECT id FROM datas"))


def pool_codes() -> set[int]:
    path = ROOT / "native/ygo-policies/data/wc2011.lflist.conf"
    return {
        int(found[1])
        for line in path.read_text(encoding="utf8").splitlines()
        if (found := re.match(r"^(\d+)\s", line))
    }


def identity(seed: int = 3, width: int = 12) -> CardIdentityEmbedding:
    torch.manual_seed(seed)
    return CardIdentityEmbedding(width)


def codes(*more: int) -> torch.Tensor:
    """Codes of the database's cards, some twice, 0 among them, in a batch of
    rows as the input holds them."""
    drawn = database_codes()[::97]
    return torch.tensor([0, *drawn, *drawn[:5], *more], dtype=torch.int64).reshape(1, -1)


def test_the_rows_of_codes_are_their_halves_and_those_of_0():
    rows = CardRows.of_codes([0x0001_0002, 0x0003_0002, 0xFFFF_FFFF])
    assert rows.low.tolist() == [0, 2, 0xFFFF]
    assert rows.high.tolist() == [0, 1, 3, 0xFFFF]
    low, high = rows.places("cpu")
    assert low[2] == 1 and high[3] == 2
    # A half not kept lies past the rows kept, at the row of zeros.
    assert low[5] == len(rows.low) and high[7] == len(rows.high)


def test_rows_out_of_order_without_0_or_past_the_tables_are_refused():
    with pytest.raises(ValueError, match="in order"):
        CardRows(torch.tensor([0, 5, 3]), torch.tensor([0]))
    with pytest.raises(ValueError, match="row 0 the first"):
        CardRows(torch.tensor([1, 5]), torch.tensor([0]))
    with pytest.raises(ValueError, match="row 0 the first"):
        CardRows(torch.tensor([0]), torch.tensor([0, CARD_COMPONENT_VOCAB]))
    with pytest.raises(ValueError, match="32-bit"):
        CardRows.of_codes([1 << 32])


def test_the_databases_rows_hold_every_card_of_them_and_of_the_pool(tmp_path, monkeypatch):
    monkeypatch.delenv(EXTRA_CARDS, raising=False)
    rows = database_rows(ROOT)
    low, high = (set(kept.tolist()) for kept in (rows.low, rows.high))
    every = database_codes()
    assert pool_codes() <= set(every)
    assert {code & 0xFFFF for code in every} | {0} == low
    assert {code >> 16 for code in every} | {0} == high
    # A tenth of the rows or so: the database's cards, not the tables'.
    assert len(low) + len(high) < 2 * CARD_COMPONENT_VOCAB / 6
    # A game's own cards, beside the policies', are kept too.
    extra = tmp_path / "game"
    extra.mkdir()
    with closing(sqlite3.connect(extra / "cards.cdb")) as database:
        database.execute("CREATE TABLE datas (id INTEGER PRIMARY KEY)")
        database.execute("INSERT INTO datas VALUES (?)", (0x7FFE_ABCD,))
        database.commit()
    monkeypatch.setenv(EXTRA_CARDS, str(extra))
    more = database_rows(ROOT)
    assert 0xABCD in more.low.tolist() and 0x7FFE in more.high.tolist()
    assert 0xABCD not in low or 0x7FFE not in high


def test_tables_kept_that_do_not_learn_read_every_kept_code_as_the_whole_tables():
    module = identity().requires_grad_(False)
    asked = codes()
    whole = module(asked)
    module.keep(database_rows(ROOT))
    assert module.low.weight.shape[0] == len(module.rows.low) + 1
    assert torch.equal(module(asked), whole)
    # A code whose half is not kept reads the row of zeros for it.
    assert 0xFFFF not in module.rows.high.tolist()
    assert not module(torch.tensor([[0xFFFF_0000]]))[..., 6:].any()
    assert not module.low.weight.requires_grad and not module.high.weight.requires_grad


def test_tables_kept_that_do_not_learn_are_neither_written_nor_read():
    module = identity()
    state = module.state_dict()
    module.requires_grad_(False)
    module.keep(database_rows(ROOT))
    with pytest.raises(RuntimeError, match="no whole tables"):
        module.state_dict()
    with pytest.raises(RuntimeError, match="loaded whole, then kept"):
        module.load_state_dict(state)
    with pytest.raises(ValueError, match="once"):
        module.keep(database_rows(ROOT))


def test_a_network_kept_to_rows_is_counted_as_it_is_written():
    whole = PolicyValueNet()
    counted = sum(weight.numel() for weight in whole.parameters())
    frozen, learning = PolicyValueNet(), PolicyValueNet()
    frozen.requires_grad_(False)
    frozen.card_identity.keep(database_rows(ROOT))
    learning.card_identity.keep(database_rows(ROOT), learns=True)
    for network in (frozen, learning):
        assert sum(weight.numel() for weight in network.parameters()) < counted / 2
        assert parameter_count(network) == counted == parameter_count(whole)


class Read(torch.nn.Module):
    """What a network reads of its cards: their identities, and a layer."""

    def __init__(self, seed: int, width: int = 12) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.card_identity = CardIdentityEmbedding(width)
        self.out = torch.nn.Linear(width, 3)

    def forward(self, asked: torch.Tensor) -> torch.Tensor:
        return self.out(self.card_identity(asked))


def learnt(module: torch.nn.Module, optimizer: torch.optim.Optimizer, asked: torch.Tensor) -> None:
    """A few steps of a loss over what ``module`` reads of ``asked``, with
    the clipping training does, which acts: the norm is in the hundreds."""
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        read = module(asked)
        weights = torch.linspace(-1.0, 1.0, read.shape[-1], device=read.device)
        loss = (read * weights).sum() + 0.1 * step
        loss.backward()
        assert float(clip_grad_norm_(module, 1.0)) > 1.0
        optimizer.step()


DEVICES = ["cpu", pytest.param("cuda", marks=CARD)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [12, 192])
def test_tables_kept_that_learn_learn_and_write_as_the_whole_tables(device, width):
    whole = Read(3, width).to(device)
    kept = copy.deepcopy(whole)
    kept.card_identity.keep(database_rows(ROOT), learns=True)
    assert kept.card_identity.low.weight.requires_grad
    assert value_fingerprint(kept.state_dict()) == value_fingerprint(whole.state_dict())
    optimizers = []
    for module in (whole, kept):
        optimizer = torch.optim.Adam(parameter_groups(module, 1e-2, 10.0), lr=1e-2)
        whole_optimizer(optimizer, module)
        learnt(module, optimizer, codes().to(device))
        optimizers.append(optimizer)
    # The rows read learnt the same, the others never moved, and both write the
    # same tables, and the same moments of them.
    written = kept.state_dict()
    assert written["card_identity.low.weight"].shape[0] == CARD_COMPONENT_VOCAB
    assert written["card_identity.high.weight"].shape[0] == CARD_COMPONENT_VOCAB
    assert value_fingerprint(written) == value_fingerprint(whole.state_dict())
    assert value_fingerprint(optimizers[1].state_dict()) == value_fingerprint(
        optimizers[0].state_dict()
    )
    assert torch.equal(kept(codes().to(device)), whole(codes().to(device)))


@pytest.mark.parametrize("device", DEVICES)
def test_the_rows_kept_are_copied_to_a_device_once(device):
    """The clip reads each table's rows where its gradient is at every step: copied
    there once, not from the processor at each step, which waits for the card."""
    rows = CardRows.of_codes([0x0001_0002, 0x0003_0002, 0xFFFF_FFFF])
    for half in ("low", "high"):
        found = rows.on(half, device)
        assert found.device.type == device
        assert torch.equal(found.cpu(), rows.of(half))
        assert rows.on(half, device) is found
    # A network copied shares its rows, and so their copies.
    assert copy.deepcopy(rows).on("low", device) is rows.on("low", device)


def test_tables_kept_that_learn_read_whole_tables_and_moments_to_their_rows():
    whole = Read(5)
    optimizer = torch.optim.Adam(whole.parameters(), lr=1e-2)
    learnt(whole, optimizer, codes())
    kept = Read(6)
    kept.card_identity.keep(database_rows(ROOT), learns=True)
    mine = torch.optim.Adam(kept.parameters(), lr=1e-2)
    whole_optimizer(mine, kept)
    kept.load_state_dict(whole.state_dict())
    # A copy, as a checkpoint is: a state read in the same process is held, not
    # copied, and the two optimizers would count their steps on one tensor.
    mine.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    identity_kept = kept.card_identity
    assert identity_kept.low.weight.shape[0] == len(identity_kept.rows.low) + 1
    assert value_fingerprint(kept.state_dict()) == value_fingerprint(whole.state_dict())
    assert value_fingerprint(mine.state_dict()) == value_fingerprint(optimizer.state_dict())
    # And they go on learning as one.
    learnt(whole, optimizer, codes())
    learnt(kept, mine, codes())
    assert value_fingerprint(kept.state_dict()) == value_fingerprint(whole.state_dict())


def test_a_state_that_moved_a_row_not_kept_is_refused():
    whole = Read(7)
    optimizer = torch.optim.Adam(whole.parameters(), lr=1e-2)
    absent = 0xFFFF
    learnt(whole, optimizer, codes(absent | (absent << 16)))
    kept = Read(7)
    rows = database_rows(ROOT)
    assert absent not in rows.high.tolist()
    kept.card_identity.keep(rows, learns=True)
    mine = torch.optim.Adam(kept.parameters(), lr=1e-2)
    whole_optimizer(mine, kept)
    with pytest.raises(ValueError, match="no card of the run's databases reads"):
        mine.load_state_dict(copy.deepcopy(optimizer.state_dict()))


@CARD
def test_networks_kept_to_rows_are_brought_to_the_card_in_turns_and_answer_there():
    whole = [Read(seed).requires_grad_(False) for seed in (1, 2, 3)]
    expected = [copy.deepcopy(network).cuda()(codes().cuda()) for network in whole]
    rows = database_rows(ROOT)
    kept = []
    for network in whole:
        network.card_identity.keep(rows)
        kept.append(kept_off_card(network))
    with torch.no_grad():
        answered = [network(codes().cuda()) for network in in_turns(kept, "cuda")]
    assert all(torch.equal(a, b) for a, b in zip(answered, expected, strict=True))
    assert all(value.is_pinned() for network in kept for value in network.parameters())


def config(**more: Any) -> TrainerConfig:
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
def test_a_run_kept_to_rows_plays_learns_and_writes_as_one_with_whole_tables(tmp_path):
    """The same games, the same update to the bit, the same checkpoint; and a
    checkpoint of either goes on in the other."""
    torch.set_num_threads(2)
    with (
        PpoTrainer(ROOT, config()) as kept,
        PpoTrainer(ROOT, config(whole_card_tables=True)) as whole,
    ):
        assert kept.model.card_identity.rows is not None
        assert whole.model.card_identity.rows is None
        assert kept.initial_model_fingerprint == whole.initial_model_fingerprint
        for step in (1, 2):
            first = kept.train_update(tmp_path / f"kept-{step}.pt", step)
            second = whole.train_update(tmp_path / f"whole-{step}.pt", step)
            assert first["rollout_decision_fingerprint"] == second["rollout_decision_fingerprint"]
            # Counted as it is written: its tables whole.
            assert first["model_parameter_count"] == second["model_parameter_count"]
            assert value_fingerprint(kept.model.state_dict()) == value_fingerprint(
                whole.model.state_dict()
            )
            assert value_fingerprint(kept.optimizer.state_dict()) == value_fingerprint(
                whole.optimizer.state_dict()
            )
        for name in ("kept-2.pt", "whole-2.pt"):
            saved = torch.load(tmp_path / name, map_location="cpu", weights_only=False)
            assert saved["model"]["card_identity.low.weight"].shape[0] == CARD_COMPONENT_VOCAB
        written = [
            torch.load(tmp_path / name, map_location="cpu", weights_only=False)
            for name in ("kept-2.pt", "whole-2.pt")
        ]
        assert value_fingerprint(written[0]["model"]) == value_fingerprint(written[1]["model"])
        assert value_fingerprint(written[0]["optimizer"]) == value_fingerprint(
            written[1]["optimizer"]
        )
        # Each goes on from the other's checkpoint.
        checkpoints.load(tmp_path / "whole-2.pt", kept.model, kept.optimizer)
        checkpoints.load(tmp_path / "kept-2.pt", whole.model, whole.optimizer)
        third = kept.train_update(None, 3)
        fourth = whole.train_update(None, 3)
        assert third["rollout_decision_fingerprint"] == fourth["rollout_decision_fingerprint"]
        assert value_fingerprint(kept.model.state_dict()) == value_fingerprint(
            whole.model.state_dict()
        )


@built
@pytest.mark.integration
def test_a_held_checkpoint_is_kept_to_rows_and_known_by_its_whole_tables(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(41)
    network = PolicyValueNet()
    path = tmp_path / "held.pt"
    checkpoints.save(path, network, torch.optim.Adam(network.parameters()), 7, {})
    fingerprint = value_fingerprint(network.state_dict())
    with (
        PpoTrainer(ROOT, config(opponent_checkpoint=str(path))) as kept,
        PpoTrainer(ROOT, config(opponent_checkpoint=str(path), whole_card_tables=True)) as whole,
    ):
        assert kept.held is not None and whole.held is not None
        assert kept.held.card_identity.rows is not None
        assert whole.held.card_identity.rows is None
        assert kept.held_description["fingerprint"] == fingerprint
        assert whole.held_description["fingerprint"] == fingerprint
        first = kept.train_update()
        second = whole.train_update()
        assert first["rollout_decision_fingerprint"] == second["rollout_decision_fingerprint"]
