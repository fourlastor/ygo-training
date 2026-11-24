"""A network made wider plays as it did (`tools/widen_checkpoint.py`): every
answer, value and lead the same on decisions the library packs, with the board
attended to or pooled, and the units it has more of learning from the first
update."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from tests.views import (
    ACTIVATE,
    ATTACK,
    END_TURN,
    GRAVEYARD,
    HAND,
    MONSTER,
    NORMAL_SUMMON,
    OTHER_MONSTER,
    PASS,
    SPELL,
    SPELL_TRAP_ZONE,
    TRAP,
    batched,
    card,
    choice,
    hidden,
    named,
    view,
)
from ygo_training.checkpoints import load_inference_model, save
from ygo_training.model import PolicyValueNet

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("widen_checkpoint", ROOT / "tools/widen_checkpoint.py")
assert spec is not None and spec.loader is not None
widen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(widen)

# Decisions with cards where they lie, earlier answers and answers that name
# cards and members.
SHOWN = (
    view(
        cards=[
            card(),
            card(OTHER_MONSTER, controller=1, attack=1700),
            card(SPELL, location=HAND, position=0),
            card(TRAP, location=SPELL_TRAP_ZONE, position=8),
            card(OTHER_MONSTER, location=GRAVEYARD),
            hidden(location=SPELL_TRAP_ZONE),
        ],
        history=[
            {"code": MONSTER, "location": 2, "kind": NORMAL_SUMMON, "description": 0},
            {"code": 0, "location": 0, "kind": PASS, "description": 0},
            {"code": SPELL, "location": 2, "kind": ACTIVATE, "description": 0},
        ],
        choices=[
            choice(ACTIVATE, named(2, SPELL, location=HAND)),
            choice(ATTACK, named(0), members=[named(1, OTHER_MONSTER, controller=1)]),
            choice(END_TURN),
        ],
    ),
    view(cards=[card(), hidden()], choices=[choice(ACTIVATE, named(0)), choice(PASS)]),
    view(),
)


def answers(model: PolicyValueNet) -> tuple[torch.Tensor, ...]:
    with torch.no_grad():
        return model.evaluate(batched(*SHOWN))


@pytest.mark.parametrize("board", ["mean-pool", "individual-tokens"])
@pytest.mark.parametrize("widths", [(192, 384), (128, 256)])
def test_a_wider_network_gives_the_same_answers(board, widths):
    torch.manual_seed(5)
    narrow = PolicyValueNet(board_representation=board).eval()
    wide = widen.widened(narrow, *widths, seed=2012).eval()
    assert (wide.embedding_dim, wide.hidden_dim) == widths
    for given, widened in zip(answers(narrow), answers(wide), strict=True):
        finite = torch.isfinite(given)
        assert torch.equal(finite, torch.isfinite(widened))
        assert torch.allclose(given[finite], widened[finite], atol=1e-5, rtol=1e-5)


def test_the_units_it_has_more_of_learn_from_the_first_update():
    torch.manual_seed(5)
    narrow = PolicyValueNet()
    wide = widen.widened(narrow, 192, 384, seed=2012)
    logits, value, leads = wide.evaluate(batched(*SHOWN))
    loss = torch.log_softmax(logits, -1).nan_to_num(neginf=0.0).sum() + value.sum() + leads.sum()
    loss.backward()
    # Into each answer's score, the value and the lead, from the units it has more of.
    for head in ("score.2", "value.2", "lead.2"):
        gradient = dict(wide.named_parameters())[f"{head}.weight"].grad
        assert gradient is not None and gradient[:, 192:].abs().sum() > 0


def test_a_wider_checkpoint_plays_as_the_narrower_one(tmp_path):
    torch.manual_seed(5)
    narrow = PolicyValueNet()
    narrow_path = tmp_path / "narrow.pt"
    save(narrow_path, narrow, torch.optim.Adam(narrow.parameters()), 7, {})
    wide_path = tmp_path / "wide.pt"
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/widen_checkpoint.py"),
            str(narrow_path),
            "--embedding-dim",
            "192",
            "--hidden-dim",
            "384",
            "--output",
            str(wide_path),
        ],
        check=True,
        env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    narrowed, narrow_payload = load_inference_model(narrow_path)
    widened, payload = load_inference_model(wide_path)
    assert (widened.embedding_dim, widened.hidden_dim) == (192, 384)
    assert payload["step"] == 7
    assert payload["metadata"]["widened_from"]["hidden_dim"] == 192
    assert torch.equal(payload["rng_state"]["torch"], narrow_payload["rng_state"]["torch"])
    for given, wider in zip(answers(narrowed), answers(widened), strict=True):
        finite = torch.isfinite(given)
        assert torch.allclose(given[finite], wider[finite], atol=1e-5, rtol=1e-5)
