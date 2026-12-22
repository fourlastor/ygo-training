"""The learner's training pass compiled (`ygo_training.compiled`, `train --compile`)."""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path

import pytest
import torch

from tests.test_cli import parser
from tests.views import (
    ACTIVATE,
    MONSTER,
    OTHER_MONSTER,
    PASS,
    SPELL,
    batched,
    card,
    choice,
    facts,
    named,
    note,
    told,
    view,
)
from ygo_training import compiled
from ygo_training.__main__ import trainer_config
from ygo_training.config import TrainerConfig
from ygo_training.model import PolicyValueNet
from ygo_training.optimization import PpoOptimizer
from ygo_training.rewards import OutcomeRewardModel


def test_a_run_compiles_its_pass_by_its_flag_and_not_otherwise():
    assert trainer_config(parser().parse_args(["train", "--compile"])).compile
    assert not trainer_config(parser().parse_args(["train"])).compile
    assert not TrainerConfig().compile


def test_the_tables_gradient_is_left_out_of_the_compilers_decompositions():
    from torch._inductor.decomposition import select_decomp_table

    gradient = torch.ops.aten.embedding_dense_backward
    stock = select_decomp_table()
    kept = compiled.kept_decompositions()
    assert gradient.default in stock
    assert gradient.default not in kept and gradient.out not in kept
    # Nothing else is left out.
    assert set(stock) - set(kept) <= {gradient.default, gradient.out}


def _nowhere(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A Python without headers, no CPATH, and uv's Pythons in an empty folder."""
    include = tmp_path / "include"
    include.mkdir()
    real = sysconfig.get_paths
    monkeypatch.setattr(
        sysconfig, "get_paths", lambda *a, **k: {**real(*a, **k), "include": str(include)}
    )
    monkeypatch.delenv("CPATH", raising=False)
    home = tmp_path / "uv"
    home.mkdir()
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(home))
    return home


def test_a_python_without_headers_borrows_those_of_uvs_python_of_its_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import sys

    home = _nowhere(monkeypatch, tmp_path)
    major, minor, micro = sys.version_info[:3]
    for release in (micro, micro + 3):
        folder = home / f"cpython-{major}.{minor}.{release}-linux-x86_64-gnu"
        headers = folder / "include" / f"python{major}.{minor}"
        headers.mkdir(parents=True)
        (headers / "Python.h").write_text("")
    own = home / f"cpython-{major}.{minor}.{micro}-linux-x86_64-gnu/include/python{major}.{minor}"
    assert compiled.python_headers() == own
    assert os.environ["CPATH"] == str(own)
    # Found again in CPATH, which is left as it is.
    assert compiled.python_headers() == own
    assert os.environ["CPATH"] == str(own)


def test_a_python_without_headers_and_none_to_borrow_stops_the_run_before_its_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _nowhere(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="uv python install"):
        compiled.python_headers()
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16)
    with pytest.raises(RuntimeError, match="Python.h"):
        PpoOptimizer(
            model,
            torch.optim.Adam(model.parameters()),
            TrainerConfig(compile=True),
            OutcomeRewardModel(),
            "cpu",
        )


def _headers() -> bool:
    try:
        compiled.python_headers()
    except RuntimeError:
        return False
    return True


@pytest.mark.skipif(not _headers(), reason="no Python headers for the compiler to build with")
@pytest.mark.parametrize("seen", ["shown", "full"])
def test_a_compiled_pass_gives_the_plain_ones_answers_and_gradients(seen):
    """The compiler's numbers differ from the plain model's in their last
    digits only; the weights it steps are the model's own."""
    torch.manual_seed(11)
    model = PolicyValueNet(embedding_dim=8, hidden_dim=16, seat_view=seen).train()
    # A decision of a network shown all a player can tell holds that as well.
    tells = seen == "full"
    batch = batched(
        view(told=told() if tells else None),
        view(
            cards=[card(), card(OTHER_MONSTER)],
            choices=[
                choice(ACTIVATE, named(0), members=[named(1, OTHER_MONSTER)]),
                choice(ACTIVATE, named(code=SPELL)),
                choice(PASS),
            ],
            told=told(cards=[facts(used=1), facts(holds=0)], notes=[note(1, code=MONSTER), note(9)])
            if tells
            else None,
        ),
        view(
            choices=[choice(ACTIVATE, named(code=OTHER_MONSTER)), choice(PASS)],
            told=told(notes=[note(2, code=SPELL)]) if tells else None,
        ),
    )
    offered = batch["action_mask"].bool()

    def answers(
        call: torch.nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad()
        logits, values = call(batch)
        loss = torch.where(offered, logits, 0.0).logsumexp(-1).sum() + values.square().sum()
        loss.backward()
        grads = {
            name: weight.grad.clone()
            for name, weight in model.named_parameters()
            if weight.grad is not None
        }
        return logits.detach(), values.detach(), grads

    torch._dynamo.reset()
    plain = answers(model)
    optimizer = PpoOptimizer(
        model,
        torch.optim.Adam(model.parameters()),
        TrainerConfig(compile=True),
        OutcomeRewardModel(),
        "cpu",
    )
    call = optimizer.learner
    assert call is not model and optimizer.learner is call
    # The weights are the model's own: no copy is stepped.
    assert {weight.data_ptr() for weight in call.parameters()} == {
        weight.data_ptr() for weight in model.parameters()
    }
    found = answers(call)
    assert torch.isneginf(found[0][~offered]).all()
    assert torch.allclose(found[0][offered], plain[0][offered], atol=1e-5, rtol=1e-4)
    assert torch.allclose(found[1], plain[1], atol=1e-5, rtol=1e-4)
    assert found[2].keys() == plain[2].keys()
    for name, grad in plain[2].items():
        assert torch.allclose(found[2][name], grad, atol=1e-5, rtol=1e-3), name
    # A run that is not compiled calls the model itself.
    assert (
        PpoOptimizer(
            model,
            torch.optim.Adam(model.parameters()),
            TrainerConfig(),
            OutcomeRewardModel(),
            "cpu",
        ).learner
        is model
    )
    torch._dynamo.reset()
