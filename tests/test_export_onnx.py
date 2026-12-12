"""A checkpoint written as an ONNX graph, for a project that runs it with
ONNX Runtime. Run with the two packages it needs, which the project does
not hold: `uv run --with onnx --with onnxruntime pytest tests/test_export_onnx.py`."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ygo_training.checkpoints import save
from ygo_training.environment import Environment
from ygo_training.model import PolicyValueNet

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location("export_onnx", ROOT / "tools/export_onnx.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


@pytest.mark.parametrize("board", ["mean-pool", "individual-tokens"])
def test_a_checkpoint_is_written_as_a_graph_that_answers_as_it_does(tmp_path, board):
    torch.manual_seed(5)
    model = PolicyValueNet(board_representation=board)
    checkpoint = tmp_path / "model-00002.pt"
    save(checkpoint, model, torch.optim.Adam(model.parameters()), 2, {})
    written = tmp_path / "exported" / "model.onnx"

    found = tool.export(checkpoint, written, ROOT / tool.VECTORS)

    checked = found["checked"]
    assert checked["decisions"] > 100
    assert checked["missing_differ"] == 0 and checked["taken_differ"] == 0
    assert checked["worst_score"] <= tool.TOLERANCE and checked["worst_value"] <= tool.TOLERANCE
    # Only the graph is left in the folder.
    assert [path.name for path in written.parent.iterdir()] == ["model.onnx"]
    graph = onnx.load(str(written))
    told = {prop.key: prop.value for prop in graph.metadata_props}
    assert told["checkpoint"] == "model-00002.pt" and told["board_representation"] == board
    # Its inputs are the batch's arrays by name, their varying dimensions named.
    inputs = {given.name: given for given in graph.graph.input}
    assert set(found["inputs"]) == set(inputs)
    dims = [
        dim.dim_param or dim.dim_value
        for dim in inputs["action_member_categories"].type.tensor_type.shape.dim
    ]
    assert dims == ["batch", "actions", "members", 8]
    assert [
        dim.dim_param or dim.dim_value for dim in inputs["context_card"].type.tensor_type.shape.dim
    ] == ["batch", 7]


def test_a_trimmed_graph_answers_every_card_of_the_databases_as_the_whole_one(tmp_path):
    torch.manual_seed(5)
    model = PolicyValueNet(board_representation="mean-pool")
    checkpoint = tmp_path / "model-00002.pt"
    save(checkpoint, model, torch.optim.Adam(model.parameters()), 2, {})
    whole, kept = tmp_path / "whole.onnx", tmp_path / "kept.onnx"
    tool.export(checkpoint, whole, ROOT / tool.VECTORS)

    found = tool.export(checkpoint, kept, ROOT / tool.VECTORS, trim=True)

    # A quarter of the whole graph, its tables kept to the rows the databases' cards read.
    assert kept.stat().st_size < whole.stat().st_size / 3
    told = {prop.key: prop.value for prop in onnx.load(str(kept)).metadata_props}
    assert told["card_identity"].startswith("kept to the rows of the databases' cards")
    # The one decision of the vectors that names codes outside the databases
    # (made up, by hand) is the one the trim changes, and no other.
    assert found["checked"]["trim_changed"] == 1
    sessions = [
        onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for path in (whole, kept)
    ]
    fed = [given.name for given in sessions[0].get_inputs()]
    views = [each["view"] for each in json.loads((ROOT / tool.VECTORS).read_text())["decisions"]]
    alike = 0
    with Environment(ROOT) as environment:
        for view in views:
            batch = environment.batch([view])
            answers = [
                session.run(None, {name: batch[name] for name in fed}) for session in sessions
            ]
            alike += all(np.array_equal(a, b) for a, b in zip(*answers, strict=True))
    assert alike == len(views) - 1


def test_a_numbers_bits_are_taken_as_the_network_takes_them(tmp_path):
    """The remainder and floor that stand for `&` and `>>` in the graph are
    the bits, a sign or not, past 32 bits or not."""

    class Halves(torch.nn.Module):
        def forward(self, number: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return number & 0xFFFF, (number >> 16) & 0xFFFF, (number > 0) & (number < 70000)

    numbers = torch.tensor(
        [
            0,
            1,
            65535,
            65536,
            65537,
            89631139,
            4294967295,
            (1 << 40) + 123,
            -1,
            -65536,
            -65537,
            -(1 << 40) - 5,
        ]
    )
    tool.register()
    written = tmp_path / "halves.onnx"
    torch.onnx.export(
        Halves(),
        (numbers,),
        str(written),
        dynamo=False,
        input_names=["number"],
        dynamic_axes={"number": {0: "count"}},
        opset_version=tool.OPSET,
    )
    session = onnxruntime.InferenceSession(str(written), providers=["CPUExecutionProvider"])

    found = session.run(None, {"number": numbers.numpy()})

    for graph, network in zip(found, Halves()(numbers), strict=True):
        assert np.array_equal(graph, network.numpy())
