"""A checkpoint as an ONNX graph, for a project that runs the network with
ONNX Runtime (in a page, `onnxruntime-web`) rather than a forward pass of
its own.

    uv run --with onnx --with onnxruntime python tools/export_onnx.py \\
        runs/example/checkpoints/model-02279.pt exported/model-02279.onnx

The graph is the network's forward pass (`PolicyValueNet.forward` of
`ygo_training/model.py`), its weights in it. Its inputs are the arrays the
shared crates build for a batch of decisions (`Environment.batch`, of
`native/ygo-model-input`), under their names and in their types: 64-bit
whole numbers, 32-bit floats and booleans (in a page, `BigInt64Array`,
`Float32Array` and `Uint8Array`). The first dimension of each is the
batch's, and those the decisions differ in are named `cards`, `actions`,
`members` and `history`. Its outputs are `logits`, a score for each answer
of each decision, minus infinity where a decision has no such answer, and
`value`. The answer the network takes is the highest score's, the first of
them where several are equal, as copies of a card that lie alike are.

Two things are written otherwise for the graph, and answer the same. The
history's LSTM reads its batch as it is, where the network hands it over
packed (`_history`), every row at the batch's length: the same steps in
the same order. And a whole number's low 16 bits and the next 16 (a card's
code, an answer member's value), which ONNX takes with bits only from
numbers without a sign, are the remainder and the floor of its division by
65,536, which they are in two's complement, a sign or not.

With `--trim` the two tables a card's code is looked up in, 65,536 rows
each and 25 of a 7M network's 28 MB, keep only the rows of the cards of the
databases the engine reads, as a network keeps them in training
(`ygo_training/card_rows.py`): every such card reads the same numbers, and
a half of a code that no card of them has reads a row of zeros, where the
whole tables hold a row that was drawn at random and never learnt. The
graph looks a half's row up among those kept first, and is held to the
network kept so; how many decisions of the vectors the trim changes is
told (one at 2026-12-12: the decision made by hand to fill every
dimension, whose cards' codes are made up).

Before the file is kept, ONNX Runtime answers every decision of the shared
vectors (`native/ygo-model-input/input/vectors/decisions.json`) with it,
one at a time and all in one batch, beside the network in PyTorch: every
score within 0.001 of the network's, the same answers missing, the same
answer taken wherever its two best lie further apart than that, and the
value within 0.001. Otherwise nothing is written.

`onnx` and `onnxruntime` are not the project's dependencies: `uv run
--with` brings them for the run.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_checkpoint import CHECKOUTS, VECTORS, exportable, read_as_ever, revision

from ygo_training.card_rows import HALVES, CardRows, database_rows, kept_table
from ygo_training.checkpoints import load_inference_model, value_fingerprint
from ygo_training.environment import Environment
from ygo_training.model import PolicyValueNet
from ygo_training.schema import PACKED_ARRAY_SCHEMA

# The opset the graph is written in: ONNX Runtime has read it since 1.12.
OPSET = 17
# How far the graph may answer from the network: scores reach the hundreds,
# and the two differ by the last digits of their arithmetic.
TOLERANCE = 1e-3
# What batching adds to a decision's arrays: each row's lengths, and which
# answers each has.
BATCHED: dict[str, list[str]] = {
    "state_lengths": [],
    "history_lengths": [],
    "action_mask": ["actions"],
}


def dimensions(name: str) -> list[int | str]:
    """An array's dimensions after the batch's, as the input describes them."""
    if name in BATCHED:
        return list(BATCHED[name])
    if name not in PACKED_ARRAY_SCHEMA:
        raise ValueError(f"The batch holds {name}, which the input does not describe")
    shape = list(PACKED_ARRAY_SCHEMA[name]["shape"])
    # A decision's one number is a number a row in a batch.
    return [] if shape == [1] else shape


def axes(names: list[str]) -> dict[str, dict[int, str]]:
    """The dimensions of each input that differ between batches, by name."""
    return {
        name: {0: "batch"}
        | {
            1 + place: dimension
            for place, dimension in enumerate(dimensions(name))
            if isinstance(dimension, str)
        }
        for name in names
    }


def register() -> None:
    """`&` and `>>` of whole numbers, as the graph takes them."""
    from torch.onnx import register_custom_op_symbolic, symbolic_helper

    def constant(g: Any, value: int) -> Any:
        return g.op("Constant", value_t=torch.tensor(value, dtype=torch.int64))

    def bitwise_and(g: Any, a: Any, b: Any) -> Any:
        # Of masks, And. Of a whole number and a mask of its low bits, the
        # remainder by their power of two: ONNX's Mod gives it the sign of
        # the divisor, as the bits are in two's complement.
        if symbolic_helper._is_bool(a) and symbolic_helper._is_bool(b):
            return g.op("And", a, b)
        mask = symbolic_helper._maybe_get_const(b, "i")
        if not isinstance(mask, int) or mask < 0 or mask & (mask + 1):
            raise ValueError(
                f"Only a whole number's low bits are written to a graph, not & {mask!r}"
            )
        return g.op("Mod", a, constant(g, mask + 1), fmod_i=0)

    def right_shift(g: Any, a: Any, b: Any) -> Any:
        # The floor of the quotient by the power of two, the remainder taken
        # off first, so that it divides exactly.
        shift = symbolic_helper._maybe_get_const(b, "i")
        if not isinstance(shift, int) or not 0 <= shift < 63:
            raise ValueError(f"Only a shift by a number is written to a graph, not >> {shift!r}")
        power = constant(g, 1 << shift)
        return g.op("Div", g.op("Sub", a, g.op("Mod", a, power, fmod_i=0)), power)

    for name in ("aten::__and_", "aten::bitwise_and"):
        register_custom_op_symbolic(name, bitwise_and, OPSET)
    for name in ("aten::__rshift_", "aten::bitwise_right_shift"):
        register_custom_op_symbolic(name, right_shift, OPSET)


class Graph(torch.nn.Module):
    """The network as the graph is made of it: its arrays one by one, in an
    order, and its history's LSTM given its batch as it is."""

    def __init__(self, model: PolicyValueNet, names: list[str]):
        super().__init__()
        self.model = model
        self.names = names

        def history(
            tensor: dict[str, torch.Tensor], described: torch.Tensor | None = None
        ) -> torch.Tensor:
            steps = model._history_steps(tensor, described)
            output, _ = model.history(steps)
            return model._history_read(output, tensor["history_lengths"])

        model._history = history  # type: ignore[method-assign]

    def forward(self, *arrays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(dict(zip(self.names, arrays, strict=True)))


def trimmed(model: PolicyValueNet) -> CardRows:
    """The network's card identity kept to the rows of the databases' cards,
    as `CardIdentityEmbedding.keep` keeps a network that does not learn, but
    for the hook by which such a network refuses to give its state: the
    exporter reads the state."""
    rows = database_rows(ROOT)
    identity = model.card_identity
    for half in HALVES:
        setattr(
            identity, half, kept_table(getattr(identity, half).weight, rows.of(half), learns=False)
        )
    identity.rows = rows
    return rows


def tensors(batch: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(array) for name, array in batch.items()}


def compared(
    found: tuple[np.ndarray, np.ndarray], expected: tuple[np.ndarray, np.ndarray]
) -> dict[str, Any]:
    """How a batch's answers from the graph stand to the network's."""
    logits, value = found
    told_logits, told_value = expected
    present = np.isfinite(told_logits)
    worst = float(np.abs(logits[present] - told_logits[present]).max()) if present.any() else 0.0
    taken = 0
    for row, told in zip(logits, told_logits, strict=True):
        best = np.sort(told[np.isfinite(told)])[::-1]
        apart = len(best) < 2 or best[0] - best[1] > TOLERANCE
        taken += int(apart and int(np.argmax(row)) != int(np.argmax(told)))
    return {
        "missing_differ": int((np.isfinite(logits) != present).sum()),
        "worst_score": worst,
        "worst_value": float(np.abs(value - told_value).max()),
        "taken_differ": taken,
    }


def export(checkpoint: Path, output: Path, vectors: Path, *, trim: bool = False) -> dict[str, Any]:
    """Write the graph of `checkpoint` to `output` once it answers the
    decisions of `vectors` as the network does, and say how near it came;
    with ``trim``, its card identity kept to the databases' rows."""
    try:
        import onnx
        import onnxruntime
    except ImportError as missing:
        raise SystemExit(
            f"{missing.name} is not installed: uv run --with onnx --with onnxruntime python "
            "tools/export_onnx.py ..."
        ) from missing
    model, payload = load_inference_model(checkpoint, device="cpu")
    exportable(model, checkpoint)
    read_as_ever(model, checkpoint)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    views = [
        decision["view"] for decision in json.loads(vectors.read_text(encoding="utf8"))["decisions"]
    ]
    with Environment(ROOT) as environment:
        batches = [environment.batch([view]) for view in views] + [environment.batch(views)]

    # The network's own answers, before its history is read otherwise.
    def answered() -> list[tuple[np.ndarray, ...]]:
        with torch.no_grad():
            return [tuple(part.numpy() for part in model(tensors(batch))) for batch in batches]

    expected = whole = answered()
    names = list(batches[0])
    widths = axes(names)

    # Traced on the decision widest in every dimension that varies.
    def narrowest(batch: dict[str, np.ndarray]) -> int:
        return min(
            batch[name].shape[place]
            for name in names
            for place, dimension in widths[name].items()
            if dimension != "batch"
        )

    example = max(batches[:-1], key=narrowest)
    register()
    metadata = payload.get("metadata", {})
    about = {
        "checkpoint": checkpoint.name,
        "step": str(payload.get("step")),
        "format_version": str(payload.get("format_version")),
        "fingerprint": value_fingerprint(model.state_dict()),
        "board_representation": str(model.board_representation),
        "policy_input_schema_digest": str(metadata.get("policy_input_schema_digest")),
        **{f"revision.{name}": str(revision(ROOT / folder)) for name, folder in CHECKOUTS.items()},
    }
    # Kept to its rows once its fingerprint, of the whole tables, is taken.
    # The graph is then held to the network so kept, which answers as the
    # whole tables do every decision but one that names a code outside the
    # databases: told apart.
    changed = 0
    if trim:
        rows = trimmed(model)
        about["card_identity"] = (
            f"kept to the rows of the databases' cards: {len(rows.low)} of the low halves' "
            f"65,536, {len(rows.high)} of the high halves'"
        )
        expected = answered()
        changed = sum(
            not all(np.array_equal(kept, told) for kept, told in zip(after, before, strict=True))
            for after, before in zip(expected[:-1], whole[:-1], strict=True)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        written = Path(folder) / output.name
        torch.onnx.export(
            Graph(model, names),
            tuple(torch.from_numpy(example[name]) for name in names),
            str(written),
            dynamo=False,
            input_names=names,
            output_names=["logits", "value"],
            dynamic_axes=widths | {"logits": {0: "batch", 1: "actions"}, "value": {0: "batch"}},
            opset_version=OPSET,
            do_constant_folding=True,
        )
        graph = onnx.load(str(written))
        graph.doc_string = (
            "The trainer's PolicyValueNet (ygo_training/model.py). Inputs: the arrays of "
            "native/ygo-model-input for a batch of decisions, by name. Outputs: logits, a "
            "score for each answer, -inf where there is none; value."
        )
        onnx.helper.set_model_props(graph, about)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(written))
        session = onnxruntime.InferenceSession(str(written), providers=["CPUExecutionProvider"])
        fed = [given.name for given in session.get_inputs()]
        found = [
            compared(tuple(session.run(None, {name: batch[name] for name in fed})), told)
            for batch, told in zip(batches, expected, strict=True)
        ]
        checked = {
            "decisions": len(views),
            "missing_differ": sum(each["missing_differ"] for each in found),
            "worst_score": max(each["worst_score"] for each in found),
            "worst_value": max(each["worst_value"] for each in found),
            "taken_differ": sum(each["taken_differ"] for each in found),
            "together": found[-1],
            # Decisions the trim changes the network's answers to.
            "trim_changed": changed,
        }
        if (
            checked["missing_differ"]
            or checked["taken_differ"]
            or checked["worst_score"] > TOLERANCE
            or checked["worst_value"] > TOLERANCE
        ):
            raise SystemExit(
                f"The graph does not answer as the network does, not written: {checked}"
            )
        written.replace(output)
    return {"about": about, "inputs": fed, "checked": checked}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="the graph's file, NAME.onnx")
    parser.add_argument(
        "--vectors",
        type=Path,
        default=ROOT / VECTORS,
        help="the decisions the graph is held to (the shared repository's unless said)",
    )
    parser.add_argument(
        "--trim",
        action="store_true",
        help="keep the card identity's tables to the rows of the databases' cards",
    )
    args = parser.parse_args()
    for path in (args.checkpoint, args.vectors):
        if not path.is_file():
            raise SystemExit(f"No file at {path}")
    found = export(args.checkpoint, args.output, args.vectors.resolve(), trim=args.trim)
    about, checked = found["about"], found["checked"]
    print(
        f"{about['checkpoint']} after {about['step']} updates ({about['board_representation']}): "
        f"{args.output.stat().st_size / 1e6:.1f} MB, {len(found['inputs'])} inputs, opset {OPSET}"
    )
    if "card_identity" in about:
        print(
            f"its card identity {about['card_identity']}; the network so kept answers "
            f"{checked['trim_changed']} of the {checked['decisions']} decisions otherwise than the "
            "whole tables, those that name a code outside the databases"
        )
    print(
        f"{checked['decisions']} decisions, one at a time and in one batch, as the network answers "
        f"them: scores within {checked['worst_score']:.1e}, values within {checked['worst_value']:.1e}, "
        "the same answers taken"
    )


if __name__ == "__main__":
    main()
