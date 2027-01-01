from __future__ import annotations

import inspect
import json
import marshal
import os
import random
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch

from .card_table import CardTable
from .config import left_out
from .model import PolicyValueNet
from .schema import model_policy_input_schema, schema_digest

# Format 13 is the first whose input is built from the view of a ygo-policies
# seat. Checkpoints of earlier formats read another input and do not load
# here.
# Format 14 is format 13 with the lead head. Format 15 (2026-10-16) reads no
# deck list: checkpoints of formats 13 and 14 read both and do not load here,
# and the revisions before it run them. Format 16 (2026-10-17) is format 15
# told more of a card than its input gives, by the code it carries
# (`card_table`): the cards' descriptions, or identities it hides. A model
# told nothing more is written in format 15, which revisions before 16 load
# as well; the input of the two is the same. Format 17 (2026-12-12) is a
# network that reads a card's identity as a row of its own (`model.
# CardRowEmbedding`, its codes in its state), told more of a card or not: no
# revision before it reads such a network, whose input is format 15's.
# Format 18 (2026-12-16) is a network that reads an answer's members and the
# effect it names otherwise than every network before it (`ANSWER_READING`,
# docs/gen-3-candidates.md, 18), of halves or of rows: no revision before it
# reads such a network, whose input is format 15's. Format 19 (2026-12-16) is
# a network whose state reads the cards of the seat's view once each has read
# the others (`board_representation` ``attended-mean``, `model.AttendedCards`,
# docs/gen-3-candidates.md, 1), whatever else it reads: no revision before it
# reads such a network, whose input is format 15's. Format 20 (2026-12-17) is
# a network trained on what its seat keeps of the other player's cards
# (`seat_view` ``kept``, experiments/2026-12-17-kept-cards-and-belief-head.md),
# whatever else it reads: its input's arrays are format 15's, filled from that
# view, and no revision before it seats such a network as it was trained.
# Format 21 (2026-12-22) is a network shown all a player can tell (`seat_view`
# ``full``, docs/gen-3-candidates.md, 22), whatever else it reads: its input is
# format 15's arrays, filled from that view, and those that hold the rest
# (`schema.TOLD_ARRAY_SCHEMA`), and no revision before it makes them.
# Format 22 (2026-12-26) is a network whose layers are normalised (`layer_norm`,
# `model.NormedLinear`, experiments/2026-12-26-what-learns-faster.md), whatever else it
# reads, whose description says all of it: no revision before it reads such a
# network, whose input is the one its view has. Format 23 (2026-12-26) is a
# network whose answers read the cards of the state and each other
# (`answer_layers`, `model.ReadingAnswers`, docs/gen-3-candidates.md, 1), whatever
# else it reads, its layers normalised or not, its input its view's: no
# revision before it reads one. Format 24 (2026-12-30) is a network that sees
# the hidden cards (`seat_view` ``sighted``,
# experiments/2026-12-30-an-opponent-that-sees-the-cards.md), whatever else it
# reads: its input's arrays are format 15's, filled with nothing hidden but the
# Decks' order. It is for training and its measures only, and no revision that
# plays elsewhere reads one. Format 25 (2027-01-01) is a network shown all a
# player can tell and the other player's cards that follow from it by elimination
# (`seat_view` ``certain``, experiments/2027-01-01-shown-what-elimination-tells.md),
# whatever else it reads, in the arrays of format 21: a trial's, seated nowhere
# else.
FORMAT_VERSION = 15
CARDS_FORMAT = 16
ROWS_FORMAT = 17
ANSWERS_FORMAT = 18
ATTENDED_FORMAT = 19
KEPT_FORMAT = 20
FULL_FORMAT = 21
NORMED_FORMAT = 22
READING_FORMAT = 23
SIGHTED_FORMAT = 24
CERTAIN_FORMAT = 25
LOADED_FORMATS = (
    FORMAT_VERSION,
    CARDS_FORMAT,
    ROWS_FORMAT,
    ANSWERS_FORMAT,
    ATTENDED_FORMAT,
    KEPT_FORMAT,
    FULL_FORMAT,
    NORMED_FORMAT,
    READING_FORMAT,
    SIGHTED_FORMAT,
    CERTAIN_FORMAT,
)
# How a network reads an answer's members and effect (`PolicyValueNet.
# member_values` and `effect_index`), as every network read them before
# format 18.
ANSWER_READING = {"member_values": "whole", "effect_index": "number"}
# Where a network of a row for each card keeps its codes in its state.
IDENTITY_CODES = "card_identity.codes"
# A checkpoint's files are named as they will be with this after it, until
# they are finished. What lists a run's checkpoints looks for `model-*.pt`
# and passes such a name by. It has no dot of its own: torch names the
# archive it writes after the file, less its last extension, and so writes
# the bytes it would write to the checkpoint's own name.
UNFINISHED = "-tmp"


def _fingerprint_value(digest, value: Any) -> None:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode())
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode())
        digest.update(b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict\0")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _fingerprint_value(digest, key)
            _fingerprint_value(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(b"tuple\0" if isinstance(value, tuple) else b"list\0")
        for item in value:
            _fingerprint_value(digest, item)
    else:
        digest.update(type(value).__name__.encode())
        digest.update(b"\0")
        digest.update(repr(value).encode())
        digest.update(b"\0")


def value_fingerprint(value: Any) -> str:
    """Return a stable digest for nested scalar/tensor training data."""
    digest = sha256()
    _fingerprint_value(digest, value)
    return digest.hexdigest()


def records_fingerprint(records: Any) -> str:
    """Return a stable digest of plain records: dictionaries, lists, numbers and words, each
    dictionary's keys in the order they were set. It is not `value_fingerprint`'s, which takes
    half a second over the decisions of an update where this takes a few hundredths; records
    that hold anything else are given to that one."""
    try:
        # Written in version 2 the same values are the same bytes: no reference is made to a
        # value met before, which would tell one object from another equal to it.
        written = marshal.dumps(records, 2)
    except ValueError:
        return value_fingerprint(records)
    return sha256(written).hexdigest()


def training_state_fingerprints(
    path: Path, map_location: str | torch.device = "cpu"
) -> dict[str, str | None]:
    """Hash resumable state while excluding variable checkpoint metadata."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    result: dict[str, str | None] = {}
    for name in ("model", "optimizer", "rng_state"):
        if name not in payload:
            result[name] = None
            continue
        result[name] = value_fingerprint(payload[name])
    return result


def format_of(model: torch.nn.Module) -> int:
    """The format a model's checkpoints are written in."""
    if getattr(model, "seat_view", "shown") == "sighted":
        return SIGHTED_FORMAT
    if getattr(model, "seat_view", "shown") == "certain":
        return CERTAIN_FORMAT
    if getattr(model, "answer_layers", 0):
        return READING_FORMAT
    if getattr(model, "layer_norm", False):
        return NORMED_FORMAT
    seen = {"kept": KEPT_FORMAT, "full": FULL_FORMAT}.get(getattr(model, "seat_view", "shown"))
    if seen is not None:
        return seen
    if getattr(model, "board_representation", "mean-pool") == "attended-mean":
        return ATTENDED_FORMAT
    if answer_reading(model) != ANSWER_READING:
        return ANSWERS_FORMAT
    if getattr(model, "card_rows", "halves") != "halves":
        return ROWS_FORMAT
    told = getattr(model, "reads_descriptions", False) or getattr(model, "hides_identities", False)
    return CARDS_FORMAT if told else FORMAT_VERSION


def saved_seat_view(metadata: dict[str, Any]) -> str:
    """What a checkpoint's network was trained to be shown of a duel
    (`PolicyValueNet.seat_view`): as its description says, which says it
    only of one shown more than a pilot is."""
    return str(metadata.get("seat_view", "shown"))


def saved_layer_norm(metadata: dict[str, Any]) -> bool:
    """Whether the layers of a checkpoint's network are normalised
    (`PolicyValueNet.layer_norm`): as its description says, which says it
    only of one whose are."""
    return bool(metadata.get("layer_norm", False))


def saved_answer_layers(metadata: dict[str, Any]) -> int:
    """In how many layers the answers of a checkpoint's network read the cards
    and each other (`PolicyValueNet.answer_layers`): as its description says,
    which says it only of one whose do."""
    return int(metadata.get("answer_layers", 0))


def saved_card_rows(metadata: dict[str, Any]) -> str:
    """How a checkpoint's model reads a card's identity (`PolicyValueNet.
    card_rows`): as its description says, which says it only of rows."""
    return str(metadata.get("card_rows", "halves"))


def answer_reading(model: torch.nn.Module) -> dict[str, str]:
    """How a model reads an answer's members and the effect it names."""
    return {name: str(getattr(model, name, value)) for name, value in ANSWER_READING.items()}


def saved_answer_reading(metadata: dict[str, Any]) -> dict[str, str]:
    """How a checkpoint's model reads an answer's members and effect: as its
    description says, which says it only where it is other than
    `ANSWER_READING`."""
    return {name: str(metadata.get(name, value)) for name, value in ANSWER_READING.items()}


def saved_identity_codes(state: dict[str, Any]) -> torch.Tensor | None:
    """The cards a checkpoint's model has a row each of, from its state:
    none for a model of halves."""
    codes = state.get(IDENTITY_CODES)
    return None if codes is None else codes.detach().to("cpu")


def card_options(model: torch.nn.Module) -> dict[str, Any]:
    """What a model is told of a card beside its input, as its checkpoints
    say it: whether it reads the cards' descriptions, the share of the cards
    whose identities it hides in an update, and its table's fingerprint."""
    state = model.state_dict()
    table = CardTable.of_state(state)
    return {
        "card_descriptions": bool(getattr(model, "reads_descriptions", False)),
        "hide_identities": float(getattr(model, "hide_identities", 0.0)),
        "card_table": None
        if table is None
        else value_fingerprint(
            {name: value for name, value in vars(table).items() if value is not None}
        ),
    }


# How wide every network was before a checkpoint could say otherwise:
# `PolicyValueNet`'s own widths.
WIDTHS = {
    name: int(inspect.signature(PolicyValueNet.__init__).parameters[name].default)
    for name in ("embedding_dim", "hidden_dim")
}


def network_widths(model: torch.nn.Module) -> dict[str, int]:
    """How wide a model is: a card's identity and what each answer is told of
    a card (``embedding_dim``), and what it carries of a decision
    (``hidden_dim``)."""
    return {name: int(getattr(model, name, width)) for name, width in WIDTHS.items()}


def saved_network_widths(metadata: dict[str, Any]) -> dict[str, int]:
    """How wide a checkpoint's model is: as its description says, which it
    says only where they are other than `WIDTHS`."""
    return {name: int(metadata.get(name, width)) for name, width in WIDTHS.items()}


def saved_card_options(metadata: dict[str, Any]) -> dict[str, Any]:
    """What a checkpoint's model was told of a card beside its input: nothing
    for one of format 15."""
    return {
        "card_descriptions": bool(metadata.get("card_descriptions", False)),
        "hide_identities": float(metadata.get("hide_identities", 0.0)),
        "card_table": metadata.get("card_table"),
    }


def folded_pairing(metadata: dict[str, Any]) -> tuple[str, str] | None:
    """The one pairing of decks a checkpoint written by
    `tools/fold_deck_lists.py` plays, its seat's deck and the other seat's:
    the two deck lists a network of format 14 read are folded into its first
    layer as they are in those duels alone. None for every other checkpoint."""
    folded = metadata.get("folded_deck_lists")
    if folded is None:
        return None
    return str(folded["own"]), str(folded["opponent"])


def _check_pairings(
    path: Path, metadata: dict[str, Any], pairings: Iterable[tuple[str, str]] | None
) -> None:
    pairing = folded_pairing(metadata)
    if pairing is None:
        return
    named = None if pairings is None else set(pairings)
    if named != {pairing}:
        played = (
            ": it was not told what it plays here"
            if named is None
            else ": here it would play " + ", ".join(f"{a} against {b}" for a, b in sorted(named))
        )
        raise ValueError(
            f"{path} was folded for {pairing[0]} against {pairing[1]} "
            f"(tools/fold_deck_lists.py) and plays nothing else{played}"
        )


def _description(path: Path) -> Path:
    """Where a checkpoint's step and metadata are written for a reader."""
    return path.with_suffix(path.suffix + ".json")


def _unfinished(path: Path) -> Path:
    """What a file is called while it is written."""
    return path.with_name(path.name + UNFINISHED)


def write(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    metadata: dict,
) -> None:
    """Write a checkpoint and its description whole, under other names than
    theirs: `finish` gives them their own, and `discard` removes them.

    What has to be done before the checkpoint counts is done between the
    two: a process stopped meanwhile leaves the checkpoint before it the
    latest of its run. What a killed one leaves under the other names is
    written over when the run goes on, which writes the same checkpoint
    again.
    """
    board_representation = str(model.board_representation)
    leave_out = left_out(getattr(model, "leave_out", ()))
    metadata = dict(metadata)
    saved_board_representation = metadata.setdefault("board_representation", board_representation)
    if saved_board_representation != board_representation:
        raise ValueError(
            f"Checkpoint metadata board representation is {saved_board_representation!r}, "
            f"but the model uses {board_representation!r}"
        )
    if left_out(metadata.setdefault("leave_out", list(leave_out))) != leave_out:
        raise ValueError(
            f"Checkpoint metadata leaves out {metadata['leave_out']!r}, but the model {list(leave_out)!r}"
        )
    view = str(getattr(model, "seat_view", "shown"))
    input_schema = model_policy_input_schema(
        board_representation=board_representation, leave_out=leave_out, seat_view=view
    )
    supplied_schema = metadata.setdefault("policy_input_schema", input_schema)
    if supplied_schema != input_schema:
        raise ValueError("Checkpoint metadata policy input schema is not canonical")
    input_schema_digest = schema_digest(input_schema)
    supplied_digest = metadata.setdefault("policy_input_schema_digest", input_schema_digest)
    if supplied_digest != input_schema_digest:
        raise ValueError("Checkpoint metadata policy input schema digest is not canonical")
    for name, value in card_options(model).items():
        if metadata.setdefault(name, value) != value:
            raise ValueError(
                f"Checkpoint metadata {name} is {metadata[name]!r}, the model's {value!r}"
            )
    # A model of other widths than every network had says so; one of those
    # widths is described as before.
    widths = network_widths(model)
    if widths != WIDTHS:
        for name, value in widths.items():
            metadata.setdefault(name, value)
    if saved_network_widths(metadata) != widths:
        raise ValueError(
            f"Checkpoint metadata says the network is {saved_network_widths(metadata)} wide, "
            f"the model is {widths}"
        )
    # So too a model of a row for each card; one of halves as before.
    rows = str(getattr(model, "card_rows", "halves"))
    if rows != "halves":
        metadata.setdefault("card_rows", rows)
    if saved_card_rows(metadata) != rows:
        raise ValueError(
            f"Checkpoint metadata says a card's identity is read as {saved_card_rows(metadata)}, "
            f"the model reads it as {rows}"
        )
    # And one that reads an answer's members or effect as no network did before
    # format 18; one that reads them as before, as before.
    reading = answer_reading(model)
    for name, value in reading.items():
        if value != ANSWER_READING[name]:
            metadata.setdefault(name, value)
    if saved_answer_reading(metadata) != reading:
        raise ValueError(
            f"Checkpoint metadata says the network reads an answer as "
            f"{saved_answer_reading(metadata)}, the model as {reading}"
        )
    # And one shown more than a pilot is; one shown what a pilot is, as before.
    if view != "shown":
        metadata.setdefault("seat_view", view)
    if saved_seat_view(metadata) != view:
        raise ValueError(
            f"Checkpoint metadata says the network's seat is shown {saved_seat_view(metadata)!r}, "
            f"the model's {view!r}"
        )
    # And one whose layers are normalised; one whose are not, as before.
    normed = bool(getattr(model, "layer_norm", False))
    if normed:
        metadata.setdefault("layer_norm", True)
    if saved_layer_norm(metadata) != normed:
        raise ValueError(
            f"Checkpoint metadata says the network's layers are "
            f"{'normalised' if saved_layer_norm(metadata) else 'not normalised'}, the model's "
            f"{'are' if normed else 'are not'}"
        )
    # And one whose answers read the cards and each other; one whose do not, as before.
    layers = int(getattr(model, "answer_layers", 0))
    if layers:
        metadata.setdefault("answer_layers", layers)
    if saved_answer_layers(metadata) != layers:
        raise ValueError(
            f"Checkpoint metadata says the network's answers read the cards in "
            f"{saved_answer_layers(metadata)} layers, the model's in {layers}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(
            {
                "format_version": format_of(model),
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng_state": {
                    "python": random.getstate(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                "metadata": metadata,
            },
            _unfinished(path),
        )
        _unfinished(_description(path)).write_text(
            json.dumps({"format_version": format_of(model), "step": step, **metadata}, indent=2)
        )
    except BaseException:
        discard(path)
        raise


# What a run keeps beside each of its checkpoints, never in one, so that
# nothing that plays holds it: the critic that sees the hidden cards
# (`ygo_training/critic.py`), the head that learns how cards work
# (`ygo_training/card_head.py`) and the head that guesses the other
# player's hidden cards (`ygo_training/belief_head.py`).
KEPT_BESIDE = ("critic", "card-head", "belief-head")


def beside(path: Path, kind: str) -> Path:
    """Where a run keeps its ``kind`` (one of `KEPT_BESIDE`) beside its
    checkpoint ``path``."""
    return path.with_name(f"{kind}-" + path.name.removeprefix("model-"))


def write_beside(
    path: Path, kind: str, module: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int
) -> None:
    """Write what is kept beside the checkpoint ``path`` under another name
    than its own, as `write` writes the checkpoint: `finish` gives it its
    name with the checkpoint's, and `discard` removes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"step": step, kind: module.state_dict(), "optimizer": optimizer.state_dict()},
        _unfinished(beside(path, kind)),
    )


def load_beside(
    path: Path,
    kind: str,
    module: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    map_location: str | torch.device = "cpu",
) -> None:
    """What was kept beside the checkpoint ``path``, and its optimizer, for a
    run that goes on from it."""
    kept = beside(path, kind)
    if not kept.exists():
        raise FileNotFoundError(f"No {kind} is kept beside {path}: {kept} is missing")
    payload = torch.load(kept, map_location=map_location, weights_only=False)
    module.load_state_dict(payload[kind])
    optimizer.load_state_dict(payload["optimizer"])
    counted_here(optimizer)


def counted_here(optimizer: torch.optim.Optimizer) -> None:
    """Keep the count of each weight's steps on the processor, as an optimizer
    begun anew does. A checkpoint read onto a card brings the counts there,
    and Adam reads each one twice a step: a run that went on from a checkpoint
    waited for its card 122 times a learning step (2026-12-29)."""
    for group in optimizer.param_groups:
        if group.get("capturable") or group.get("fused"):
            continue
        for weight in group["params"]:
            count = optimizer.state.get(weight, {}).get("step")
            if torch.is_tensor(count):
                optimizer.state[weight]["step"] = count.cpu()


def finish(path: Path) -> None:
    """Give a written checkpoint and its description their names, the
    checkpoint last: none is there without its description, nor without what
    is kept beside it where that was written."""
    kept = [beside(path, kind) for kind in KEPT_BESIDE]
    files = [_description(path), *(file for file in kept if _unfinished(file).exists()), path]
    for file in files:
        os.replace(_unfinished(file), file)


def discard(path: Path) -> None:
    """Remove what was written of a checkpoint that is not to be finished."""
    for file in (path, _description(path), *(beside(path, kind) for kind in KEPT_BESIDE)):
        _unfinished(file).unlink(missing_ok=True)


def save(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    metadata: dict,
) -> None:
    """Write a checkpoint and give it its name: cut short, it leaves the
    checkpoint before it the latest of its run."""
    write(path, model, optimizer, step, metadata)
    try:
        finish(path)
    except BaseException:
        discard(path)
        raise


def load(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    expected_board_representation: str | None = None,
    expected_leave_out: tuple[str, ...] | None = None,
    pairings: Iterable[tuple[str, str]] | None = None,
) -> dict:
    """Load a compatible checkpoint, optionally directly onto the training
    device.  The model is set to leave out of its input what the checkpoint's
    did (`TrainerConfig.leave_out`), which ``expected_leave_out`` refuses to
    be other than it names.  It is to be told of a card what the
    checkpoint's was (`card_options`), and is left hiding what a model hides
    at play (`PolicyValueNet.play`): an update of training hides its own.
    A checkpoint folded for one pairing of decks (`folded_pairing`) loads
    only where ``pairings``, the decks of the seat it plays and of the other
    in every duel it will play, are that pairing alone."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    saved_format = payload.get("format_version")
    if saved_format not in LOADED_FORMATS:
        raise ValueError(
            f"Checkpoint format {saved_format} is not format "
            f"{' or '.join(map(str, LOADED_FORMATS))}: "
            "it was trained on another input and cannot be loaded here"
        )
    saved_metadata = payload.get("metadata", {})
    _check_pairings(path, saved_metadata, pairings)
    saved_board_representation = saved_metadata.get("board_representation")
    saved_schema = saved_metadata.get("policy_input_schema")
    saved_schema_digest = saved_metadata.get("policy_input_schema_digest")
    if saved_schema is None or saved_schema_digest is None:
        raise ValueError("Checkpoint has no policy input schema")
    if schema_digest(saved_schema) != saved_schema_digest:
        raise ValueError("Checkpoint policy input schema digest mismatch")
    saved_leave_out = left_out(saved_metadata.get("leave_out", ()))
    expected_schema = model_policy_input_schema(
        board_representation=str(saved_board_representation),
        leave_out=saved_leave_out,
        seat_view=saved_seat_view(saved_metadata),
    )
    if saved_schema != expected_schema:
        raise ValueError("Checkpoint policy input schema is incompatible with this runtime")
    if expected_leave_out is not None and saved_leave_out != left_out(expected_leave_out):
        raise ValueError(
            f"Checkpoint leaves out {', '.join(saved_leave_out) or 'nothing'} of its input, "
            f"expected {', '.join(left_out(expected_leave_out)) or 'nothing'}"
        )
    if (
        expected_board_representation is not None
        and saved_board_representation != expected_board_representation
    ):
        raise ValueError(
            f"Checkpoint board representation is {saved_board_representation!r}, "
            f"expected {expected_board_representation!r}"
        )
    saved_cards = saved_card_options(saved_metadata)
    told = {
        "reads the cards' descriptions": (
            saved_cards["card_descriptions"],
            bool(getattr(model, "reads_descriptions", False)),
        ),
        "hides identities": (
            saved_cards["hide_identities"] > 0.0,
            bool(getattr(model, "hides_identities", False)),
        ),
    }
    for what, (theirs, mine) in told.items():
        if theirs != mine:
            raise ValueError(
                f"The checkpoint's model {'' if theirs else 'never '}{what}, this one "
                f"{'does' if mine else 'does not'}: build it as the checkpoint says "
                "(`checkpoints.saved_card_options`)"
            )
    saved_widths = saved_network_widths(saved_metadata)
    if isinstance(model, PolicyValueNet) and saved_widths != network_widths(model):
        raise ValueError(
            f"The checkpoint's network is {saved_widths} wide, this one {network_widths(model)}: "
            "build it as the checkpoint says (`checkpoints.saved_network_widths`)"
        )
    if isinstance(model, PolicyValueNet):
        saved_rows = saved_card_rows(saved_metadata)
        if saved_rows != model.card_rows:
            raise ValueError(
                f"The checkpoint's network reads a card's identity as {saved_rows}, this one as "
                f"{model.card_rows}: build it as the checkpoint says (`checkpoints.saved_card_rows`)"
            )
        saved_reading = saved_answer_reading(saved_metadata)
        if saved_reading != answer_reading(model):
            raise ValueError(
                f"The checkpoint's network reads an answer as {saved_reading}, this one as "
                f"{answer_reading(model)}: build it as the checkpoint says "
                "(`checkpoints.saved_answer_reading`)"
            )
        if saved_seat_view(saved_metadata) != model.seat_view:
            raise ValueError(
                f"The checkpoint's network was trained on its seat shown "
                f"{saved_seat_view(saved_metadata)!r}, this one is shown {model.seat_view!r}: "
                "build it as the checkpoint says (`checkpoints.saved_seat_view`)"
            )
        if saved_layer_norm(saved_metadata) != model.layer_norm:
            raise ValueError(
                f"The layers of the checkpoint's network are "
                f"{'normalised' if saved_layer_norm(saved_metadata) else 'not normalised'}, this "
                f"one's {'are' if model.layer_norm else 'are not'}: build it as the checkpoint "
                "says (`checkpoints.saved_layer_norm`)"
            )
        if saved_answer_layers(saved_metadata) != model.answer_layers:
            raise ValueError(
                f"The answers of the checkpoint's network read the cards in "
                f"{saved_answer_layers(saved_metadata)} layers, this one's in "
                f"{model.answer_layers}: build it as the checkpoint says "
                "(`checkpoints.saved_answer_layers`)"
            )
        saved_codes = saved_identity_codes(payload["model"])
        if saved_codes is not None and not torch.equal(
            saved_codes, model.card_identity.codes.detach().to("cpu")
        ):
            raise ValueError(
                f"The checkpoint's network has a row for each of {len(saved_codes)} cards, this "
                f"one for {len(model.card_identity.codes)} others: build it with the checkpoint's "
                "(`checkpoints.saved_identity_codes`)"
            )
    saved_optimizer = payload.get("optimizer")
    model.load_state_dict(payload["model"])
    if hasattr(model, "leave_out"):
        model.leave_out = saved_leave_out
    if isinstance(model, PolicyValueNet):
        model.play()
    if optimizer is not None:
        if saved_optimizer is None:
            raise ValueError("Checkpoint has no optimizer state and cannot resume training")
        # A fresh optimizer, as one saved beside a checkpoint made to play (a
        # mean of checkpoints), holds its groups and nothing else: a run that
        # sets some weights apart in a group of their own begins its own.
        fresh = not saved_optimizer.get("state")
        if not (fresh and len(saved_optimizer["param_groups"]) != len(optimizer.param_groups)):
            optimizer.load_state_dict(saved_optimizer)
            counted_here(optimizer)
        rng_state = payload.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            torch.set_rng_state(rng_state["torch"].cpu())
            cuda_states = rng_state.get("cuda")
            if cuda_states is not None and torch.cuda.is_available():
                if len(cuda_states) != torch.cuda.device_count():
                    raise ValueError(
                        "Checkpoint CUDA RNG state does not match the available device count"
                    )
                torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    return payload


def load_inference_model(
    path: Path,
    *,
    device: str | torch.device = "cpu",
    pairings: Iterable[tuple[str, str]] | None = None,
) -> tuple[PolicyValueNet, dict]:
    """Construct and load the policy architecture a checkpoint describes
    (``pairings`` as for `load`)."""

    inspected = torch.load(path, map_location="cpu", weights_only=False)
    described = inspected.get("metadata", {})
    cards = saved_card_options(described)
    model = PolicyValueNet(
        **saved_network_widths(described),
        board_representation=str(described.get("board_representation")),
        leave_out=left_out(described.get("leave_out", ())),
        cards=CardTable.of_state(inspected["model"]),
        descriptions=cards["card_descriptions"],
        hide_identities=cards["hide_identities"],
        identity_codes=saved_identity_codes(inspected["model"]),
        **saved_answer_reading(described),
        seat_view=saved_seat_view(described),
        layer_norm=saved_layer_norm(described),
        answer_layers=saved_answer_layers(described),
    ).to(device)
    payload = load(path, model, map_location=device, pairings=pairings)
    model.eval()
    return model, payload
