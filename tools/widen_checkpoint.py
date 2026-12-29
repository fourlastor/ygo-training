"""A checkpoint's network made wider, or made to read more, and playing as it did:
every answer, value and lead it gives is the narrower network's, to the rounding of
its sums.

    uv run python tools/widen_checkpoint.py runs/expanded-pool/batch-seven-mean/3840.pt \\
        --embedding-dim 192 --hidden-dim 384 \\
        --output runs/expanded-pool/batch-seven-wide/3840.pt
    uv run python tools/widen_checkpoint.py RUN/checkpoints/model-03999.pt \\
        --seat-view full --output RUN/full/model-03999.pt
    uv run python tools/widen_checkpoint.py RUN/checkpoints/model-03999.pt \\
        --answer-layers 2 --output RUN/reading/model-03999.pt
    uv run python tools/widen_checkpoint.py RUN/checkpoints/model-03999.pt \\
        --seat-view sighted --output RUN/sighted/model-03999.pt

The wider network (`PolicyValueNet` at the widths named) begins as one drawn
under SEED. Each of the narrower network's units is a unit of it, its weights
from the narrower network's units the same; a unit it has more of keeps the
weights it was drawn with, from every unit. What the narrower network had no
unit to read is read by none of the units it had: a weight into one of them,
or into an output (an answer's score, a value, a lead), from a unit it has
more of is 0. So the units it had work out what they worked out, and nothing
it has more of reaches what it gives, until training moves those weights: each
has its gradient from the first update, the units it has more of reading what
the narrower network reads. A card's identity keeps its two halves
(`CardIdentityEmbedding`), each wider. The board's attention, where the network
attends (`individual-tokens`), divides its scores by the root of the wider
width: the query's weights of the units it had are made larger by the root of
the widths' ratio, and the query of a unit it has more of begins at 0.

What comes out has the narrower checkpoint's step, metadata and generators'
states, so that a run from it draws what a run from the narrower one draws,
says what it was widened from (`widened_from`), and has a fresh optimizer
beside it, as a mean of checkpoints has (`tools/mean_checkpoint.py`).

With ``--seat-view sighted`` a network shown what a pilot is is made one that
sees the hidden cards, an opponent to train and to measure against that never
plays where people do (format 24): it reads them in the arrays it had, with its
weights and its optimizer as they were.

With ``--seat-view full`` the network keeps its widths and is shown more: it was
shown what its seat keeps (``train --seat-view kept``, format 20) and is made one
shown all a player can tell (format 21). It has the parts such a network has
beside the rest (`PolicyValueNet`), drawn under SEED, and what its layers read
of them has the weight 0, as in a network begun with that view: it answers as it
did until training moves those weights. A card an effect made something else and
the card in whose words a question is asked are shown to that view alone, and
read by weights it has: there its answers may differ. Its optimizer goes on,
each weight it had with its moments and each new one with none, so that ``train
--resume`` trains it as the run it is from would have gone on.

With ``--answer-layers N`` its answers are made to read the cards themselves and each
other over N layers of attention (`PolicyValueNet.answer_layers`, format 23), those
layers drawn under SEED. What an answer reads is added to it by weights that begin at
0: it answers as it did, everywhere, until training moves them. Its optimizer goes on
as with a view.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ygo_training import checkpoints  # noqa: E402
from ygo_training.card_table import CardTable  # noqa: E402
from ygo_training.model import PolicyValueNet  # noqa: E402

# What a card's representation has after its identity (`_card_representation`):
# its kind, attribute, race and level, its set codes and its numbers.
CARD_REST = 8 + 8 + 12 + 8 + 16 + 24

# What a checkpoint says of itself that follows from what its seat is shown.
SAID_OF_A_VIEW = (
    "seat_view",
    "policy_input_schema",
    "policy_input_schema_digest",
    "model_parameter_count",
)


def identity_places(narrow: int, wide: int) -> list[int]:
    """Where each place of a narrower card identity is in a wider one: its two
    halves (`CardIdentityEmbedding`) each at the start of the wider's."""
    low, wide_low = narrow // 2, wide // 2
    return list(range(low)) + [wide_low + place for place in range(narrow - low)]


def representation_places(narrow: int, wide: int) -> list[int]:
    """Where each place of a narrower card's representation is in a wider
    one's: its identity, then what follows it."""
    return identity_places(narrow, wide) + [wide + place for place in range(CARD_REST)]


class Places:
    """Where the places of a narrower layer's input or output are in the wider
    layer's: segment by segment, each either as wide in both (`same`), or a
    run of the narrower's units at the start of the wider's (`units`), or as
    `places` names."""

    def __init__(self) -> None:
        self.narrow: list[int] = []
        self.wide_width = 0

    def same(self, width: int) -> Places:
        self.narrow += [self.wide_width + place for place in range(width)]
        self.wide_width += width
        return self

    def units(self, narrow: int, wide: int) -> Places:
        self.narrow += [self.wide_width + place for place in range(narrow)]
        self.wide_width += wide
        return self

    def places(self, places: list[int], wide: int) -> Places:
        self.narrow += [self.wide_width + place for place in places]
        self.wide_width += wide
        return self

    def index(self) -> torch.Tensor:
        return torch.tensor(self.narrow, dtype=torch.long)


def widen_linear(
    narrow_weight: torch.Tensor,
    wide_weight: torch.Tensor,
    outputs: torch.Tensor,
    inputs: torch.Tensor,
) -> None:
    """A wider linear layer's weights (``wide_weight``, as drawn) made the
    narrower one's at its units: ``outputs`` and ``inputs`` name where the
    narrower layer's outputs and inputs are. Its units' weights from what the
    narrower layer did not read become 0; the units it has more of keep theirs."""
    if wide_weight.shape[1] < int(inputs.max()) + 1 or wide_weight.shape[0] < int(outputs.max()) + 1:
        raise ValueError("A wider layer is at least as wide as the narrower one where it is placed")
    wide_weight[outputs] = 0.0
    wide_weight[outputs.unsqueeze(1), inputs.unsqueeze(0)] = narrow_weight


def gate_rows(units: torch.Tensor, wide_hidden: int) -> torch.Tensor:
    """Where each row of a narrower LSTM's weights is in a wider one's: its
    four gates' blocks, each unit at its place in the wider gate."""
    return torch.cat([gate * wide_hidden + units for gate in range(4)])


def widened(narrow: PolicyValueNet, embedding_dim: int, hidden_dim: int, seed: int) -> PolicyValueNet:
    """``narrow`` made ``embedding_dim`` and ``hidden_dim`` wide, as the module
    docstring says."""
    if embedding_dim < narrow.embedding_dim or hidden_dim < narrow.hidden_dim:
        raise ValueError("A network is widened, not narrowed")
    if checkpoints.answer_reading(narrow) != checkpoints.ANSWER_READING:
        # Its answers' and history's first layers are laid out otherwise.
        raise ValueError(
            "A network that reads an answer's members or effect as format 18 lets it is not "
            "widened here"
        )
    if narrow.board_representation == "attended-mean":
        # Its cards' block has a width of its own, and the state's first layer
        # reads it where the narrower network reads the cards' mean.
        raise ValueError("A network whose state's cards read each other first is not widened here")
    if narrow.layer_norm:
        # What a layer gives is normalised over the numbers it has: more of them read
        # otherwise.
        raise ValueError("A network whose layers are normalised is not widened here")
    if narrow.answer_layers:
        # What its answers read the cards by has a width of its own.
        raise ValueError("A network whose answers read the cards is not widened here")
    cards = None
    if narrow.reads_descriptions or narrow.hides_identities:
        cards = CardTable.of_state(narrow.state_dict())
    torch.manual_seed(seed)
    wide = PolicyValueNet(
        embedding_dim,
        hidden_dim,
        board_representation=narrow.board_representation,
        leave_out=tuple(narrow.leave_out),
        cards=cards,
        descriptions=narrow.reads_descriptions,
        hide_identities=narrow.hide_identities,
    )
    # The cards trained on, and every buffer, as the narrower network has them.
    for name, value in narrow.named_buffers():
        dict(wide.named_buffers())[name].copy_(value)
    old, new = narrow.state_dict(), wide.state_dict()
    e, wide_e = narrow.embedding_dim, embedding_dim
    h, wide_h = narrow.hidden_dim, hidden_dim
    c, wide_c = narrow.card_representation_dim, wide.card_representation_dim
    identity = torch.tensor(identity_places(e, wide_e))
    representation = torch.tensor(representation_places(e, wide_e))
    token = torch.arange(c)
    member = torch.arange(e)
    hidden = torch.arange(h)
    widths = {
        "status": narrow.placed_card_encoder[0].in_features - c - 16 - 12 - 4,
        "state_middle": narrow.state[0].in_features - c - h,
        "action_middle": narrow.action[0].in_features - c - e - 1,
        "history_rest": narrow.history.input_size - e,
    }
    done: set[str] = set()

    def linear(name: str, outputs: torch.Tensor, inputs: torch.Tensor) -> None:
        with torch.no_grad():
            widen_linear(old[f"{name}.weight"], new[f"{name}.weight"], outputs, inputs)
            done.add(f"{name}.weight")
            if f"{name}.bias" in old:
                new[f"{name}.bias"][outputs] = old[f"{name}.bias"]
                done.add(f"{name}.bias")

    with torch.no_grad():
        # A card's identity: each half's places at the start of the wider half.
        for half in ("low", "high"):
            name = f"card_identity.{half}.weight"
            new[name][:, : old[name].shape[1]] = old[name]
            done.add(name)
        # Where a card lies, and as it is: its representation and where it lies in,
        # out to the token of the card (as wide as its representation).
        placed_in = (
            Places().places(representation_places(e, wide_e), wide_c).same(16 + 12 + 4 + widths["status"])
        )
        linear("placed_card_encoder.0", token, placed_in.index())
        linear("context_encoder.0", torch.arange(48), Places().units(c, wide_c).index())
        linear("action_member_encoder.0", member, Places().units(c, wide_c).same(3).index())
        # The history's LSTM: the identity of each step's card and what follows it,
        # each gate's units at the start of the wider gate's.
        history_in = Places().places(identity_places(e, wide_e), wide_e).same(widths["history_rest"])
        rows = gate_rows(hidden, wide_h)
        for name, inputs in (
            ("history.weight_ih_l0", history_in.index()),
            ("history.weight_hh_l0", hidden),
        ):
            widen_linear(old[name], new[name], rows, inputs)
            done.add(name)
        for name in ("history.bias_ih_l0", "history.bias_hh_l0"):
            new[name][rows] = old[name]
            done.add(name)
        state_in = Places().units(c, wide_c).same(widths["state_middle"]).units(h, wide_h)
        linear("state.0", hidden, state_in.index())
        linear("state.2", hidden, hidden)
        action_in = (
            Places().units(c, wide_c).same(widths["action_middle"]).units(e, wide_e).same(1)
        )
        linear("action.0", hidden, action_in.index())
        # The board's attention: the query of the units it had larger by the root
        # of the widths' ratio, as the scores are divided by the root of the width;
        # the query of a unit it has more of 0.
        linear("board_query", hidden, hidden)
        new["board_query.weight"][hidden] *= math.sqrt(wide_h / h)
        new["board_query.weight"][h:] = 0.0
        linear("board_key", hidden, token)
        linear("board_value", hidden, token)
        linear("board_fusion", hidden, hidden)
        both = Places().units(h, wide_h).units(h, wide_h).index()
        for head in ("score", "lead"):
            linear(f"{head}.0", hidden, both)
            linear(f"{head}.2", torch.arange(1), hidden)
        linear("value.0", hidden, hidden)
        linear("value.2", torch.arange(1), hidden)
        if narrow.reads_descriptions:
            new["description.weight"][identity] = old["description.weight"]
            done.add("description.weight")
        if narrow.hides_identities:
            new["hidden_identity"][identity] = old["hidden_identity"]
            done.add("hidden_identity")
        # Every other weight is as wide in both: the narrower network's.
        buffers = {name for name, _ in narrow.named_buffers()}
        for name, value in old.items():
            if name in done or name in buffers:
                continue
            if new[name].shape != value.shape:
                raise ValueError(f"{name} is wider and the widening does not say where it goes")
            new[name].copy_(value)
    wide.load_state_dict(new)
    return wide


def seeing_all(narrow: PolicyValueNet, seed: int) -> PolicyValueNet:
    """``narrow``, shown what its seat keeps, made one shown all a player can
    tell, as the module docstring says."""
    if narrow.seat_view != "kept":
        # One shown what a pilot is has not learned from the cards its seat keeps.
        raise ValueError(
            f"A network shown what its seat keeps is made to read all a player can tell, not one "
            f"shown {narrow.seat_view!r}"
        )
    return with_more(narrow, seed, seat_view="full")


def seeing_the_cards(narrow: PolicyValueNet, seed: int) -> PolicyValueNet:
    """``narrow``, shown what a pilot is, made one that sees the hidden cards,
    which reads them in the same arrays: every weight as it is, and none new."""
    if narrow.seat_view != "shown":
        raise ValueError(
            f"A network shown what a pilot is is made to see the hidden cards, not one shown "
            f"{narrow.seat_view!r}"
        )
    return with_more(narrow, seed, seat_view="sighted")


def reading_cards(narrow: PolicyValueNet, layers: int, seed: int) -> PolicyValueNet:
    """``narrow``, its answers made to read the cards and each other over
    ``layers`` layers, as the module docstring says."""
    if narrow.answer_layers or layers < 1:
        raise ValueError(
            f"A network whose answers read the cards in {narrow.answer_layers} layers is not made "
            f"to read them in {layers}: one whose answers do not is, in one or more"
        )
    return with_more(narrow, seed, answer_layers=layers)


def with_more(narrow: PolicyValueNet, seed: int, **more: object) -> PolicyValueNet:
    """``narrow`` built with what it reads ``more``: what it has not drawn
    under ``seed``, its own weights as they are, and the columns that read
    what is new at 0."""
    cards = None
    if narrow.reads_descriptions or narrow.hides_identities:
        cards = CardTable.of_state(narrow.state_dict())
    old = narrow.state_dict()
    built = {
        "board_representation": narrow.board_representation,
        "leave_out": tuple(narrow.leave_out),
        "cards": cards,
        "descriptions": narrow.reads_descriptions,
        "hide_identities": narrow.hide_identities,
        "identity_codes": checkpoints.saved_identity_codes(old),
        "member_values": narrow.member_values,
        "effect_index": narrow.effect_index,
        "seat_view": narrow.seat_view,
        "layer_norm": narrow.layer_norm,
        "answer_layers": narrow.answer_layers,
    }
    torch.manual_seed(seed)
    wide = PolicyValueNet(narrow.embedding_dim, narrow.hidden_dim, **{**built, **more})
    new = wide.state_dict()
    if missing := set(old) - set(new):
        raise ValueError(f"The network that reads more has no {', '.join(sorted(missing))}")
    for name, value in old.items():
        new[name].copy_(with_columns(value, new[name].shape, name))
    wide.load_state_dict(new)
    return wide


def with_columns(value: torch.Tensor, shape: torch.Size, name: str) -> torch.Tensor:
    """``value`` of the network that reads less at the ``shape`` it has in the
    one that reads more: what is new are columns after its own, at 0."""
    if value.shape[:-1] != shape[:-1] or value.shape[-1:] > shape[-1:]:
        raise ValueError(
            f"{name} is {tuple(shape)}, not {tuple(value.shape)} with columns after it"
        )
    wide = value.new_zeros(shape)
    wide[..., : value.shape[-1]] = value
    return wide


def going_on(saved: dict, narrow: PolicyValueNet, wide: PolicyValueNet) -> torch.optim.Optimizer:
    """The optimizer of ``wide`` beginning where that of ``narrow`` stands
    (``saved``, its state): the moments of each weight it had, none for what is
    new."""
    groups = saved["param_groups"]
    names = [name for name, _ in narrow.named_parameters()]
    if len(groups) != 1 or len(groups[0]["params"]) != len(names):
        raise ValueError("The checkpoint's optimizer is not one of a single group of every weight")
    optimizer = torch.optim.Adam(wide.parameters())
    options = {name: value for name, value in groups[0].items() if name != "params"}
    optimizer.param_groups[0].update(options)
    now = dict(wide.named_parameters())
    for place, name in zip(groups[0]["params"], names, strict=True):
        if place in saved["state"]:
            state = saved["state"][place]
            optimizer.state[now[name]] = {
                "step": state["step"].clone(),
                "exp_avg": with_columns(state["exp_avg"], now[name].shape, name),
                "exp_avg_sq": with_columns(state["exp_avg_sq"], now[name].shape, name),
            }
    return optimizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--embedding-dim", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--seat-view", choices=["full", "sighted"])
    parser.add_argument("--answer-layers", type=int)
    parser.add_argument("--seed", type=int, default=2012)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    widths = (args.embedding_dim, args.hidden_dim)
    more = [args.seat_view is not None, args.answer_layers is not None]
    if sum([*more, widths != (None, None)]) != 1 or widths.count(None) == 1:
        parser.error("name both widths, a view or layers alone: one is changed at a time")
    # Made on the processor: the generators' states written are the narrower
    # checkpoint's, not a card's of this machine.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    narrow, payload = checkpoints.load_inference_model(args.checkpoint)
    if args.seat_view:
        seeing = {"full": seeing_all, "sighted": seeing_the_cards}[args.seat_view]
        wide = seeing(narrow, args.seed)
        # One that sees the hidden cards has the same weights, and keeps its
        # optimizer as it is, whichever it is.
        optimizer = (
            torch.optim.Adam(wide.parameters())
            if args.seat_view == "sighted"
            else going_on(payload["optimizer"], narrow, wide)
        )
    elif args.answer_layers is not None:
        wide = reading_cards(narrow, args.answer_layers, args.seed)
        optimizer = going_on(payload["optimizer"], narrow, wide)
    else:
        wide = widened(narrow, *widths, args.seed)
        optimizer = torch.optim.Adam(wide.parameters())
    # What the network is, `checkpoints.write` says of the one written.
    metadata = {
        key: value
        for key, value in payload["metadata"].items()
        if key not in ("embedding_dim", "hidden_dim", "board_attention_parameter_count")
        and not (args.seat_view and key in SAID_OF_A_VIEW)
        and not (args.answer_layers and key == "model_parameter_count")
    }
    metadata["board_attention_parameter_count"] = float(
        sum(
            parameter.numel()
            for name, parameter in wide.named_parameters()
            if name.startswith("board_")
        )
    )
    metadata["widened_from"] = {
        "path": str(args.checkpoint),
        "fingerprint": checkpoints.value_fingerprint(narrow.state_dict()),
        "embedding_dim": narrow.embedding_dim,
        "hidden_dim": narrow.hidden_dim,
        "seat_view": narrow.seat_view,
        "seed": args.seed,
    }
    checkpoints.save(args.output, wide, optimizer, int(payload["step"]), metadata)
    # The generators' states the narrower checkpoint holds, in place of this
    # process's.
    written = torch.load(args.output, map_location="cpu", weights_only=False)
    kept = ["rng_state"] if payload.get("rng_state") is not None else []
    kept += ["optimizer"] if args.seat_view == "sighted" else []
    if kept:
        written.update({name: payload[name] for name in kept})
        torch.save(written, args.output)
    print(
        f"{args.output}: {args.checkpoint} widened to {wide.embedding_dim} and {wide.hidden_dim}, "
        f"shown {wide.seat_view}, its answers' layers {wide.answer_layers}, "
        f"{sum(p.numel() for p in narrow.parameters()):,} weights to "
        f"{sum(p.numel() for p in wide.parameters()):,}"
    )


if __name__ == "__main__":
    main()
