"""The duels of a champion of one list that meets few lists, one for each kind of deck
(experiments/2026-12-27-does-repetition-mend-mistakes.md).

    .venv/bin/python tools/narrow_pairings.py data/deck-clusters/tournament-lists-2011.json \\
        tl-00156 --lists ~/ygo-training/tournament-lists-2011 --output W.json

LIST in one seat of every duel and in the other, each alike, one list of every kind of LEAST lists
or more: the one that shares the most of its Main Deck with the others of its kind, a kind's middle,
and LIST itself for its own kind. Written as `train --self-play-weights` reads them; the lists met
are printed by commas, as `tools/network_search.py play --against` reads them.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main_deck(path: Path) -> Counter[str]:
    """How many copies of each card, by its code, a .ydk's Main Deck holds."""
    cards: Counter[str] = Counter()
    at = ""
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if line[:1] in ("#", "!"):
            at = line
        elif line and at == "#main":
            cards[line] += 1
    return cards


def middle(decks: dict[str, Counter[str]]) -> str:
    """The deck that shares the most cards with all the others; of those alike, the first."""
    return max(
        sorted(decks),
        key=lambda name: sum((decks[name] & deck).total() for deck in decks.values()),
    )


def met(kinds: dict[str, int], own: str, decks: dict[str, Counter[str]], least: int) -> list[str]:
    """One list of every kind of LEAST lists or more, OWN for its own kind."""
    of: dict[int, list[str]] = defaultdict(list)
    for name, kind in kinds.items():
        of[kind].append(name)
    return [
        own if kind == kinds[own] else middle({name: decks[name] for name in names})
        for kind, names in sorted(of.items())
        if len(names) >= least or kind == kinds[own]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kinds", type=Path)
    parser.add_argument("list")
    parser.add_argument("--lists", type=Path, required=True)
    parser.add_argument("--least", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kinds = json.loads(args.kinds.read_text(encoding="utf8"))["clusters"]
    decks = {name: main_deck(args.lists / f"{name}.ydk") for name in kinds}
    others = met(kinds, args.list, decks, args.least)
    weights = {f"{args.list}>{other}": 1.0 for other in others}
    args.output.write_text(json.dumps(weights, indent=1) + "\n", encoding="utf8")
    print(",".join(others))


if __name__ == "__main__":
    main()
