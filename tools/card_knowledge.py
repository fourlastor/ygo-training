"""The share of a deck's card copies a network trained with: of each deck the suites play,
the copies of its Main and Extra Deck whose card, a printing read as the card it prints, lies
in a deck the network trained on (experiments/2026-12-11-from-nothing-tournament-lists.md,
reading 2, where `tools/from_nothing_report.py` shows it beside each pairing).

A network's decks are given as LABEL=SOURCE, the source a folder of staged lists (each
`tl-*.ydk` in it), a file of the pool's deck clusters (the decks of its `clusters`), or the
pool's decks by name, comma-separated. A deck the suites play is a list of a folder given in
`--lists` where it is there, the pool's deck of its name otherwise.

    uv run python tools/card_knowledge.py --suite eval_suites/from-nothing-fourteen.json \\
      --lists ~/ygo-training/tournament-lists-2011 \\
      --trained "the network=$HOME/ygo-training/tournament-lists-2011" \\
      --trained "fourteen-decks=blackwing,burn,..." \\
      --trained "batch seven=data/deck-clusters/batch-seven.json" --output known.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tournament_lists import ROOT, aliases, load_list, staged

Deck = Counter[int]


def copies(codes: Iterable[int], alias: dict[int, int]) -> Deck:
    """A deck's copies, each printing read as its card."""
    return Counter(alias.get(code, code) for code in codes)


def known(deck: Deck, cards: set[int]) -> float:
    """The share of DECK's copies whose card is in CARDS."""
    return sum(count for card, count in deck.items() if card in cards) / max(sum(deck.values()), 1)


def suite_decks(paths: Iterable[Path]) -> list[str]:
    """The decks the suites play, in the order they first name them."""
    names: list[str] = []
    for path in paths:
        for case in json.loads(Path(path).read_text(encoding="utf8"))["cases"]:
            for name in [case["learner"], *case["opponent"].split(",")]:
                if name not in names:
                    names.append(name)
    return names


def listed(folder: Path, name: str, alias: dict[int, int]) -> Deck:
    """A staged list's copies."""
    found = load_list(folder / f"{name}.ydk")
    return copies([*found["main"], *found["extra"]], alias)


def trained(source: str, pool: Callable[[str], Deck], alias: dict[int, int]) -> set[int]:
    """The cards of the decks SOURCE names: a folder of staged lists, a file of deck clusters
    or the pool's decks, comma-separated; POOL gives a deck of the pool by name."""
    path = Path(source).expanduser()
    if path.is_dir():
        decks = [listed(path, name, alias) for name in staged(path)]
    elif path.suffix == ".json":
        decks = [pool(name) for name in json.loads(path.read_text(encoding="utf8"))["clusters"]]
    else:
        decks = [pool(name) for name in source.split(",")]
    return set().union(*decks)


def knowledge(decks: dict[str, Deck], networks: dict[str, set[int]]) -> dict[str, dict[str, float]]:
    """Each deck's share of copies each network trained with."""
    return {
        name: {label: known(deck, cards) for label, cards in networks.items()}
        for name, deck in decks.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", type=Path, action="append", required=True)
    parser.add_argument("--lists", type=Path, action="append", default=[])
    parser.add_argument("--trained", action="append", required=True, metavar="LABEL=SOURCE")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from ygo_training.environment import Environment

    alias = aliases()
    environment = Environment(str(ROOT)).decks

    def pool(name: str) -> Deck:
        entry = environment[name]
        return copies([*entry["main"], *entry.get("extra", [])], alias)

    def deck(name: str) -> Deck:
        for folder in args.lists:
            if (folder.expanduser() / f"{name}.ydk").is_file():
                return listed(folder.expanduser(), name, alias)
        return pool(name)

    networks = {}
    for given in args.trained:
        label, _, source = given.partition("=")
        networks[label] = trained(source, pool, alias)
    decks = {name: deck(name) for name in suite_decks(args.suite)}
    told = {"networks": list(networks), "decks": knowledge(decks, networks)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(told, indent=2) + "\n", encoding="utf8")
    for name, shares in told["decks"].items():
        print(
            f"{name:>14}  "
            + "  ".join(f"{label} {100 * share:5.1f}%" for label, share in shares.items())
        )


if __name__ == "__main__":
    main()
