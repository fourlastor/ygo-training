"""Rogue Duelist's deck lists, seated as lists from outside the repository.

    uv run python tools/rogue_duelist_decks.py stage CLONE FOLDER --check
    uv run python tools/rogue_duelist_decks.py trained FOLDER
    uv run python tools/rogue_duelist_decks.py indexed CLONE FOLDER

CLONE is a clone of github.com/Thronior/ygo-rogue-duelist. `stage`: its `data/decks/*.ydk`
are copied into FOLDER under neutral names, `rd-0001.ydk` on: their file names are
characters', and stay in FOLDER's `names.txt` (a line `rd-NNNN FILE` each, the copy's commit
above them), outside the repository. A list keeps its name from one copy to the next, its
content the newest; a list new to CLONE takes the next number, in the order of the files'
names; a list gone from it moves to FOLDER/gone. FOLDER is then what `YGO_EXTRA_DECKS`
names. A `names.txt` written beforehand gives lists the names they had elsewhere.

With --check, each list's Main and Extra Deck against the engine's data, told by counts
and neutral names only: cards not in the card database, cards with no script that need one,
Main Decks outside 40 to 60 cards and Extra Decks over 15, the cards that name a card, those
no card can name (outside the policies' list of the game's cards), and the cards no list of
the pool holds, which the network has never played.

`trained`: the lists of FOLDER a batch trains, one a line: every list but those that hold a
card that names a card, left out as the pool's are (agreed on 2026-11-16,
experiments/2026-11-02-expanded-pool.md), and those the engine cannot play, with a card not in
its database or one with no script that needs one (from 2026-12-10, when a list first held a
card of their game's own). `indexed`: the lists CLONE's game fields as its computer opponents
(`data/decks/index.json`), by their names in FOLDER, one a line.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "native/ygo-policies"
NAME = re.compile(r"rd-(\d{4})")
TYPE_MONSTER, TYPE_NORMAL, TYPE_EFFECT = 0x1, 0x10, 0x20


def load_list(path: Path) -> dict[str, list[int]]:
    """A `.ydk` list's Main, Extra and Side Decks."""
    sections: dict[str, list[int]] = {"main": [], "extra": [], "side": []}
    part = "main"
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("#main"):
            part = "main"
        elif line.startswith("#extra"):
            part = "extra"
        elif line.startswith("!side"):
            part = "side"
        elif line.isdigit():
            sections[part].append(int(line))
    return sections


def read_names(folder: Path) -> dict[str, str]:
    """FOLDER's names: each list's file in the clone by its neutral name."""
    path = folder / "names.txt"
    names: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and NAME.fullmatch(parts[0]):
                names[parts[0]] = parts[1]
    return names


def stage(clone: Path, folder: Path, commit: str) -> dict[str, list[str]]:
    """Copy the clone's lists into FOLDER under their neutral names; what changed, by name."""
    folder.mkdir(parents=True, exist_ok=True)
    names = read_names(folder)
    by_file = {file: name for name, file in names.items()}
    files = sorted(path.name for path in (clone / "data/decks").glob("*.ydk"))
    number = max((int(NAME.fullmatch(name).group(1)) for name in names), default=0)
    report: dict[str, list[str]] = {"new": [], "changed": [], "kept": [], "gone": []}
    for file in files:
        if file not in by_file:
            number += 1
            by_file[file] = f"rd-{number:04d}"
            names[by_file[file]] = file
        name = by_file[file]
        source, target = clone / "data/decks" / file, folder / f"{name}.ydk"
        if not target.exists():
            report["new"].append(name)
        elif target.read_bytes() != source.read_bytes():
            report["changed"].append(name)
        else:
            report["kept"].append(name)
            continue
        shutil.copyfile(source, target)
    for name, file in sorted(names.items()):
        if file not in files and (folder / f"{name}.ydk").exists():
            (folder / "gone").mkdir(exist_ok=True)
            (folder / f"{name}.ydk").rename(folder / "gone" / f"{name}.ydk")
            report["gone"].append(name)
    lines = [f"# data/decks of github.com/Thronior/ygo-rogue-duelist at {commit}"]
    lines += [f"{name} {file}" for name, file in sorted(names.items())]
    (folder / "names.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def scripted(scripts: Path) -> set[int]:
    """The cards with a script, where the engine looks: the folder, `official`, `pre-errata`."""
    codes = set()
    for directory in (scripts, scripts / "official", scripts / "pre-errata"):
        for path in directory.glob("c*.lua"):
            if path.stem[1:].isdigit():
                codes.add(int(path.stem[1:]))
    return codes


def names_a_card(scripts: Path, code: int) -> bool:
    for directory in (scripts, scripts / "official", scripts / "pre-errata"):
        path = directory / f"c{code}.lua"
        if path.exists():
            return "AnnounceCard" in path.read_text(encoding="utf-8", errors="replace")
    return False


def names_cards(folder: Path, policies: Path = POLICIES) -> dict[str, list[int]]:
    """The lists of FOLDER that hold a card that names a card, with those cards."""
    scripts = policies / "vendor/CardScripts"
    found: dict[str, list[int]] = {}
    for path in sorted(folder.glob("rd-*.ydk")):
        listed = load_list(path)
        codes = sorted(
            code for code in set(listed["main"] + listed["extra"]) if names_a_card(scripts, code)
        )
        if codes:
            found[path.stem] = codes
    return found


def card_kinds(policies: Path = POLICIES) -> dict[int, int]:
    """Each card of the engine's database, by its code: its type."""
    database = sqlite3.connect(f"file:{policies / 'vendor/BabelCdb/cards.cdb'}?mode=ro", uri=True)
    try:
        return dict(database.execute("SELECT id, type FROM datas"))
    finally:
        database.close()


def needs_script(kind: int) -> bool:
    """Every card but a Normal Monster needs a script to be played."""
    return not (kind & TYPE_MONSTER and kind & TYPE_NORMAL and not kind & TYPE_EFFECT)


def unplayable(folder: Path, policies: Path = POLICIES) -> dict[str, list[int]]:
    """The lists of FOLDER the engine cannot play, with the cards why: a card not in its
    database, or one with no script that needs one."""
    kinds = card_kinds(policies)
    scripts = scripted(policies / "vendor/CardScripts")
    found: dict[str, list[int]] = {}
    for path in sorted(folder.glob("rd-*.ydk")):
        listed = load_list(path)
        codes = sorted(
            code
            for code in set(listed["main"] + listed["extra"])
            if code not in kinds or (code not in scripts and needs_script(kinds[code]))
        )
        if codes:
            found[path.stem] = codes
    return found


def playable(folder: Path, policies: Path = POLICIES) -> list[str]:
    """The lists of FOLDER the engine can play: every one but those with a card not in its
    database or one with no script that needs one."""
    left = unplayable(folder, policies)
    return [path.stem for path in sorted(folder.glob("rd-*.ydk")) if path.stem not in left]


def trained(folder: Path, policies: Path = POLICIES) -> list[str]:
    """The lists of FOLDER a batch trains: every one but those that name a card and those the
    engine cannot play."""
    left = names_cards(folder, policies) | unplayable(folder, policies)
    return [path.stem for path in sorted(folder.glob("rd-*.ydk")) if path.stem not in left]


def indexed(clone: Path, folder: Path) -> list[str]:
    """The lists CLONE's game fields as its computer opponents, by their names in FOLDER."""
    index = json.loads((clone / "data/decks/index.json").read_text(encoding="utf-8"))
    if not isinstance(index, dict) or not all(isinstance(file, str) for file in index.values()):
        raise SystemExit("data/decks/index.json is not a list of opponents' decks by file")
    by_file = {file: name for name, file in read_names(folder).items()}
    found = set()
    for file in index.values():
        name = by_file.get(f"{file}.ydk")
        # The file's name is a character's: it is not told.
        if name is None or not (folder / f"{name}.ydk").is_file():
            raise SystemExit(f"A list the index names is not staged in {folder}")
        found.add(name)
    return sorted(found)


def check(
    folder: Path, policies: Path = POLICIES, pool: list[Path] | None = None
) -> dict[str, Any]:
    """The lists of FOLDER against the engine's data and the pool's lists."""
    kinds = card_kinds(policies)
    scripts_folder = policies / "vendor/CardScripts"
    scripts = scripted(scripts_folder)
    nameable = set()
    for line in (policies / "data/wc2011.lflist.conf").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0].isdigit():
            nameable.add(int(parts[0]))
    known: set[int] = set()
    for directory in (
        pool
        if pool is not None
        else [policies / "decks", ROOT / "data/decks", ROOT / "data/decks/games"]
    ):
        for path in directory.glob("*.ydk"):
            listed = load_list(path)
            known.update(listed["main"] + listed["extra"])
    copies: Counter[int] = Counter()
    found: dict[str, list[Any]] = {
        "not in the database": [],
        "no script": [],
        "main deck size": [],
        "extra deck size": [],
        "names a card": [],
    }
    lists = sorted(folder.glob("rd-*.ydk"))
    for path in lists:
        listed = load_list(path)
        played = listed["main"] + listed["extra"]
        if not 40 <= len(listed["main"]) <= 60:
            found["main deck size"].append((path.stem, len(listed["main"])))
        if len(listed["extra"]) > 15:
            found["extra deck size"].append((path.stem, len(listed["extra"])))
        copies.update(played)
        for code in sorted(set(played)):
            kind = kinds.get(code)
            if kind is None:
                found["not in the database"].append((path.stem, code))
                continue
            if code not in scripts and needs_script(kind):
                found["no script"].append((path.stem, code))
            if code in scripts and names_a_card(scripts_folder, code):
                found["names a card"].append((path.stem, code))
    new = [code for code in copies if code not in known]
    unnameable = [code for code in copies if code in kinds and code not in nameable]
    return {
        "lists": len(lists),
        "cards": len(copies),
        "copies": sum(copies.values()),
        "new cards": len(new),
        "new copies": sum(copies[code] for code in new),
        "not nameable cards": len(unnameable),
        "not nameable copies": sum(copies[code] for code in unnameable),
        **found,
    }


def shown(report: dict[str, list[str]], checked: dict[str, Any] | None) -> str:
    lines = [
        f"{kind}: {len(names)} {' '.join(names[:20])}".rstrip() for kind, names in report.items()
    ]
    if checked is not None:
        lines.append(
            f"{checked['lists']} lists, {checked['cards']} cards ({checked['copies']} copies); "
            f"new to the network {checked['new cards']} ({checked['new copies']} copies); "
            f"no card can name {checked['not nameable cards']} ({checked['not nameable copies']} copies)"
        )
        for kind in (
            "not in the database",
            "no script",
            "main deck size",
            "extra deck size",
            "names a card",
        ):
            lines.append(f"{kind}: {len(checked[kind])} {checked[kind][:20]}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    staging.add_argument("clone", type=Path)
    staging.add_argument("folder", type=Path)
    staging.add_argument("--check", action="store_true")
    training = commands.add_parser("trained")
    training.add_argument("folder", type=Path)
    playing = commands.add_parser("playable")
    playing.add_argument("folder", type=Path)
    fielded = commands.add_parser("indexed")
    fielded.add_argument("clone", type=Path)
    fielded.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "trained":
        print("\n".join(trained(args.folder)))
        return
    if args.command == "playable":
        print("\n".join(playable(args.folder)))
        return
    if args.command == "indexed":
        print("\n".join(indexed(args.clone, args.folder)))
        return
    commit = subprocess.run(
        ["git", "-C", str(args.clone), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    report = stage(args.clone, args.folder, commit)
    print(f"{args.folder}: data/decks at {commit[:7]}")
    print(shown(report, check(args.folder) if args.check else None))


if __name__ == "__main__":
    main()
