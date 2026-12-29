"""The Hugging Face repository `fourlastor/ygo-models`, laid out from a copy
of the runs of the machine that trained them.

    uv run python tools/hf_models.py paths > wanted.txt
    rsync -a --ignore-missing-args --files-from=wanted.txt HOST:CHECKOUT/ MIRROR/
    rsync -a --prune-empty-dirs \\
        --include='*-clusters-mean/' --include='*-clusters-mean/960.pt' \\
        --include='*-clusters/' --include='*-clusters/run.json' --exclude='*' \\
        HOST:CHECKOUT/runs/cluster-champions/ MIRROR/runs/cluster-champions/
    uv run python tools/hf_models.py stage MIRROR OUT
    hf upload fourlastor/ygo-models OUT .

OUT holds:

- `README.md`: the model card, `docs/ygo-models-card.md`.
- `genN/DECK/`: generation N's champion of a deck, `DECK.pt`; the deck it
  plays, `DECK.ydk`; the settings of its run, `run.json`.
- `genN/students/`: networks of every deck, `NAME.pt`, beside the settings of
  their runs, `NAME.run.json`.

A gen 1 champion is the last checkpoint of its run
(`experiments/commands/champion-recordings.list`); a gen 2 champion the mean
of its run's last checkpoints at 960 updates. The networks are hard links to
the copy's files, each first loaded to see that it is a whole checkpoint.

A run's settings name files where they lay on the machine that trained it.
Each such path is written from the first of the checkout's own folders it
holds (`runs/...`), so that no machine's home is published: an absolute path
that holds none of them stops the stage, as does a text file of OUT that
names a home folder or this machine's login.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "docs/ygo-models-card.md"
GEN1_CHAMPIONS = ROOT / "experiments/commands/champion-recordings.list"
GEN2_CHAMPIONS = "runs/cluster-champions"
GAME_DECKS = ROOT / "data/decks/games"
# The policies' decks, a file each named by the deck's title: their README's
# table gives each deck's id and title.
POLICIES = ROOT / "native/ygo-policies"
DECK_ROW = re.compile(r"^\| `([a-z0-9-]+)` \| ([^|]+?) \|")
# Each generation's students: a name, the network and the settings of its run.
STUDENTS = {
    "gen1": {
        "seventy-one-champions": (
            "runs/seventy-one-champions/ppo-mean/21900.pt",
            "runs/seventy-one-champions/ppo/run.json",
        ),
        "batch-seven": (
            "runs/expanded-pool/batch-seven-mean/3840.pt",
            "runs/expanded-pool/batch-seven/run.json",
        ),
    },
    "gen2": {
        "128-7m": (
            "runs/many-teachers-128/standard/student-mean/4096.pt",
            "runs/many-teachers-128/standard/student/run.json",
        ),
        "128-16m": (
            "runs/many-teachers-128/wide/student-mean/4096.pt",
            "runs/many-teachers-128/wide/student/run.json",
        ),
        "256-16m": (
            "runs/gen2-students-256/16m/student-mean/4096.pt",
            "runs/gen2-students-256/16m/student/run.json",
        ),
        "256-16m-record": (
            "runs/gen2-students-256-record/16m/student-mean/4096.pt",
            "runs/gen2-students-256-record/16m/student/run.json",
        ),
        "256-37m-record": (
            "runs/gen2-students-256-record/37m/student-mean/4096.pt",
            "runs/gen2-students-256-record/37m/student/run.json",
        ),
        "256-95m-record": (
            "runs/gen2-students-256-record/95m/student-mean/4096.pt",
            "runs/gen2-students-256-record/95m/student/run.json",
        ),
        # Gen 2's network (experiments/2026-11-17-champions-distilled.md, 2026-12-12).
        "512-37m": (
            "runs/gen2-students-512/37m/student-mean/8192.pt",
            "runs/gen2-students-512/37m/student/run.json",
        ),
    },
}
# The checkout's own folders: a path in a run's settings is written from the
# first of them it holds.
FOLDERS = {
    "analysis",
    "crates",
    "data",
    "eval_suites",
    "experiments",
    "native",
    "runs",
    "tools",
    "ygo_training",
}
TEXT = {".json", ".md", ".ydk"}


def gen1_champions() -> list[tuple[str, str]]:
    """Each gen 1 deck and its champion's checkpoint."""
    lines = GEN1_CHAMPIONS.read_text().splitlines()
    return [tuple(line.split()) for line in lines if line.strip() and not line.startswith("#")]


def paths() -> list[str]:
    """The files to copy beside gen 2's champions, from the checkout."""
    wanted = []
    for _, checkpoint in gen1_champions():
        wanted += [checkpoint, str(Path(checkpoint).parents[1] / "run.json")]
    for students in STUDENTS.values():
        for network, settings in students.values():
            wanted += [network, settings]
    return wanted


def deck_list(deck: str) -> Path:
    if (GAME_DECKS / f"{deck}.ydk").exists():
        return GAME_DECKS / f"{deck}.ydk"
    for line in (POLICIES / "README.md").read_text().splitlines():
        row = DECK_ROW.match(line)
        if row and row.group(1) == deck and (POLICIES / "decks" / f"{row.group(2)}.ydk").exists():
            return POLICIES / "decks" / f"{row.group(2)}.ydk"
    raise SystemExit(f"No list of {deck} in {GAME_DECKS} or the policies' decks")


def relative(value: Any, source: Path) -> Any:
    """The settings with every absolute path written from the checkout's own
    folders."""
    if isinstance(value, dict):
        return {key: relative(inner, source) for key, inner in value.items()}
    if isinstance(value, list):
        return [relative(inner, source) for inner in value]
    if isinstance(value, str) and value.startswith("/"):
        parts = Path(value).parts
        for index, part in enumerate(parts):
            if part in FOLDERS:
                return "/".join(parts[index:])
        raise SystemExit(f"{source}: {value} is in none of the checkout's folders")
    return value


def network(source: Path) -> int:
    """The checkpoint's format, once it is seen to load whole."""
    loaded = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if "model" not in loaded:
        raise SystemExit(f"{source} holds no network")
    if loaded.get("metadata", {}).get("seat_view") == "sighted":
        raise SystemExit(
            f"{source} sees the hidden cards: it is for training and its measures alone"
        )
    return int(loaded.get("format_version", 0))


def linked(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.samefile(source):
            return
        target.unlink()
    os.link(source, target)


def written(text: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.read_text() != text:
        target.write_text(text)


def stage(mirror: Path, out: Path) -> None:
    # (folder in OUT, name, network, settings, deck list or None)
    planned = [
        (
            f"gen1/{deck}",
            deck,
            mirror / checkpoint,
            mirror / Path(checkpoint).parents[1] / "run.json",
            deck_list(deck),
        )
        for deck, checkpoint in gen1_champions()
    ]
    for mean in sorted((mirror / GEN2_CHAMPIONS).glob("*-clusters-mean/960.pt")):
        deck = mean.parent.name.removesuffix("-clusters-mean")
        run = mirror / GEN2_CHAMPIONS / f"{deck}-clusters/run.json"
        planned.append((f"gen2/{deck}", deck, mean, run, deck_list(deck)))
    for generation, students in STUDENTS.items():
        for name, (checkpoint, settings) in students.items():
            if not (mirror / checkpoint).exists():
                print(f"{generation} student {name}: not in the copy, left out")
                continue
            planned.append(
                (f"{generation}/students", name, mirror / checkpoint, mirror / settings, None)
            )

    formats: dict[int, int] = {}
    kept = {out / "README.md"}
    for folder, name, checkpoint, settings, deck in planned:
        version = network(checkpoint)
        formats[version] = formats.get(version, 0) + 1
        target = out / folder
        linked(checkpoint, target / f"{name}.pt")
        about = relative(json.loads(settings.read_text()), settings)
        settings_name = "run.json" if deck else f"{name}.run.json"
        written(json.dumps(about, indent=2) + "\n", target / settings_name)
        kept |= {target / f"{name}.pt", target / settings_name}
        if deck:
            written(deck.read_text(), target / f"{name}.ydk")
            kept.add(target / f"{name}.ydk")
    written(CARD.read_text(), out / "README.md")

    login = getpass.getuser()
    for path in sorted(out.rglob("*")):
        if ".cache" in path.relative_to(out).parts or not path.is_file():
            continue
        if path not in kept:
            print(f"not staged by this run, left in place: {path.relative_to(out)}")
        if path.suffix in TEXT:
            text = path.read_text()
            for marker in ("/home/", "/Users/", login):
                if marker in text:
                    raise SystemExit(f"{path} names {marker!r}")

    for generation in sorted({folder.split("/")[0] for folder, *_ in planned}):
        decks = sum(
            1
            for folder, *_ in planned
            if folder.startswith(f"{generation}/") and "/students" not in folder
        )
        students = sum(1 for folder, *_ in planned if folder == f"{generation}/students")
        print(f"{generation}: {decks} champions, {students} students")
    size = sum(
        path.stat().st_size
        for path in out.rglob("*")
        if path.is_file() and ".cache" not in path.parts
    )
    print(f"checkpoint formats: {formats}; {size / 1e9:.1f} GB in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("paths", help="the files to copy beside gen 2's champions")
    staging = commands.add_parser("stage", help="lay out the repository from the copy")
    staging.add_argument("mirror", type=Path)
    staging.add_argument("out", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "paths":
        print("\n".join(paths()))
    else:
        stage(arguments.mirror, arguments.out)


if __name__ == "__main__":
    sys.exit(main())
