"""The revisions a run is made with.

A duel is what the pilots, the engine, the card scripts and the card database
of the ``native/ygo-policies`` checkout make of a seed: at other revisions
the same seed can be another duel.  A run records them, and is not continued
across a change of them.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

from .environment import DUEL_RULES, EXTRA_CARDS, EXTRA_DECKS, POLICIES_DIRECTORY, extra_folders


def _git(directory: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *arguments],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _checkout(directory: Path) -> dict[str, Any]:
    commit = _git(directory, "rev-parse", "HEAD")
    changes = _git(directory, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit.strip() if commit else None,
        # Nothing tracked is modified, and every submodule is at its pin.
        "clean": changes is not None and not changes.strip(),
    }


def trainer_revision(root: str | Path) -> dict[str, Any]:
    """The commit of the trainer itself, for the record."""
    return _checkout(Path(root).resolve())


def _contents(folder: Path) -> str:
    """A digest of what a folder of extra cards or decks gives the duels: its lists,
    rules, scripts and card database, by name and content."""
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix in {".cdb", ".lua", ".ydk"}:
            digest.update(f"{path.name}\0{path.stat().st_size}\0".encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def duel_revisions(root: str | Path) -> dict[str, Any]:
    """What the duels of this checkout run on.

    The pilots' commit and, as checked out below it, the engine, the card
    scripts and the card database.  Everything is ``None`` where git cannot
    say (an export without history).  Where `EXTRA_DECKS` or `EXTRA_CARDS`
    name folders outside the repository, a digest of each, in their order, as
    ``extra_decks`` and ``extra_cards``: a deck's list or rule, or a card,
    changed there is another duel too.  Where `DUEL_RULES` names other rules
    than the bench's, those, as ``duel_rules``.
    """
    policies = Path(root).resolve() / POLICIES_DIRECTORY
    if not (policies / ".git").exists():
        # Not a checkout of its own: git would answer for the trainer's.
        revisions: dict[str, Any] = {"commit": None, "clean": False}
    else:
        revisions = _checkout(policies)
        listed = _git(policies, "submodule", "status", "--recursive") or ""
        for line in listed.splitlines():
            # "<state><commit> <path> (<description>)"
            fields = line[1:].split()
            if len(fields) >= 2:
                revisions[fields[1]] = fields[0]
    for key, variable in (("extra_decks", EXTRA_DECKS), ("extra_cards", EXTRA_CARDS)):
        if folders := extra_folders(variable):
            revisions[key] = [_contents(folder) for folder in folders]
    if rules := os.environ.get(DUEL_RULES):
        revisions["duel_rules"] = rules
    return revisions
