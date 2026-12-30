"""The Hugging Face repository `fourlastor/ygo-model-releases`: the networks of
this repository's releases on GitHub, laid out where a page or a program
fetches them directly. Hugging Face answers a page of another site; GitHub
does not, so a page reading the releases' own files needs a proxy.

    uv run python tools/hf_releases.py publish

stages every release's networks in `release/hf/`, uploads them in one
commit with `hf` (signed in) and holds the repository to the releases.
`publish RELEASE ...` does it for the releases named, and for the list of
every release's networks; `tools/model_release.py --publish` runs it for
the release it made. In steps:

    uv run python tools/hf_releases.py stage release/hf [RELEASE ...]
    hf upload fourlastor/ygo-model-releases release/hf . \\
        --include 'RELEASE/*' --include releases.json --include README.md
    uv run python tools/hf_releases.py check

The repository holds:

- `README.md`: its card, `docs/ygo-model-releases-card.md`.
- The networks of `models/hub-only.json`, which have no release on GitHub:
  laid out as a release's, from `release/RELEASE/`, by the checksums that
  file holds, and listed after every release's: a page that offers the list
  begins with a release.
- `releases.json`: every network of every release, newest release first,
  in the order GitHub's API gives the releases and their files: the release
  (its tag is `model/RELEASE`), its title, when it was published, its page,
  the network, the SHA-256 of its weights and what its seat is shown
  (`seat_view`, as `NETWORK.json` tells it: `shown`, or `full` for a network
  that reads all a player can tell of the duel). Of the releases it is the
  list Beat Claudi-oh's Worker makes, entry for entry.
- `RELEASE/NETWORK.safetensors`, `RELEASE/NETWORK.json` and
  `RELEASE/NETWORK.outputs.json`: a network's files for a project that seats
  it without PyTorch (`tools/model_release.py`), as its release holds them.
  `NETWORK.pt`, for this repository's tools, stays on GitHub.

Every checksum is GitHub's: the digest its API gives of each file of a
release, else the one the release's SHA256SUMS names. A file is staged from
`release/RELEASE/` when one there has that checksum, else downloaded from
the release, and checked either way. `check` holds the repository on Hugging
Face to the releases: each of their files there with GitHub's checksum,
nothing else but its card and `.gitattributes`, and its `releases.json` the
list the releases make now.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "docs/ygo-model-releases-card.md"
HUB_ONLY = ROOT / "models/hub-only.json"
HUB = "fourlastor/ygo-model-releases"
STAGED = ROOT / "release/hf"
# A release's and a network's name, as the Worker takes them.
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
WEIGHTS = re.compile(r"([a-z0-9._-]+)\.safetensors")
# A network's files in the repository, by what follows its name.
SUFFIXES = (".safetensors", ".json", ".outputs.json")
# The repository's own files, which are no release's.
OWN = {"README.md", "releases.json", ".gitattributes"}

Releases = list[dict[str, Any]]
Entries = list[dict[str, Any]]
# A file's path in the repository, RELEASE/FILE, and its SHA-256.
Files = dict[str, str]


def origin() -> str:
    """OWNER/NAME of this checkout's repository on GitHub."""
    url = subprocess.run(
        ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    found = re.search(r"github\.com[:/](.+?)(\.git)?$", url)
    if found is None:
        raise SystemExit(f"origin is no repository of GitHub: {url}")
    return found.group(1)


def github_releases(repository: str) -> Releases:
    """The releases as GitHub's API gives them, newest first."""
    found = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", f"repos/{repository}/releases?per_page=100"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [release for page in json.loads(found.stdout) for release in page]


def sums_of(repository: str) -> Callable[[str], dict[str, str]]:
    """A release's SHA256SUMS, file by file."""

    def sums(release: str) -> dict[str, str]:
        found = subprocess.run(
            ["gh", "release", "download", f"model/{release}", "--repo", repository]
            + ["--pattern", "SHA256SUMS", "--output", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        rows = (
            re.fullmatch(r"([0-9a-f]{64})\s+\*?(\S+)", line.strip())
            for line in found.stdout.splitlines()
        )
        return {row.group(2): row.group(1) for row in rows if row}

    return sums


def listed(releases: Releases, sums: Callable[[str], dict[str, str]]) -> tuple[Entries, Files]:
    """The networks of the releases as the Worker lists them, and the files
    of each by their paths in the repository, with their checksums. Drafts
    and tags other than `model/NAME` are no releases of a network; a network
    of no checksum is left out, as the Worker leaves it."""
    entries: Entries = []
    files: Files = {}
    for release in releases:
        tag = release["tag_name"]
        name = tag.removeprefix("model/")
        if release.get("draft") or not tag.startswith("model/") or not NAME.fullmatch(name):
            continue
        about = {
            "release": name,
            "title": release.get("name") or name,
            "published": release.get("published_at"),
            "url": release["html_url"],
        }
        digests: dict[str, str | None] = {}
        for asset in release["assets"]:
            digest = asset.get("digest") or ""
            digests[asset["name"]] = (
                digest.removeprefix("sha256:") if digest.startswith("sha256:") else None
            )
        if None in digests.values():
            told = sums(name)
            digests = {file: digest or told.get(file) for file, digest in digests.items()}
        for asset in release["assets"]:
            weights = WEIGHTS.fullmatch(asset["name"])
            if (
                weights is None
                or not NAME.fullmatch(weights.group(1))
                or not digests[asset["name"]]
            ):
                continue
            network = weights.group(1)
            entries.append({**about, "network": network, "sha256": digests[asset["name"]]})
            for suffix in SUFFIXES:
                digest = digests.get(f"{network}{suffix}")
                if digest:
                    files[f"{name}/{network}{suffix}"] = digest
    return entries, files


def with_hub_only(entries: Entries, files: Files, path: Path = HUB_ONLY) -> tuple[Entries, Files]:
    """The releases' networks and files with those of `path`, which Hugging
    Face alone holds: each an entry as the list has it, `sha256` for `files`,
    the checksum of each of its files by what follows its name. They come
    after the releases', in their order there."""
    entries, files = list(entries), dict(files)
    released = {entry["release"] for entry in entries}
    for told in json.loads(path.read_text(encoding="utf8")) if path.is_file() else []:
        entry = {name: value for name, value in told.items() if name != "files"}
        release, network = entry["release"], entry["network"]
        if release in released:
            raise SystemExit(f"{release} is a release on GitHub and in {path.name}")
        if not (NAME.fullmatch(release) and NAME.fullmatch(network)):
            raise SystemExit(f"{path.name} names {release}/{network}")
        entry["sha256"] = told["files"][".safetensors"]
        entries.append(entry)
        for suffix in SUFFIXES:
            files[f"{release}/{network}{suffix}"] = told["files"][suffix]
    return entries, files


def digest_of(path: Path) -> str:
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha256.update(block)
    return sha256.hexdigest()


def fetched_from(repository: str) -> Callable[[str, str, Path], None]:
    """Download a file of a release into a folder."""

    def fetch(release: str, file: str, folder: Path) -> None:
        subprocess.run(
            ["gh", "release", "download", f"model/{release}", "--repo", repository]
            + ["--pattern", file, "--dir", str(folder), "--clobber"],
            check=True,
        )

    return fetch


def lay(
    path: str,
    digest: str,
    target: Path,
    sources: dict[str, Path],
    fetch: Callable[[str, str, Path], None],
) -> None:
    """Put a file of a release at `target`: what is there already or in the
    release's folder here where it has the checksum, else downloaded."""
    release, file = path.split("/", 1)
    if target.is_file() and digest_of(target) == digest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    local = sources.get(release, ROOT / "release" / release) / file
    if local.is_file() and digest_of(local) == digest:
        shutil.copyfile(local, target)
    else:
        with tempfile.TemporaryDirectory() as folder:
            fetch(release, file, Path(folder))
            shutil.move(Path(folder) / file, target)
    if digest_of(target) != digest:
        target.unlink()
        raise SystemExit(f"{path} is not its release's: its checksum is not GitHub's")


def with_views(
    entries: Entries,
    files: Files,
    out: Path,
    sources: dict[str, Path],
    fetch: Callable[[str, str, Path], None],
) -> Entries:
    """The entries with what each network's seat is shown (`seat_view`), from
    its `NETWORK.json`, laid out in `out`. One that says nothing of it was
    exported before a network could be shown more. A network without that file
    is left as it is: nobody could say how to seat it."""
    told: Entries = []
    for entry in entries:
        path = f"{entry['release']}/{entry['network']}.json"
        if path in files:
            lay(path, files[path], out / path, sources, fetch)
            about = json.loads((out / path).read_text(encoding="utf8"))
            view = about.get("checkpoint", {}).get("seat_view", "shown")
            entry = {**entry, "seat_view": view}
        told.append(entry)
    return told


def stage(
    out: Path,
    entries: Entries,
    files: Files,
    wanted: set[str] | None,
    sources: dict[str, Path],
    fetch: Callable[[str, str, Path], None],
) -> list[str]:
    """Lay out the repository in `out`: the files of the releases wanted
    (of every one when None), each checked against its checksum, beside the
    list of every release's networks and the card. Say which paths were laid
    out."""
    known = {path.split("/", 1)[0] for path in files}
    if wanted is not None and wanted - known:
        raise SystemExit(f"No networks released in {', '.join(sorted(wanted - known))}")
    laid: list[str] = []
    for path, digest in files.items():
        if wanted is not None and path.split("/", 1)[0] not in wanted:
            continue
        lay(path, digest, out / path, sources, fetch)
        laid.append(path)
    (out / "releases.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf8")
    shutil.copyfile(CARD, out / "README.md")
    laid += ["releases.json", "README.md"]
    login = getpass.getuser()
    for path in laid:
        if path.endswith((".json", ".md")):
            text = (out / path).read_text(encoding="utf8")
            for marker in ("/home/", "/Users/", login):
                if marker in text:
                    raise SystemExit(f"{out / path} names {marker!r}")
    return laid


def upload(out: Path, laid: list[str], message: str) -> None:
    """Upload the paths laid out in `out`, in one commit."""
    included = [argument for path in laid for argument in ("--include", path)]
    subprocess.run(
        ["hf", "upload", HUB, str(out), ".", "--repo-type", "model", *included]
        + ["--commit-message", message],
        check=True,
    )


def tree() -> list[dict[str, Any]]:
    """The repository's files, as Hugging Face's API gives them."""
    url: str | None = f"https://huggingface.co/api/models/{HUB}/tree/main?recursive=true"
    found: list[dict[str, Any]] = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as answer:
            found += json.load(answer)
            following = re.search(r'<([^>]+)>;\s*rel="next"', answer.headers.get("Link") or "")
        url = following.group(1) if following else None
    return [entry for entry in found if entry.get("type") == "file"]


def resolved(path: str) -> bytes:
    """A file of the repository, as a page fetches it."""
    with urllib.request.urlopen(
        f"https://huggingface.co/{HUB}/resolve/main/{path}", timeout=60
    ) as answer:
        return answer.read()


def check(
    entries: Entries,
    files: Files,
    listing: Callable[[], list[dict[str, Any]]] = tree,
    read: Callable[[str], bytes] = resolved,
) -> list[str]:
    """How the repository on Hugging Face differs from the releases: nothing
    when each of their files is there with its checksum (the SHA-256 Hugging
    Face keeps of a large file, else the file's), nothing else is but its own
    files, and its list and card are the releases' and this repository's."""
    there = {entry["path"]: entry for entry in listing()}
    wrong: list[str] = []
    for path, digest in files.items():
        entry = there.get(path)
        if entry is None:
            wrong.append(f"missing: {path}")
            continue
        large = entry.get("lfs")
        held = large["oid"] if large else hashlib.sha256(read(path)).hexdigest()
        if held != digest:
            wrong.append(f"not its release's: {path}")
    wrong += [f"of no release: {path}" for path in sorted(set(there) - set(files) - OWN)]
    if "releases.json" not in there or json.loads(read("releases.json")) != entries:
        wrong.append("releases.json is not the list of the releases")
    if "README.md" not in there or read("README.md") != CARD.read_bytes():
        wrong.append(f"README.md is not {CARD.relative_to(ROOT)}")
    return wrong


def checked(entries: Entries, files: Files) -> None:
    wrong = check(entries, files)
    for line in wrong:
        print(line)
    if wrong:
        raise SystemExit(f"{HUB} is not the releases' ({len(wrong)} differences)")
    print(
        f"{HUB}: {len(entries)} networks of {len({e['release'] for e in entries})} releases, each as its release holds it"
    )


def everything(
    repository: str, sources: dict[str, Path], out: Path = STAGED
) -> tuple[Entries, Files]:
    """The list of every network and the files of each, as they should be there."""
    entries, files = with_hub_only(*listed(github_releases(repository), sums_of(repository)))
    return with_views(entries, files, out, sources, fetched_from(repository)), files


def publish(
    wanted: set[str] | None = None,
    sources: dict[str, Path] | None = None,
    repository: str | None = None,
) -> None:
    """Stage the releases wanted (every one when None), upload them and the
    list of every release's networks, and hold the repository to the
    releases."""
    repository = repository or origin()
    entries, files = everything(repository, sources or {})
    laid = stage(STAGED, entries, files, wanted, sources or {}, fetched_from(repository))
    told = ", ".join(sorted(wanted)) if wanted else "every release"
    upload(STAGED, laid, f"The networks of {told}, with their checksums")
    checked(entries, files)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage", help="lay out the repository's files")
    staging.add_argument("out", type=Path)
    staging.add_argument(
        "releases", nargs="*", help="these releases' networks (every one's unless said)"
    )
    commands.add_parser("check", help="hold the repository on Hugging Face to the releases")
    publishing = commands.add_parser("publish", help="stage, upload and check")
    publishing.add_argument(
        "releases", nargs="*", help="these releases' networks (every one's unless said)"
    )
    arguments = parser.parse_args()
    wanted = set(getattr(arguments, "releases", None) or []) or None
    if arguments.command == "publish":
        publish(wanted)
        return
    repository = origin()
    entries, files = everything(repository, {})
    if arguments.command == "check":
        checked(entries, files)
        return
    laid = stage(arguments.out, entries, files, wanted, {}, fetched_from(repository))
    size = sum((arguments.out / path).stat().st_size for path in laid)
    print(f"{len(laid)} files, {size / 1e9:.2f} GB, in {arguments.out}")


if __name__ == "__main__":
    sys.exit(main())
