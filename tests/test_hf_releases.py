"""`tools/hf_releases.py`: the releases' networks on Hugging Face."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SPEC = importlib.util.spec_from_file_location("hf_releases", ROOT / "tools/hf_releases.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


CONTENT = {
    "new/new.safetensors": b"weights of new",
    "new/new.json": b'{"reads": "new"}',
    "new/new.outputs.json": b'{"answers": "new"}',
    "old/one.safetensors": b"weights of one",
    "old/one.json": b'{"reads": "one"}',
}


def asset(name: str, content: bytes | None) -> dict:
    return {"name": name, "digest": None if content is None else f"sha256:{sha(content)}"}


def released() -> list[dict]:
    """Two releases as GitHub's API gives them, newest first, beside a draft
    and a tag of no network: the older one's files without digests."""
    return [
        {
            "tag_name": "model/new",
            "name": "new: the newest network",
            "published_at": "2026-12-09T22:02:49Z",
            "html_url": "https://github.com/owner/repo/releases/tag/model/new",
            "draft": False,
            "assets": [
                asset("new.json", CONTENT["new/new.json"]),
                asset("new.outputs.json", CONTENT["new/new.outputs.json"]),
                asset("new.pt", b"for the tools"),
                asset("new.safetensors", CONTENT["new/new.safetensors"]),
                asset("SHA256SUMS", b"sums"),
            ],
        },
        {
            "tag_name": "model/drafted",
            "name": "drafted",
            "published_at": None,
            "html_url": "https://github.com/owner/repo/releases/tag/untagged-1",
            "draft": True,
            "assets": [asset("drafted.safetensors", b"unpublished")],
        },
        {
            "tag_name": "v1.0",
            "name": "",
            "published_at": "2026-10-01T00:00:00Z",
            "html_url": "https://github.com/owner/repo/releases/tag/v1.0",
            "draft": False,
            "assets": [asset("other.safetensors", b"no network's")],
        },
        {
            "tag_name": "model/old",
            "name": "",
            "published_at": "2026-10-24T12:03:18Z",
            "html_url": "https://github.com/owner/repo/releases/tag/model/old",
            "draft": False,
            "assets": [asset("one.json", None), asset("one.safetensors", None)],
        },
    ]


def sums(release: str) -> dict[str, str]:
    assert release == "old", "only a release of files without digests is asked for its sums"
    return {
        "one.safetensors": sha(CONTENT["old/one.safetensors"]),
        "one.json": sha(CONTENT["old/one.json"]),
    }


def test_the_list_is_the_workers_and_the_files_carry_githubs_checksums():
    entries, files = tool.listed(released(), sums)

    assert entries == [
        {
            "release": "new",
            "title": "new: the newest network",
            "published": "2026-12-09T22:02:49Z",
            "url": "https://github.com/owner/repo/releases/tag/model/new",
            "network": "new",
            "sha256": sha(CONTENT["new/new.safetensors"]),
        },
        {
            "release": "old",
            "title": "old",
            "published": "2026-10-24T12:03:18Z",
            "url": "https://github.com/owner/repo/releases/tag/model/old",
            "network": "one",
            "sha256": sha(CONTENT["old/one.safetensors"]),
        },
    ]
    assert files == {path: sha(content) for path, content in CONTENT.items()}
    # The key order of an entry is the Worker's, as the page reads it.
    assert list(entries[0]) == ["release", "title", "published", "url", "network", "sha256"]


def fetcher(log: list[str]):
    def fetch(release: str, file: str, folder: Path) -> None:
        log.append(f"{release}/{file}")
        (folder / file).write_bytes(CONTENT[f"{release}/{file}"])

    return fetch


def test_each_network_says_what_its_seat_is_shown(tmp_path):
    entries, files = tool.listed(released(), sums)
    newer = b'{"checkpoint": {"seat_view": "full"}}'
    local = tmp_path / "local"
    local.mkdir()
    (local / "new.json").write_bytes(newer)
    files["new/new.json"] = sha(newer)
    log: list[str] = []

    told = tool.with_views(entries, files, tmp_path / "out", {"new": local}, fetcher(log))

    assert [entry["seat_view"] for entry in told] == ["full", "shown"]
    assert [{**entry, "seat_view": None} for entry in entries] == [
        {**entry, "seat_view": None} for entry in told
    ]
    assert log == ["old/one.json"], "a copy with the checksum is read here"
    assert (tmp_path / "out/new/new.json").read_bytes() == newer

    del files["old/one.json"]
    assert "seat_view" not in tool.with_views(entries, files, tmp_path / "out", {}, fetcher(log))[1]


def test_staging_takes_local_copies_with_the_checksum_and_downloads_the_rest(tmp_path):
    entries, files = tool.listed(released(), sums)
    local = tmp_path / "local"
    local.mkdir()
    (local / "new.safetensors").write_bytes(CONTENT["new/new.safetensors"])
    (local / "new.json").write_bytes(b"a copy changed since")
    out = tmp_path / "out"
    log: list[str] = []

    laid = tool.stage(
        out, entries, files, None, {"new": local, "old": tmp_path / "none"}, fetcher(log)
    )

    assert laid == [*CONTENT, "releases.json", "README.md"]
    assert log == ["new/new.json", "new/new.outputs.json", "old/one.safetensors", "old/one.json"]
    for path, content in CONTENT.items():
        assert (out / path).read_bytes() == content
    assert json.loads((out / "releases.json").read_text()) == entries
    assert (out / "README.md").read_bytes() == tool.CARD.read_bytes()

    log.clear()
    assert tool.stage(out, entries, files, {"old"}, {}, fetcher(log))[:2] == list(CONTENT)[3:]
    assert log == [], "a file staged already with its checksum is kept"


def test_staging_refuses_a_file_that_is_not_its_releases(tmp_path):
    entries, files = tool.listed(released(), sums)

    def wrong(release: str, file: str, folder: Path) -> None:
        (folder / file).write_bytes(b"something else")

    with pytest.raises(SystemExit, match="not its release's"):
        tool.stage(tmp_path / "out", entries, files, {"old"}, {}, wrong)
    assert not (tmp_path / "out/old/one.safetensors").exists()
    with pytest.raises(SystemExit, match="No networks released in gone"):
        tool.stage(tmp_path / "out", entries, files, {"gone"}, {}, wrong)


def held(path: str, content: bytes) -> dict:
    """A file as Hugging Face's API lists it: a large one with its SHA-256."""
    entry = {"type": "file", "path": path, "size": len(content)}
    if path.endswith(".safetensors"):
        entry["lfs"] = {"oid": sha(content), "size": len(content)}
    return entry


def test_the_check_holds_the_repository_to_the_releases():
    entries, files = tool.listed(released(), sums)
    hub = {
        **CONTENT,
        "releases.json": json.dumps(entries).encode(),
        "README.md": tool.CARD.read_bytes(),
        ".gitattributes": b"*.safetensors filter=lfs",
    }

    def listing():
        return [held(path, content) for path, content in hub.items()]

    assert tool.check(entries, files, listing, hub.__getitem__) == []

    hub["old/one.json"] = b"changed"
    hub["gone/gone.safetensors"] = b"a release since deleted"
    del hub["new/new.outputs.json"]
    hub["releases.json"] = json.dumps(entries[:1]).encode()
    assert tool.check(entries, files, listing, hub.__getitem__) == [
        "missing: new/new.outputs.json",
        "not its release's: old/one.json",
        "of no release: gone/gone.safetensors",
        "releases.json is not the list of the releases",
    ]


def test_a_network_of_no_release_is_listed_last_and_held_to_its_checksums(tmp_path):
    entries, files = tool.listed(released(), sums)
    path = tmp_path / "hub-only.json"
    digests = {suffix: sha(suffix.encode()) for suffix in tool.SUFFIXES}

    def told(network: str, release: str = "alone") -> dict:
        return {
            "release": release,
            "title": "alone: on Hugging Face",
            "published": "2026-12-01T00:00:00Z",
            "url": "https://github.com/owner/repo/blob/main/models/alone.md",
            "network": network,
            "files": digests,
        }

    assert tool.with_hub_only(entries, files, path) == (entries, files)
    path.write_text(json.dumps([told("first"), told("second")]))
    more, held = tool.with_hub_only(entries, files, path)
    assert more[: len(entries)] == entries
    assert [entry["network"] for entry in more[len(entries) :]] == ["first", "second"]
    assert all(set(entry) == set(entries[0]) for entry in more)
    assert held == files | {
        f"alone/{network}{suffix}": digest
        for network in ("first", "second")
        for suffix, digest in digests.items()
    }
    path.write_text(json.dumps([told("new", release="new")]))
    with pytest.raises(SystemExit, match="is a release on GitHub"):
        tool.with_hub_only(entries, files, path)
