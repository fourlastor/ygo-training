"""The card records' stand-in for the engine (tools/card_records.py, its recorder.lua)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("card_records", ROOT / "tools/card_records.py")
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

MST, SANGAN, MIRROR_FORCE, DARK_ARMED_DRAGON = 5318639, 26202165, 44095762, 65192027
FUTURE_VISIONS, BACKS_TO_THE_WALL, DICE_CARD = 87902575, 32603633, 3549275

needs_sources = pytest.mark.skipif(
    not (tool.LUA_SOURCE / "lvm.c").exists() or not (tool.SCRIPTS / "utility.lua").exists(),
    reason="the policies' engine and scripts are not checked out",
)
needs_compiler = pytest.mark.skipif(shutil.which("gcc") is None, reason="no C compiler")


@needs_sources
def test_the_patch_applies_to_the_engines_lua():
    source = (tool.LUA_SOURCE / "lvm.c").read_text(encoding="utf8")
    patched = tool.patched_vm(source)
    assert patched != source
    assert patched.count("card_records") == len(tool.PATCHES)


def test_a_changed_vm_is_refused():
    with pytest.raises(SystemExit, match="not once"):
        tool.patched_vm("int main(void) { return 0; }\n")


@pytest.fixture(scope="module")
def records() -> dict[int, dict]:
    if not (tool.LUA_SOURCE / "lvm.c").exists() or shutil.which("gcc") is None:
        pytest.skip("the engine's Lua or a C compiler is missing")
    codes = [
        MST,
        SANGAN,
        MIRROR_FORCE,
        DARK_ARMED_DRAGON,
        FUTURE_VISIONS,
        BACKS_TO_THE_WALL,
        DICE_CARD,
    ]
    return {r["code"]: r for r in tool.run_recorder(codes, tool.lua())}


@needs_sources
@needs_compiler
def test_a_symbol_compared_with_a_number_is_asked():
    script = "local s = setmetatable({}, {__eq = function() return true end}); print(s == 3, 3 == s, s == 'x')"
    done = subprocess.run(
        [str(tool.lua()), "-e", script], capture_output=True, text=True, check=True
    )
    assert done.stdout.split() == ["true", "true", "false"]


def _effect(record: dict, code: int) -> dict:
    (found,) = [e for e in record["effects"] if e.get("code") == code]
    return found


def _ended(effect: dict) -> set[str]:
    return {o["ended"] for o in effect["runs"]["outcomes"]}


def _done(effect: dict) -> set[str]:
    return {
        event[1] for o in effect["runs"]["outcomes"] for event in o["events"] if event[0] == "do"
    }


@needs_sources
@needs_compiler
def test_a_spell_is_declared_as_the_engine_declares_it(records):
    mst = _effect(records[MST], 1002)  # EVENT_FREE_CHAIN
    # The engine's reading: an activation (and so a field effect of the actions), its range
    # the Spell & Trap Zones, Field Zone and hand, a card target, destroying.
    assert (mst["type"], mst["range"], mst["category"], mst["property"]) == (0x1A, 0x10A, 1, 0x10)
    assert "Destroy" in _done(mst)
    assert _ended(mst) <= {"ok", "target", "condition"}
    assert mst["runs"]["complete"]


@needs_sources
@needs_compiler
def test_mirror_force_destroys_what_its_filter_takes(records):
    record = records[MIRROR_FORCE]
    force = _effect(record, 1130)  # EVENT_BE_BATTLE_TARGET
    assert "Destroy" in _done(force)
    terms = [f["terms"] for f in record["filters"]]
    assert [[[["IsAttackPos", ["candidate", 1]], True]]] in terms


@needs_sources
@needs_compiler
def test_a_count_compared_with_a_number_is_branched_on(records):
    # Dark Armed Dragon is Special Summoned with exactly three DARK monsters in the GY: the
    # comparison is a question, not Lua's false for a table against a number.
    proc = _effect(records[DARK_ARMED_DRAGON], 34)  # EFFECT_SPSUMMON_PROC
    assert "ok" in _ended(proc)
    assert "condition" in _ended(proc)


@needs_sources
@needs_compiler
def test_the_pool_cards_record_without_errors(records):
    for code in (MST, SANGAN, MIRROR_FORCE, DARK_ARMED_DRAGON, FUTURE_VISIONS, BACKS_TO_THE_WALL):
        record = records[code]
        assert "error" not in record and "initial_error" not in record, code
        for effect in record["effects"]:
            assert not (effect.get("runs") or {}).get("errors"), (code, effect["id"])


@needs_sources
@needs_compiler
def test_a_kept_group_starts_each_run_as_initial_effect_left_it(records):
    # Future Visions adds the banished monster to a group kept on its effect: without starting
    # each run from initial_effect's group, the group grows run by run.
    record = records[FUTURE_VISIONS]
    assert record["seconds"] < 5
    assert all(e["runs"]["complete"] for e in record["effects"] if "runs" in e)


@needs_sources
@needs_compiler
def test_a_loop_on_a_count_ends(records):
    # Backs to the Wall summons while monsters and zones are left: past the branching depth
    # the loop is let end.
    summon = _effect(records[BACKS_TO_THE_WALL], 1002)
    assert "ok" in _ended(summon)
    assert "SpecialSummonStep" in _done(summon)


@needs_sources
@needs_compiler
def test_dice_tossed_until_they_differ_are_not_tossed_forever(records):
    errors = [
        m for e in records[DICE_CARD]["effects"] for m, _ in (e.get("runs") or {}).get("errors", [])
    ]
    assert not [m for m in errors if "step limit" in m or "too many questions" in m]


def test_declarations_compare_by_their_fields():
    engine = {
        "effect_type": 0x1A,
        "event": 1002,
        "category": 1,
        "description": 0,
        "range": 0x10A,
        "flags": 0x11,
        "has_cost": False,
        "card_target": True,
    }
    record = {
        "type": 0x1A,
        "code": 1002,
        "category": 1,
        "range": 0x10A,
        "property": 0x10,
        "functions": ["target", "operation"],
        "registered": "card",
    }
    other = dict(record, category=2)
    profiles = {1: {"code": 1, "effects": [engine]}, 2: {"code": 2, "effects": [engine]}}
    result = tool.engine_check(
        [{"code": 1, "effects": [record]}, {"code": 2, "effects": [other]}], profiles
    )
    assert result["counts"]["cards the same"] == 1
    assert result["counts"]["effects the same"] == 1
    assert result["differing fields"] == {"category": 1}
