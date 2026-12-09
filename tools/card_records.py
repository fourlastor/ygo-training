"""What each card's script declares, asks, chooses and does, recorded by running it against a
stand-in for the engine (tools/card_records/recorder.lua; docs/gen-3-candidates.md, item 11).

    uv run python tools/card_records.py record --output analysis/card-records/records.jsonl
    uv run python tools/card_records.py summary analysis/card-records/records.jsonl

`record` builds the stand-in's Lua where it is missing or out of date: the engine's own Lua
(5.4.8, the policies' vendor/ocgcore/lua) copied into target/card-records and changed in one
respect, that a symbol compared with a number by `==` is asked about it (`patched_vm`); the
engine's copy is not touched. It then records the pool's cards (data/wc2011.lflist.conf of
the policies), or the codes given, a share in each of `--jobs` processes, and writes one JSON
record a card in the order of their codes.

`summary` tells how much of the scripts the stand-in ran through: the scripts it could not
load or whose initial_effect failed, the effects explored, the runs that ended in an error
and the commonest errors.

`engine` holds the records' declarations to the engine's own: what initial_effect registers on
each card as the policies' engine reads it (crates/ygo-env/examples/initial_effects.rs, built
where missing), its type, event, category, description, range, flags, cost and targeting,
matched effect for effect, as sets (the engine's profiles are deduplicated: two effects alike in
these fields are one). The engine's bookkeeping bits of the flags (0x4f: the effect was
registered by initial_effect, has a function as its value, a count limit...) are left out. An
effect the engine has and the record has not is told apart by its event: those the engine's
own functions register (EnableReviveLimit's, say) are expected.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "native/ygo-policies"
SCRIPTS = POLICIES / "vendor/CardScripts"
MENDED = POLICIES / "crates/ygo-policies-duel/scripts"
LUA_SOURCE = POLICIES / "vendor/ocgcore/lua/src"
POOL = POLICIES / "data/wc2011.lflist.conf"
RECORDER = Path(__file__).resolve().parent / "card_records/recorder.lua"
BUILD = ROOT / "target/card-records"

# The stand-in's one change to the VM: `==` between a table with an `__eq` and a number calls
# the `__eq`, where Lua answers false without asking (lvm.c, luaV_equalobj and the two
# comparisons with a constant, OP_EQK and OP_EQI). nil and booleans keep raw equality.
PATCHES = (
    (
        (
            "  if (ttypetag(t1) != ttypetag(t2)) {  /* not the same variant? */\n"
            "    if (ttype(t1) != ttype(t2) || ttype(t1) != LUA_TNUMBER)\n"
        ),
        (
            "  if (ttypetag(t1) != ttypetag(t2)) {  /* not the same variant? */\n"
            "    if (L != NULL && (ttisnumber(t1) || ttisnumber(t2))) {  /* card_records */\n"
            "      const TValue *symbol = ttistable(t1) ? t1 : (ttistable(t2) ? t2 : NULL);\n"
            "      if (symbol != NULL && hvalue(symbol)->metatable != NULL) {\n"
            "        tm = fasttm(L, hvalue(symbol)->metatable, TM_EQ);\n"
            "        if (tm != NULL) {\n"
            "          luaT_callTMres(L, tm, t1, t2, L->top.p);\n"
            "          return !l_isfalse(s2v(L->top.p));\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    if (ttype(t1) != ttype(t2) || ttype(t1) != LUA_TNUMBER)\n"
        ),
    ),
    (
        (
            "        /* basic types do not use '__eq'; we can use raw equality */\n"
            "        int cond = luaV_rawequalobj(s2v(ra), rb);\n"
        ),
        (
            "        int cond;  /* card_records: a table may be asked */\n"
            "        if (ttistable(s2v(ra)))\n"
            "          Protect(cond = luaV_equalobj(L, s2v(ra), rb));\n"
            "        else\n"
            "          cond = luaV_rawequalobj(s2v(ra), rb);\n"
        ),
    ),
    (
        ("        else\n          cond = 0;  /* other types cannot be equal to a number */\n"),
        (
            "        else if (ttistable(s2v(ra))) {  /* card_records: a table may be asked */\n"
            "          TValue v;\n"
            "          setivalue(&v, im);\n"
            "          Protect(cond = luaV_equalobj(L, s2v(ra), &v));\n"
            "        }\n"
            "        else\n"
            "          cond = 0;  /* other types cannot be equal to a number */\n"
        ),
    ),
)
LEFT_OUT = {"luac.c", "onelua.c", "ltests.c"}


def patched_vm(source: str) -> str:
    """lvm.c with the stand-in's change, each piece found exactly once."""
    for old, new in PATCHES:
        if source.count(old) != 1:
            raise SystemExit(
                f"lvm.c: a piece of the patch is found {source.count(old)} times, not once"
            )
        source = source.replace(old, new)
    return source


def lua() -> Path:
    """The stand-in's Lua, built where it is missing or its sources or patch changed."""
    sources = sorted(p for p in LUA_SOURCE.iterdir() if p.suffix in (".c", ".h"))
    digest = hashlib.sha256(json.dumps(PATCHES).encode())
    for p in sources:
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    stamp = BUILD / "lua.stamp"
    binary = BUILD / "lua"
    if binary.exists() and stamp.exists() and stamp.read_text() == digest.hexdigest():
        return binary
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        work = Path(folder)
        for p in sources:
            shutil.copyfile(p, work / p.name)
        vm = work / "lvm.c"
        vm.write_text(patched_vm(vm.read_text()))
        files = [str(work / p.name) for p in sources if p.suffix == ".c" and p.name not in LEFT_OUT]
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-std=gnu99",
                "-DLUA_USE_LINUX",
                "-o",
                str(binary),
                *files,
                "-lm",
                "-ldl",
            ],
            check=True,
        )
    stamp.write_text(digest.hexdigest())
    return binary


def pool_codes(path: Path = POOL) -> list[int]:
    """The codes of a banlist file's cards, in the file's order."""
    codes = []
    for line in path.read_text(encoding="utf8").splitlines():
        m = re.match(r"^(\d+)\s+-?\d+", line)
        if m:
            codes.append(int(m[1]))
    return codes


def run_recorder(
    codes: Iterable[int], binary: Path, env: dict[str, str] | None = None
) -> list[dict]:
    """The records of `codes`, in their order, by one process of the recorder."""
    feed = "".join(f"{code}\n" for code in codes)
    done = subprocess.run(
        [str(binary), str(RECORDER), str(SCRIPTS), str(MENDED)],
        input=feed,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(env or {})},
    )
    return [json.loads(line) for line in done.stdout.splitlines() if line.strip()]


def record(codes: list[int], output: Path, jobs: int) -> None:
    binary = lua()
    codes = sorted(set(codes))
    shares = [codes[i::jobs] for i in range(jobs)]
    with tempfile.TemporaryDirectory() as folder:
        procs = []
        for i, share in enumerate(shares):
            out = Path(folder) / f"{i}.jsonl"
            handle = out.open("w")
            proc = subprocess.Popen(
                [str(binary), str(RECORDER), str(SCRIPTS), str(MENDED)],
                stdin=subprocess.PIPE,
                stdout=handle,
                text=True,
            )
            assert proc.stdin is not None
            proc.stdin.write("".join(f"{code}\n" for code in share))
            proc.stdin.close()
            procs.append((proc, handle, out))
        records = []
        for proc, handle, out in procs:
            if proc.wait() != 0:
                raise SystemExit(f"the recorder stopped with {proc.returncode}")
            handle.close()
            records.extend(
                json.loads(line) for line in out.read_text().splitlines() if line.strip()
            )
    records.sort(key=lambda r: r["code"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n")
    print(f"{len(records)} cards recorded in {output}")


def summary(records: list[dict]) -> dict:
    """How much of the scripts the stand-in ran through."""
    out: dict = collections.Counter()
    errors: collections.Counter = collections.Counter()
    for r in records:
        out["cards"] += 1
        if "error" in r:
            out["not loaded: " + r["error"][:60]] += 1
            continue
        if "initial_error" in r:
            out["initial_effect failed"] += 1
            errors["initial: " + clean(r["initial_error"])] += 1
        for e in r.get("effects", []):
            out["effects"] += 1
            runs = e.get("runs")
            if not runs:
                continue
            out["effects explored"] += 1
            out["runs"] += runs["runs"]
            out["effects explored to the end"] += runs["complete"]
            failed = sum(n for _, n in runs.get("errors") or [])
            out["runs ended in an error"] += failed
            out["effects with an error"] += failed > 0
            out["effects whose every run failed"] += failed == runs["runs"]
            ok = sum(o["runs"] for o in runs["outcomes"] if o["ended"] == "ok")
            out["effects with a run that resolved"] += ok > 0
            for message, n in runs.get("errors") or []:
                errors[clean(message)] += n
        for f in r.get("filters", []) or []:
            if not f:
                continue
            out["filters"] += 1
            out["filters with an error"] += f["errors"] > 0
            if f.get("error"):
                errors["filter: " + clean(f["error"])] += f["errors"]
    return {"counts": dict(out), "errors": errors.most_common(25)}


def clean(message: str) -> str:
    """An error's message with the scripts' folder left out."""
    return re.sub(r"\S*/(CardScripts|scripts)/", "", message)[:160]


def constants(prefix: str) -> dict[int, str]:
    """The names of constant.lua's plain constants beginning with `prefix`, by value."""
    out: dict[int, str] = {}
    for line in (SCRIPTS / "constant.lua").read_text(encoding="utf8").splitlines():
        m = re.match(r"^\s*(" + prefix + r"\w*)\s*=\s*(0x[0-9a-fA-F]+|\d+)\b", line)
        if m:
            out.setdefault(int(m[2], 0), m[1])
    return out


ENGINE_BITS = 0x4F
CARD_TARGET = 0x10


def engine_profiles(codes: list[int]) -> dict[int, dict]:
    """The engine's reading of each card's initial_effect, by code."""
    binary = ROOT / "target/release/examples/initial_effects"
    if not binary.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--example", "initial_effects", "-p", "ygo-env"],
            cwd=ROOT,
            check=True,
        )
    done = subprocess.run(
        [str(binary)],
        input="".join(f"{c}\n" for c in codes),
        capture_output=True,
        text=True,
        check=True,
    )
    return {r["code"]: r for r in map(json.loads, done.stdout.splitlines())}


def number(value) -> int | str:
    """A field of a record: its number, or what the stand-in knew of it where it was not one."""
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    return json.dumps(value, sort_keys=True)


def declared(effect: dict) -> tuple:
    """An effect of a record as the engine describes one."""
    low, high = number(effect.get("property")), number(effect.get("property2"))
    if isinstance(low, int) and isinstance(high, int):
        flags: int | str = (low | (high << 32)) & ~ENGINE_BITS
        targets: bool | str = bool(flags & CARD_TARGET)
    else:
        flags = targets = f"{low} {high}"
    return (
        number(effect.get("type")),
        number(effect.get("code")),
        number(effect.get("category")),
        number(effect.get("description")),
        number(effect.get("range")),
        flags,
        "cost" in (effect.get("functions") or []),
        targets,
    )


def profiled(effect: dict) -> tuple:
    """An effect of the engine's reading."""
    return (
        effect["effect_type"],
        effect["event"],
        effect["category"],
        effect["description"],
        effect["range"],
        effect["flags"] & ~ENGINE_BITS,
        effect["has_cost"],
        effect["card_target"],
    )


FIELDS = ("type", "event", "category", "description", "range", "flags", "cost", "targets")


def engine_check(records: list[dict], profiles: dict[int, dict]) -> dict:
    """The records' declarations against the engine's, effect for effect."""
    names = constants("EFFECT_") | constants("EVENT_")
    counts: collections.Counter = collections.Counter()
    differing: collections.Counter = collections.Counter()
    engine_only: collections.Counter = collections.Counter()
    record_only: collections.Counter = collections.Counter()
    examples: dict[str, list] = collections.defaultdict(list)
    for r in records:
        profile = profiles.get(r["code"])
        if profile is None or "error" in profile or "error" in r:
            counts["cards not compared"] += 1
            continue
        counts["cards"] += 1
        # The engine's profiles are deduplicated (`Core::effect_profiles`): so are the record's.
        mine = sorted(
            {declared(e) for e in r.get("effects", []) if e.get("registered") == "card"}, key=str
        )
        theirs = [profiled(e) for e in profile["effects"]]
        left_mine = collections.Counter(mine)
        left_theirs = collections.Counter(theirs)
        same = left_mine & left_theirs
        counts["effects the same"] += sum(same.values())
        left_mine -= same
        left_theirs -= same
        # The rest paired by event, each with the record's effect of that event that agrees with it
        # in the most fields, then told by the fields that differ.
        for t in list(left_theirs.elements()):
            candidates = [m for m in (+left_mine).elements() if m[1] == t[1]]
            if not candidates:
                continue
            match = max(candidates, key=lambda m: sum(a == b for a, b in zip(m, t, strict=True)))
            left_mine[match] -= 1
            left_theirs[t] -= 1
            fields = tuple(name for name, a, b in zip(FIELDS, match, t, strict=True) if a != b)
            differing[fields] += 1
            counts["effects paired, some fields differ"] += 1
            if len(examples[str(fields)]) < 5:
                examples[str(fields)].append({"code": r["code"], "record": match, "engine": t})
        for t in (+left_theirs).elements():
            engine_only[names.get(t[1], t[1])] += 1
            counts["effects only the engine has"] += 1
            key = f"engine only {names.get(t[1], t[1])}"
            if len(examples[key]) < 5:
                examples[key].append({"code": r["code"], "engine": t})
        for m in (+left_mine).elements():
            record_only[names.get(m[1], m[1])] += 1
            counts["effects only the record has"] += 1
            key = f"record only {names.get(m[1], m[1])}"
            if len(examples[key]) < 5:
                examples[key].append({"code": r["code"], "record": m})
        counts["cards the same"] += (
            not (+left_mine) and not (+left_theirs) and sum(same.values()) == len(theirs)
        )
    return {
        "counts": dict(counts),
        "differing fields": {", ".join(k): v for k, v in differing.most_common()},
        "only the engine has, by event": dict(engine_only.most_common()),
        "only the record has, by event": dict(record_only.most_common()),
        "examples": examples,
    }


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="record the pool's cards, or the codes given")
    rec.add_argument("--output", type=Path, required=True)
    rec.add_argument("--codes", type=int, nargs="*", help="these cards, not the pool's")
    rec.add_argument("--jobs", type=int, default=4)
    summ = sub.add_parser("summary", help="how much of the scripts the stand-in ran through")
    summ.add_argument("records", type=Path)
    eng = sub.add_parser("engine", help="the records' declarations against the engine's")
    eng.add_argument("records", type=Path)
    eng.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "record":
        record(args.codes or pool_codes(), args.output, args.jobs)
    elif args.command == "summary":
        result = summary(read(args.records))
        for k, v in sorted(result["counts"].items()):
            print(f"{k}: {v}")
        print("commonest errors:")
        for message, n in result["errors"]:
            print(f"  {n:6d}  {message}")
    elif args.command == "engine":
        records = read(args.records)
        result = engine_check(records, engine_profiles([r["code"] for r in records]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1, default=str))
        for k, v in sorted(result["counts"].items()):
            print(f"{k}: {v}")
        for title in (
            "differing fields",
            "only the engine has, by event",
            "only the record has, by event",
        ):
            print(f"{title}:")
            for k, v in list(result[title].items())[:12]:
                print(f"  {v:6d}  {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
