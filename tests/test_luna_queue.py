"""`tools/queue/luna_queue.py`: a task of luna's queue, as it is queued and
as the worker runs it, on a checkout of its own."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("luna_queue", ROOT / "tools/queue/luna_queue.py")
tool = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(tool)


def git(where: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(where), *arguments], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A checkout of two commits, and where logs go: as luna's, for a task."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "--quiet")
    git(checkout, "config", "user.email", "queue@test")
    git(checkout, "config", "user.name", "queue")
    commits = []
    for told in ("first", "second"):
        (checkout / "told.txt").write_text(told)
        git(checkout, "add", "told.txt")
        git(checkout, "commit", "--quiet", "-m", told)
        commits.append(git(checkout, "rev-parse", "HEAD"))
    monkeypatch.setenv("YGO_QUEUE_CHECKOUT", str(checkout))
    monkeypatch.setenv("YGO_QUEUE_LOGS", str(tmp_path / "logs"))
    monkeypatch.setenv("YGO_QUEUE_PLACE", str(tmp_path / "queue"))
    monkeypatch.delenv("YGO_QUEUE_SUBMODULES", raising=False)
    # These checkouts have nothing to build (test_a_task_is_built_at_its_commit_before_it_runs).
    monkeypatch.setenv("YGO_QUEUE_BUILD", "")
    monkeypatch.setenv("RQ_JOB_ID", "try-1")
    (tmp_path / "queue").mkdir()
    return checkout, commits, tmp_path / "logs"


def task(commit: str, command: str, **more) -> dict:
    return tool.task_from(
        more.pop("name", "try"), commit, more.pop("hours", 1.0), "low", more.pop("env", []), command
    )


ZSTD = shutil.which("zstd")
needs_zstd = pytest.mark.skipif(ZSTD is None, reason="the machine has no zstd")


def kept(logs: Path) -> Path:
    """Where a task's log is kept once the task has ended: compressed where the
    machine has zstd."""
    return logs / ("try-1.log.zst" if ZSTD else "try-1.log")


def told(logs: Path) -> str:
    """Everything the task's log holds, compressed or not."""
    running = logs / "try-1.log"
    if running.exists():
        return running.read_text()
    return subprocess.run(
        ["zstd", "-dcq", str(logs / "try-1.log.zst")], capture_output=True, text=True, check=True
    ).stdout


def test_a_task_runs_in_the_checkout_at_its_commit_with_its_variables(place):
    checkout, (first, second), logs = place
    done = tool.run(task(first, 'cat told.txt > seen.txt; echo "said $SAID"', env=["SAID=it"]))
    assert done == {"exit": 0, "log": str(kept(logs)), "commit": first}
    assert git(checkout, "rev-parse", "HEAD") == first
    assert (checkout / "seen.txt").read_text() == "first"
    log = told(logs)
    assert f"try at {first}, low priority, 1 hours" in log
    assert "SAID=it" in log and "said it" in log and log.rstrip().endswith("exited 0")
    # The next task moves the checkout to its own commit.
    tool.run(task(second, "cat told.txt > seen.txt"))
    assert (checkout / "seen.txt").read_text() == "second"


def test_a_task_is_built_at_its_commit_before_it_runs(place, monkeypatch):
    # The build runs in the checkout at the task's commit, before its command, whatever the
    # task before built: a command whose lines are joined by ; and || keeps them all.
    checkout, (first, second), logs = place
    monkeypatch.setenv("YGO_QUEUE_BUILD", "cp told.txt built.txt")
    tool.run(task(first, "cat built.txt > seen.txt; false || echo after"))
    assert (checkout / "seen.txt").read_text() == "first"
    assert "cp told.txt built.txt, then" in told(logs) and "after" in told(logs)
    tool.run(task(second, "cat built.txt > seen.txt"))
    assert (checkout / "seen.txt").read_text() == "second"
    # A build that fails fails the task, and its command does not run.
    monkeypatch.setenv("YGO_QUEUE_BUILD", "exit 4")
    with pytest.raises(RuntimeError, match="exited 4"):
        tool.run(task(first, "echo ran > ran.txt; exit 0"))
    assert not (checkout / "ran.txt").exists()
    assert tool.build_command() == "exit 4"
    monkeypatch.delenv("YGO_QUEUE_BUILD")
    assert tool.build_command() == "cargo build --release"


def test_a_task_that_fails_fails_its_job_and_says_where_its_log_is(place):
    _, (first, _), logs = place
    with pytest.raises(RuntimeError, match="exited 3: .*try-1.log"):
        tool.run(task(first, "echo before; exit 3"))
    assert "before" in told(logs)


def test_no_task_runs_over_changes_to_what_the_checkout_tracks(place):
    checkout, (first, second), _ = place
    (checkout / "told.txt").write_text("changed by hand")
    with pytest.raises(RuntimeError, match="changes of its own"):
        tool.run(task(first, "true"))
    assert git(checkout, "rev-parse", "HEAD") == second
    # What it does not track does not stop a task.
    git(checkout, "checkout", "--", "told.txt")
    (checkout / "untracked.txt").write_text("results")
    assert tool.run(task(first, "true"))["exit"] == 0


@pytest.mark.parametrize(
    ("hours", "priority", "env", "told"),
    [
        (4.0, "low", [], "3 hours at most: split it"),
        (0.0, "low", [], "how many hours"),
        (1.0, "urgent", [], "priority is one of"),
        (1.0, "low", ["lower=case"], "NAME=VALUE"),
        (1.0, "low", ["NOSIGN"], "NAME=VALUE"),
    ],
)
def test_a_task_that_cannot_be_queued_says_why(hours, priority, env, told):
    with pytest.raises(SystemExit, match=told):
        tool.task_from("try", "abc", hours, priority, env, "true")


def test_a_task_of_high_priority_may_be_long_and_its_timeout_follows_its_hours():
    long = tool.task_from("long-run", "abc", 8.0, "high", ["UPDATES=240"], "bash run.sh")
    assert long["env"] == {"UPDATES": "240"} and long["priority"] == "high"
    assert tool.timeout_of(long) == int(8 * 3600 * 1.5 + 1800)
    with pytest.raises(SystemExit, match="lowercase words"):
        tool.task_from("Long Run", "abc", 1.0, "high", [], "true")


def test_a_stopped_task_takes_what_its_command_started_with_it(tmp_path):
    """As in RQ's work horse, the leader of a process group of its own: the
    command's own children are stopped with it, and the horse goes on."""
    started = tmp_path / "started.pid"
    child = os.fork()
    if child == 0:
        try:
            os.setpgrp()
            process = subprocess.Popen(["bash", "-c", f"sleep 60 & echo $! > {started}; sleep 60"])
            while not started.exists() or not started.read_text().strip():
                time.sleep(0.05)
            tool.stopped(process)
            os._exit(0 if process.returncode is not None else 2)
        except BaseException:  # noqa: BLE001 - a forked child never returns into the tests
            os._exit(3)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    pid = int(started.read_text())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        raise AssertionError("the command's own child went on")


def test_a_task_told_to_stop_lets_its_command_stop_what_runs_in_a_group_of_its_own(place):
    """As `at_once` runs things (experiments/commands/at-once.sh): the command
    hears the stop, which reaches its run through the command alone."""
    checkout, commits, logs = place
    started = checkout / "started.pid"
    command = (
        f"set -m; sleep 60 & run=$!; set +m; trap 'kill -- -$run; exit 130' TERM; "
        f"echo $run > {started}; wait"
    )
    child = os.fork()
    if child == 0:
        try:
            os.setpgrp()
            tool.run(task(commits[0], command))
            os._exit(2)
        except RuntimeError:
            os._exit(0)
        except BaseException:  # noqa: BLE001 - a forked child never returns into the tests
            os._exit(3)
    while not started.exists() or not started.read_text().strip():
        time.sleep(0.05)
    while not (logs / "try-1.horse").exists():
        time.sleep(0.05)
    assert tool.told_to_stop("try-1")
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert "stopped" in told(logs)
    assert not (logs / "try-1.horse").exists()
    assert not tool.told_to_stop("try-1")
    pid = int(started.read_text())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        raise AssertionError("what the command ran in a group of its own went on")


def test_a_tasks_command_is_what_comes_after_the_double_dash(monkeypatch):
    seen = []
    monkeypatch.setattr(tool, "add", seen.append)
    tool.main(
        ["add", "try", "--commit", "abc", "--hours", "1", "--env", "A=b", "--"]
        + ["bash", "-c", "echo --hours 2; exit 0"]
    )
    (args,) = seen
    assert (args.name, args.commit, args.hours, args.env) == ("try", "abc", 1.0, ["A=b"])
    assert args.command == ["bash", "-c", "echo --hours 2; exit 0"]
    with pytest.raises(SystemExit):
        tool.main(["add", "try", "--commit", "abc", "--hours", "1"])


def settings_at(place_dir: Path, text: str, hour: int, minute: int = 0) -> tuple[dict, str]:
    (place_dir / "settings").write_text(text)
    return tool.settings_now(dt.datetime(2026, 12, 4, hour, minute).astimezone())


def test_the_settings_of_a_task_are_those_of_the_day_or_the_night_it_begins_in(place):
    _, _, logs = place
    queue = logs.parent / "queue"
    text = (
        "# the development machine\n"
        "NICE=19\nTHREADS=4\nDAY_AT_ONCE=4\nDAY_CORES=12-23\n"
        "NIGHT_AT_ONCE=6\nNIGHT_CORES=0-23\nNIGHT_THREADS=6\n"
    )
    day = {"NICE": "19", "THREADS": "4", "AT_ONCE": "4", "CORES": "12-23"}
    night = {"NICE": "19", "THREADS": "6", "AT_ONCE": "6", "CORES": "0-23"}
    # The night is 01:00 to 07:30 unless named.
    assert settings_at(queue, text, 12) == (day, "day")
    assert settings_at(queue, text, 0, 59) == (day, "day")
    assert settings_at(queue, text, 1) == (night, "night")
    assert settings_at(queue, text, 7, 29) == (night, "night")
    assert settings_at(queue, text, 7, 30) == (day, "day")
    # A night past midnight, and a mode held whatever the hour.
    late = text + "NIGHT=22:00-07:00\n"
    assert settings_at(queue, late, 23)[1] == "night"
    assert settings_at(queue, late, 3)[1] == "night"
    assert settings_at(queue, late, 21)[1] == "day"
    assert settings_at(queue, text + "MODE=night\n", 12) == (night, "night")
    assert settings_at(queue, text + "MODE=day\n", 3) == (day, "day")
    with pytest.raises(RuntimeError, match="MODE is one of"):
        settings_at(queue, text + "MODE=evening\n", 3)
    with pytest.raises(RuntimeError, match="NIGHT is HH:MM-HH:MM"):
        settings_at(queue, text + "NIGHT=late\n", 3)
    # No settings, nothing given.
    (queue / "settings").unlink()
    assert tool.settings_now() == ({}, tool.settings_now()[1])


def test_a_task_runs_with_the_machines_settings_its_own_variables_first(place, monkeypatch):
    checkout, (first, _), logs = place
    (logs.parent / "queue" / "settings").write_text(
        "MODE=day\nNICE=7\nDAY_CORES=0\nDAY_AT_ONCE=4\nTHREADS=4\n"
    )
    command = (
        'echo "at once $AT_ONCE threads $THREADS stop $STOP_FILE cores ${CORES-none}" > seen.txt; '
        "nice >> seen.txt; taskset -cp $$ >> seen.txt"
    )
    tool.run(task(first, command, env=["THREADS=8"]))
    seen = (checkout / "seen.txt").read_text().splitlines()
    stop = logs.parent / "queue" / "stop"
    assert seen[0] == f"at once 4 threads 8 stop {stop} cores none"
    assert int(seen[1]) >= 7
    assert seen[2].endswith(": 0")
    log = told(logs)
    assert "THREADS=8" in log and "by day: NICE=7 THREADS=4 CORES=0 AT_ONCE=4" in log


def test_a_task_that_ends_while_the_queue_is_paused_fails_as_paused(place):
    _, (first, _), logs = place
    stop = logs.parent / "queue" / "stop"
    # Its scripts stop on the file they are given, and say so by ending well.
    command = '[ -f "$STOP_FILE" ] && echo "Stopped as asked"; exit 0'
    stop.touch()
    with pytest.raises(RuntimeError, match="paused: resume queues it again"):
        tool.run(task(first, command))
    log = told(logs)
    assert "Stopped as asked" in log and log.rstrip().endswith("paused")
    stop.unlink()
    assert tool.run(task(first, command))["exit"] == 0


def test_a_checkouts_submodules_are_filled_from_another_checkouts_copies(place, monkeypatch):
    """As on the development machine, where the worker's checkout takes its
    submodules from the main checkout's, through the network not at all."""
    _, _, logs = place
    base = logs.parent
    inner = base / "inner"
    inner.mkdir()
    git(inner, "init", "--quiet")
    git(inner, "config", "user.email", "queue@test")
    git(inner, "config", "user.name", "queue")
    (inner / "inside.txt").write_text("inside")
    git(inner, "add", "inside.txt")
    git(inner, "commit", "--quiet", "-m", "inside")
    # The main checkout: a submodule whose address is nowhere to be reached,
    # its copy filled once from where it is.
    address = "https://nowhere.invalid/inner.git"
    main = base / "main"
    main.mkdir()
    git(main, "init", "--quiet")
    git(main, "config", "user.email", "queue@test")
    git(main, "config", "user.name", "queue")
    reach = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "protocol.file.allow"}
    reach["GIT_CONFIG_VALUE_0"] = "always"
    subprocess.run(
        ["git", "-C", str(main), "submodule", "add", "--quiet", str(inner), "inner"],
        check=True,
        env={**os.environ, **reach},
    )
    git(main, "config", "-f", ".gitmodules", "submodule.inner.url", address)
    git(main, "add", ".gitmodules", "inner")
    git(main, "commit", "--quiet", "-m", "with inner")
    assert tool.submodule_sources(main) == {address: str(main / "inner")}
    # The worker's checkout, a clone of it: its submodule is filled from the main's copy.
    worker = base / "worker"
    git(base, "clone", "--quiet", str(main), str(worker))
    monkeypatch.setenv("YGO_QUEUE_CHECKOUT", str(worker))
    with pytest.raises(RuntimeError, match="submodule"):
        tool.run(task(git(main, "rev-parse", "HEAD"), "true"))
    monkeypatch.setenv("YGO_QUEUE_SUBMODULES", str(main))
    tool.run(task(git(main, "rev-parse", "HEAD"), "cat inner/inside.txt > seen.txt"))
    assert (worker / "seen.txt").read_text() == "inside"


@needs_zstd
def test_a_tasks_log_is_kept_compressed_once_it_ends_a_task_queued_again_adding_its_own(place):
    _, (first, _), logs = place
    tool.run(task(first, "echo once"))
    with pytest.raises(RuntimeError, match="exited 3: .*try-1.log.zst"):
        tool.run(task(first, "echo twice; exit 3"))
    assert sorted(path.name for path in logs.iterdir()) == ["try-1.log.zst"]
    log = told(logs)
    assert log.index("once") < log.index("exited 0") < log.index("twice")
    assert log.rstrip().endswith("exited 3")


@needs_zstd
def test_the_end_of_a_log_is_read_compressed_or_not(place, capsys):
    _, (first, _), logs = place
    tool.run(task(first, "echo said"))
    tool.log(argparse.Namespace(job="try-1", lines=2))
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == str(logs / "try-1.log.zst")
    assert printed[1] == "said" and printed[2].endswith("exited 0") and len(printed) == 3
    running = logs / "other.log"
    running.write_text("one\ntwo\nthree\n")
    tool.log(argparse.Namespace(job="other", lines=2))
    assert capsys.readouterr().out == f"{running}\ntwo\nthree\n"


def test_a_log_stays_as_it_is_where_it_cannot_be_compressed(tmp_path, monkeypatch):
    log = tmp_path / "try-1.log"
    log.write_text("said\n")
    failing = shutil.which("false")
    monkeypatch.setattr(tool.shutil, "which", lambda _name: failing)
    assert tool.compressed(log) == log
    assert sorted(path.name for path in tmp_path.iterdir()) == ["try-1.log"]
    monkeypatch.setattr(tool.shutil, "which", lambda _name: None)
    assert tool.compressed(log) == log and log.read_text() == "said\n"
