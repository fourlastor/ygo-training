"""Luna's queue of tasks (docs/luna-queue.md): RQ over Redis, the two in
Docker (tools/queue/compose.yaml), and a worker on the host that runs each
task in the machine's checkout at the task's commit
(tools/queue/ygo-queue-worker.service). Each machine that trains has a queue
of its own, put in place the same way: luna's, and the development
machine's.

A task names a commit, a priority, the hours it takes and what to run: a
shell command, run from the checkout's root with the variables it is given.
The worker takes the oldest task of `high` before any of `low`, so a task of
high priority waits at most for the one running. A task of low priority
runs 3 hours at most: longer work is split at its checkpoints into tasks
that each go on from the one before (`--after`). Such a task is queued
first once the one before has ended, before the tasks queued meanwhile: a
work is made to its end before the next begins, not each work's first
part first.

    luna-queue add NAME --commit COMMIT --hours H [--priority low|high] \\
        [--env NAME=VALUE ...] [--after JOB] -- COMMAND...
    luna-queue list
    luna-queue log JOB
    luna-queue cancel JOB
    luna-queue requeue JOB
    luna-queue pause
    luna-queue resume
    luna-queue settings

A machine's settings (PLACE/settings, where it has them) give every task the
variables it is to run with on that machine, by the hour: those of the day
or of the night, its processors and its priority (`settings_now`). A pause
asks the task running to stop where its scripts stop, at the end of an
update (the file STOP_FILE names), and begins no other; `resume` queues the
task stopped again, first.

The worker imports `run` from this file where it is put in place
(tools/queue/deploy.sh), outside the checkout, which the tasks move from
commit to commit.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

PRIORITIES = ("high", "low")
# A task of low priority runs this long at most: longer work is split.
LOW_HOURS = 3.0
# How long finished tasks stay listed, and failed ones.
FINISHED_DAYS = 30
FAILED_DAYS = 365
NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
# How long a task told to stop has: what a command runs at once is given half
# a minute (experiments/commands/at-once.sh).
STOP_SECONDS = 90


def checkout() -> Path:
    """Where tasks run: the machine's checkout, unless the environment names
    another (a try)."""
    return Path(os.environ.get("YGO_QUEUE_CHECKOUT", Path.home() / "ygo-training/ygo"))


def place() -> Path:
    """Where the queue was put in place, this file beside the machine's settings
    and its stop file, unless the environment names another (a try)."""
    return Path(os.environ.get("YGO_QUEUE_PLACE", Path(__file__).resolve().parent))


def stop_file() -> Path:
    """The file whose presence asks the task running to stop where its scripts
    stop (`pause`): given to every task as STOP_FILE."""
    return place() / "stop"


def logs() -> Path:
    return Path(os.environ.get("YGO_QUEUE_LOGS", Path.home() / "ygo-training/queue/logs"))


def compressed(log: Path) -> Path:
    """A task's log once the task has ended: compressed (zstd) onto the end of
    LOG.zst, and LOG removed. A task queued again adds its own the same way:
    zstd's frames read one after another as one text. Where the machine has no
    zstd, or it fails, LOG stays as it is."""
    zstd = shutil.which("zstd")
    if zstd is None or not log.is_file():
        return log
    kept = log.with_name(log.name + ".zst")
    part = log.with_name(log.name + ".zst.part")
    try:
        done = subprocess.run(
            ["nice", "-n", "19", zstd, "-q", "-f", "-6", str(log), "-o", str(part)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if done.returncode:
            part.unlink(missing_ok=True)
            return log
        if kept.exists():
            with kept.open("ab") as onto, part.open("rb") as added:
                shutil.copyfileobj(added, onto)
            part.unlink()
        else:
            part.rename(kept)
    except OSError:
        return log
    log.unlink()
    return kept


def redis_url() -> str:
    return os.environ.get("YGO_QUEUE_REDIS", "redis://127.0.0.1:6379/0")


def queues() -> dict[str, str]:
    """The queue of each priority, by its name in Redis: a try's have a
    prefix of their own."""
    prefix = os.environ.get("YGO_QUEUE_PREFIX", "")
    return {priority: f"{prefix}{priority}" for priority in PRIORITIES}


def git(where: Path, *arguments: str, env: dict[str, str] | None = None) -> str:
    found = subprocess.run(
        ["git", "-C", str(where), *arguments],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **env} if env else None,
    )
    if found.returncode:
        raise RuntimeError(f"git {' '.join(arguments)}: {found.stderr.strip()}")
    return found.stdout.strip()


def submodule_sources(source: Path) -> dict[str, str]:
    """For each submodule of the checkout ``source``, at any depth, where its
    copy is there, by its address in the .gitmodules that names it."""
    found: dict[str, str] = {}
    pending = [source]
    while pending:
        where = pending.pop()
        if not (where / ".gitmodules").is_file():
            continue
        listed = git(
            where, "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.(path|url)$"
        )
        paths: dict[str, str] = {}
        addresses: dict[str, str] = {}
        for line in listed.splitlines():
            key, _, value = line.partition(" ")
            name, kind = key.removeprefix("submodule.").rsplit(".", 1)
            (paths if kind == "path" else addresses)[name] = value
        for name, path in paths.items():
            if name in addresses and (where / path / ".git").exists():
                found[addresses[name]] = str(where / path)
                pending.append(where / path)
    return found


def submodules_from(source: Path) -> dict[str, str]:
    """What git is given so that a checkout's submodules are filled from the
    copies of ``source``, through the network not at all: each address read
    as the copy's, for that command alone."""
    sources = sorted(submodule_sources(source).items())
    told = {
        "GIT_CONFIG_COUNT": str(len(sources) + 1),
        "GIT_CONFIG_KEY_0": "protocol.file.allow",
        "GIT_CONFIG_VALUE_0": "always",
    }
    for index, (address, copy) in enumerate(sources, start=1):
        told[f"GIT_CONFIG_KEY_{index}"] = f"url.{copy}.insteadOf"
        told[f"GIT_CONFIG_VALUE_{index}"] = address
    return told


# The hours of the night, when a machine's settings name none.
NIGHT = "01:00-07:30"
MODES = ("auto", "day", "night")


def settings_now(when: dt.datetime | None = None) -> tuple[dict[str, str], str]:
    """The machine's settings (PLACE/settings) for a task that begins at
    ``when`` (now), and whether that is by day or by night.

    A line NAME=VALUE names a variable of every task; DAY_NAME=VALUE and
    NIGHT_NAME=VALUE one of a task that begins by day or by night, in its
    place. NIGHT says when the night is (01:00-07:30 unless named; it may go
    past midnight), MODE=day or MODE=night holds the one whatever the hour
    (auto by the hour, as when not named). Lines beginning with # are passed
    over. Two variables are not given to the task but run it: CORES, the
    processors it is pinned to (taskset -c), and NICE, its priority (nice -n)."""
    lines: dict[str, str] = {}
    found = place() / "settings"
    if found.is_file():
        for line in found.read_text(encoding="utf8").splitlines():
            name, sign, value = line.strip().partition("=")
            if sign and re.fullmatch(r"[A-Z_][A-Z0-9_]*", name):
                lines[name] = value.strip()
    mode = lines.pop("MODE", "auto")
    if mode not in MODES:
        raise RuntimeError(f"{found}: MODE is one of {', '.join(MODES)}, not {mode!r}")
    night = lines.pop("NIGHT", NIGHT)
    bounds = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", night)
    if not bounds:
        raise RuntimeError(f"{found}: NIGHT is HH:MM-HH:MM, not {night!r}")
    begins = int(bounds[1]) * 60 + int(bounds[2])
    ends = int(bounds[3]) * 60 + int(bounds[4])
    if mode == "auto":
        moment = when or dt.datetime.now().astimezone()
        minute = moment.hour * 60 + moment.minute
        by_night = begins <= minute < ends if begins <= ends else minute >= begins or minute < ends
        mode = "night" if by_night else "day"
    other = "DAY_" if mode == "night" else "NIGHT_"
    own = f"{mode.upper()}_"
    told = {
        name: value
        for name, value in lines.items()
        if not name.startswith(other) and not name.startswith(own)
    }
    told.update(
        {name.removeprefix(own): value for name, value in lines.items() if name.startswith(own)}
    )
    return told, mode


def task_from(
    name: str, commit: str, hours: float, priority: str, env: list[str], command: str
) -> dict[str, Any]:
    """A task as it is queued, or why it cannot be."""
    if not NAME.fullmatch(name):
        raise SystemExit(f"A task's name is lowercase words joined by dashes, not {name!r}")
    if priority not in PRIORITIES:
        raise SystemExit(f"A task's priority is one of {', '.join(PRIORITIES)}")
    if not hours > 0:
        raise SystemExit("A task says how many hours it takes")
    if priority == "low" and hours > LOW_HOURS:
        raise SystemExit(
            f"A task of low priority runs {LOW_HOURS:g} hours at most: split it at its "
            "checkpoints into tasks that each go on from the one before (--after)"
        )
    if not command.strip():
        raise SystemExit("A task says what to run")
    named = {}
    for given in env:
        variable, sign, value = given.partition("=")
        if not sign or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", variable):
            raise SystemExit(f"A variable is NAME=VALUE, not {given!r}")
        named[variable] = value
    return {
        "name": name,
        "commit": commit,
        "hours": float(hours),
        "priority": priority,
        "env": named,
        "command": command,
    }


def timeout_of(task: dict[str, Any]) -> int:
    """How long a task may run before it is stopped: half again its hours,
    and half an hour more."""
    return int(task["hours"] * 3600 * 1.5 + 1800)


def stopped(process: subprocess.Popen) -> None:
    """The task's command stopped, and whatever it started. RQ makes a job's
    work horse the leader of a process group of its own, which the command
    stays in, and stops a job by stopping the group: here the horse stops the
    others of its group itself. Anywhere else, the command alone."""
    if os.getpgrp() != os.getpid():
        process.terminate()
        process.wait()
        return
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        os.killpg(os.getpgrp(), signal.SIGTERM)
        process.wait()
    finally:
        signal.signal(signal.SIGTERM, previous)


def stop_told(_number: int, _frame: Any) -> None:
    """The horse told to stop its task (`told_to_stop`): `run` stops the
    command as it does at a timeout."""
    raise RuntimeError("told to stop")


def told_to_stop(job: str) -> bool:
    """Whether the horse that runs ``job`` could be told to stop it."""
    try:
        os.kill(int((logs() / f"{job}.horse").read_text()), signal.SIGTERM)
    except (OSError, ValueError):
        return False
    return True


def now() -> str:
    return dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def build_command() -> str:
    """What builds the checkout at a task's commit before its command runs
    (`run`): the environment's library and the engine, unless the
    environment names another (YGO_QUEUE_BUILD; empty, none: a try)."""
    return os.environ.get("YGO_QUEUE_BUILD", "cargo build --release")


def run(task: dict[str, Any]) -> dict[str, Any]:
    """A task, run: the checkout at its commit, its submodules at their pins
    (filled from the checkout YGO_QUEUE_SUBMODULES names, where it names one),
    built (`build_command`), then its command from the checkout's root with
    the machine's settings for this hour and its own variables beside the
    worker's, everything it prints in its log, compressed once it ends
    (`compressed`). A command does not run on a build of another commit's,
    whatever the task before built: a build that fails fails the task before
    its command. A checkout with changes of its own to what it tracks is left
    as it is, and the task fails. A task that ends while the queue is paused
    (`pause`) fails as paused, for `resume` to queue it again."""
    where = checkout()
    if git(where, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{where} has changes of its own: no task runs over them")
    git(where, "checkout", "--quiet", "--detach", task["commit"])
    source = os.environ.get("YGO_QUEUE_SUBMODULES")
    git(
        where,
        "submodule",
        "update",
        "--init",
        "--recursive",
        "--quiet",
        env=submodules_from(Path(source)) if source else None,
    )
    settings, mode = settings_now()
    given = {"STOP_FILE": str(stop_file()), **settings, **task["env"]}
    build = build_command()
    command = f"{build} && {{ {task['command']}\n}}" if build else task["command"]
    runs = []
    if given.get("NICE"):
        runs += ["nice", "-n", given["NICE"]]
    if given.get("CORES"):
        runs += ["taskset", "-c", given["CORES"]]
    given.pop("NICE", None)
    given.pop("CORES", None)
    job = os.environ.get("RQ_JOB_ID") or f"{task['name']}-{uuid.uuid4().hex[:6]}"
    log = logs() / f"{job}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    paused = False
    try:
        with log.open("a", encoding="utf8") as told:
            told.write(
                f"{now()} {task['name']} at {task['commit']}, {task['priority']} priority, "
                f"{task['hours']:g} hours\n"
                + "".join(f"  {name}={value}\n" for name, value in task["env"].items())
                + (
                    f"  by {mode}: "
                    + " ".join(f"{name}={value}" for name, value in settings.items())
                    + "\n"
                    if settings
                    else ""
                )
                + (f"  {build}, then\n" if build else "")
                + f"  {task['command']}\n"
            )
            told.flush()
            process = subprocess.Popen(
                [*runs, "bash", "-c", command],
                cwd=where,
                env={**os.environ, **given},
                stdout=told,
                stderr=subprocess.STDOUT,
            )
            horse = logs() / f"{job}.horse"
            horse.write_text(str(os.getpid()))
            previous = signal.signal(signal.SIGTERM, stop_told)
            try:
                code = process.wait()
            except BaseException:
                # A timeout, or the horse asked to stop: the command goes with it.
                stopped(process)
                told.write(f"{now()} stopped\n")
                raise
            finally:
                signal.signal(signal.SIGTERM, previous)
                horse.unlink(missing_ok=True)
            told.write(f"{now()} exited {code}\n")
            if stop_file().exists():
                # Stopped as asked, or ended while the queue was paused: either way
                # it is queued again at `resume`, and goes on from where it stands.
                running = None
                try:
                    from rq import get_current_job
                except ImportError:  # run outside RQ's work horse: a try
                    pass
                else:
                    running = get_current_job()
                if running is not None:
                    running.meta["paused"] = True
                    running.save_meta()
                told.write(f"{now()} paused\n")
                paused = True
    finally:
        # However it ended, its log is kept compressed from here on.
        log = compressed(log)
    if paused:
        raise RuntimeError(f"{task['name']} paused: resume queues it again ({log})")
    if code:
        raise RuntimeError(f"{task['name']} exited {code}: {log}")
    return {"exit": code, "log": str(log), "commit": git(where, "rev-parse", "HEAD")}


def connection() -> Any:
    from redis import Redis

    return Redis.from_url(redis_url())


def add(args: argparse.Namespace) -> None:
    from rq import Queue
    from rq.job import Dependency

    command = shlex.join(args.command) if len(args.command) > 1 else "".join(args.command)
    commit = git(checkout(), "rev-parse", "--verify", f"{args.commit}^{{commit}}")
    task = task_from(args.name, commit, args.hours, args.priority, args.env, command)
    queue = Queue(queues()[task["priority"]], connection=connection())
    job = queue.enqueue(
        "luna_queue.run",
        task,
        job_id=f"{task['name']}-{uuid.uuid4().hex[:6]}",
        description=f"{task['name']} at {commit[:8]}",
        job_timeout=timeout_of(task),
        result_ttl=FINISHED_DAYS * 86400,
        failure_ttl=FAILED_DAYS * 86400,
        depends_on=Dependency(jobs=args.after, enqueue_at_front=True) if args.after else None,
    )
    print(job.id)


def listed(_: argparse.Namespace) -> None:
    from rq import Queue
    from rq.job import Job
    from rq.registry import (
        DeferredJobRegistry,
        FailedJobRegistry,
        FinishedJobRegistry,
        StartedJobRegistry,
    )
    from rq.suspension import is_suspended

    redis = connection()
    if stop_file().exists() or is_suspended(redis):
        print("Paused: no task begins until resume.")
    for priority, name in queues().items():
        queue = Queue(name, connection=redis)
        kinds = (
            ("running", StartedJobRegistry(queue=queue).get_job_ids()),
            ("queued", queue.get_job_ids()),
            ("waiting", DeferredJobRegistry(queue=queue).get_job_ids()),
            ("failed", FailedJobRegistry(queue=queue).get_job_ids()),
            ("finished", FinishedJobRegistry(queue=queue).get_job_ids()[-10:]),
        )
        print(f"{priority}:")
        for kind, ids in kinds:
            for job in Job.fetch_many(ids, connection=redis):
                if job is None:
                    continue
                task = job.args[0] if job.args else {}
                when = job.ended_at or job.started_at or job.enqueued_at
                told = f"{when.astimezone():%Y-%m-%d %H:%M}" if when else ""
                print(
                    f"  {kind:<9} {job.id:<28} {task.get('hours', 0):>4g} h  "
                    f"{job.description}  {told}"
                )


def log(args: argparse.Namespace) -> None:
    """The end of a task's log: of LOG while the task runs, of LOG.zst once it
    has ended (`compressed`)."""
    path = logs() / f"{args.job}.log"
    kept = path.with_name(path.name + ".zst")
    if path.is_file():
        with path.open(encoding="utf8", errors="replace") as lines:
            end = collections.deque(lines, maxlen=args.lines)
    elif kept.is_file():
        with subprocess.Popen(
            ["zstd", "-dcq", str(kept)],
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
            errors="replace",
        ) as reading:
            assert reading.stdout is not None
            end = collections.deque(reading.stdout, maxlen=args.lines)
        path = kept
    else:
        raise SystemExit(f"No log at {path}")
    told = "".join(end)
    print(path)
    print(told, end="" if told.endswith("\n") else "\n")


def cancel(args: argparse.Namespace) -> None:
    from rq.command import send_stop_job_command
    from rq.job import Job

    redis = connection()
    job = Job.fetch(args.job, connection=redis)
    if job.get_status() == "started":
        # The horse first, which stops the command as it does at a timeout:
        # the worker's stop kills their process group outright, so that the
        # command cannot stop what it runs in groups of its own
        # (experiments/commands/at-once.sh). That stop is for a task that
        # does not end when told.
        if told_to_stop(job.id):
            waited = 0
            while job.get_status(refresh=True) == "started" and waited < STOP_SECONDS:
                time.sleep(1)
                waited += 1
        if job.get_status(refresh=True) == "started":
            send_stop_job_command(redis, job.id)
        print(f"{job.id}: stopped")
    else:
        job.cancel()
        print(f"{job.id}: cancelled")


def requeue(args: argparse.Namespace) -> None:
    from rq.job import Job

    job = Job.fetch(args.job, connection=connection())
    job.requeue()
    print(f"{job.id}: queued again")


def running_jobs(redis: Any) -> list[str]:
    """The jobs that run, of every priority."""
    from rq import Queue
    from rq.registry import StartedJobRegistry

    return [
        job
        for name in queues().values()
        for job in StartedJobRegistry(queue=Queue(name, connection=redis)).get_job_ids()
    ]


def pause(_: argparse.Namespace) -> None:
    """The task running asked to stop where its scripts stop, at the end of an
    update, and no other begun until `resume`."""
    from rq.suspension import suspend

    redis = connection()
    stop_file().touch()
    suspend(redis)
    going = running_jobs(redis)
    if going:
        print(
            f"Paused: {', '.join(going)} stops at the end of its update (list says when it "
            "has); no task begins until resume."
        )
    else:
        print("Paused: no task begins until resume.")


def resume(_: argparse.Namespace) -> None:
    """The tasks a pause stopped queued again, each first of its priority, and
    the queue going again. Not while the task asked to stop is still stopping:
    its trainings might go on without the file, its job be taken as done."""
    from rq import Queue
    from rq.job import Job
    from rq.registry import FailedJobRegistry
    from rq.suspension import resume as resumed

    redis = connection()
    going = running_jobs(redis)
    if stop_file().exists() and going:
        raise SystemExit(f"{', '.join(going)} is stopping: resume once it has (list says when)")
    stop_file().unlink(missing_ok=True)
    for name in queues().values():
        registry = FailedJobRegistry(queue=Queue(name, connection=redis))
        for job in Job.fetch_many(registry.get_job_ids(), connection=redis):
            if job is None or not job.meta.get("paused"):
                continue
            job.meta.pop("paused")
            job.save_meta()
            registry.requeue(job, at_front=True)
            print(f"{job.id}: queued again, first")
    resumed(redis)
    print("Going again.")


def settings(_: argparse.Namespace) -> None:
    """What a task that began now would be given by the machine's settings."""
    told, mode = settings_now()
    print(f"By {mode} ({place() / 'settings'}):")
    for name, value in told.items():
        print(f"  {name}={value}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="what", required=True)
    adding = commands.add_parser("add", help="queue a task")
    adding.add_argument("name")
    adding.add_argument("--commit", required=True, help="the commit to run it at, on luna")
    adding.add_argument("--hours", type=float, required=True, help="how long it takes")
    adding.add_argument("--priority", choices=PRIORITIES, default="low")
    adding.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    adding.add_argument(
        "--after",
        action="append",
        default=[],
        metavar="JOB",
        help="a task to finish first, as the part of the same work before it",
    )
    adding.set_defaults(handled=add)
    commands.add_parser("list", help="the tasks of each priority").set_defaults(handled=listed)
    logged = commands.add_parser("log", help="the end of a task's log")
    logged.add_argument("job")
    logged.add_argument("--lines", type=int, default=40)
    logged.set_defaults(handled=log)
    for name, handled, told in (
        ("cancel", cancel, "take a task out of the queue, or stop it running"),
        ("requeue", requeue, "queue a failed or stopped task again"),
    ):
        named = commands.add_parser(name, help=told)
        named.add_argument("job")
        named.set_defaults(handled=handled)
    for name, handled, told in (
        ("pause", pause, "the task running stops at the end of its update, no other begins"),
        ("resume", resume, "the task a pause stopped queued again, first, and the queue going"),
        ("settings", settings, "what a task beginning now is given by the machine's settings"),
    ):
        commands.add_parser(name, help=told).set_defaults(handled=handled)
    given = list(sys.argv[1:] if argv is None else argv)
    # What a task runs comes after --, its options before.
    command = given[given.index("--") + 1 :] if "--" in given else []
    args = parser.parse_args(given[: given.index("--")] if "--" in given else given)
    if args.what == "add":
        if not command:
            parser.error("add says what to run, after --")
        args.command = command
    args.handled(args)


if __name__ == "__main__":
    sys.exit(main())
