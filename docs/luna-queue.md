# Luna's queue of tasks

Luna, the CUDA machine, runs one task at a time from a queue. When nothing
more pressing is asked for, it takes work given to it beforehand: a champion
of another deck, the next part of a long run. The development machine has a
queue of its own, the same queue put in place there
([below](#the-development-machines-queue)): each machine that trains runs
its own tasks, from its own queue.

- **What it is.** [RQ](https://python-rq.org) over Redis. Redis and RQ's
  dashboard run in Docker (`tools/queue/compose.yaml`), and come back with
  Docker after a restart, the queue with them. The tasks run on the host, by
  RQ's worker under a user service (`tools/queue/ygo-queue-worker.service`;
  linger is on, so it starts with luna): the GPU, the toolchain and the
  Python environment are the ones every run before used.
- **Where a task runs.** In luna's checkout, `~/ygo-training/ygo`, at the
  task's commit: the worker checks the commit out, updates the submodules to
  its pins, builds it (`cargo build --release`: a command never runs on the
  build of the task before, and a build that fails fails the task), and runs
  the task's command from the checkout's root, with its variables beside the
  worker's (`tools/queue/luna_queue.py`, `run`). What it
  writes goes where a run's results always go, to `runs/` and `analysis/`,
  which no commit tracks. A checkout with changes of its own to what it
  tracks is left alone, and the task fails. The checkout belongs to the
  worker: nothing is run there by hand while it works, and a commit reaches
  luna by a push to `critic-build`.
- **Priorities.** `high` and `low`. The worker takes the oldest task of
  `high` before any of `low`, so a task of high priority waits at most for
  the one running. A task of low priority runs 3 hours at most: longer work
  is split at its checkpoints into tasks that each go on from the one
  before, chained with `--after`, and a task of high priority can come
  between any two of them. A part is queued first once the one before it
  has ended, before the tasks queued meanwhile, so that a work is made to
  its end before the next begins: of lots queued together, each is made
  whole in turn, not every lot's first part first. The scripts of
  `experiments/commands/` go on from a run's last checkpoint, which is what
  a part needs.
- **Timeouts.** A task is stopped once it has run half again its hours and
  half an hour more, and fails. Stopping a task stops everything it started.
  Queued again, a run goes on from its last checkpoint.
- **Restarts.** A task running when luna stops fails, as abandoned, once
  the worker is back; queued again, it goes on from its last checkpoint.

## From here

The queue is used over ssh, with `luna-queue` where it was put in place:

```sh
ssh daniele@luna ygo-training/queue/luna-queue add champions-gishki \
  --commit 541482c7 --hours 2.5 --env RUNNING=gishki \
  -- bash experiments/commands/champions.sh
ssh daniele@luna ygo-training/queue/luna-queue list
ssh daniele@luna ygo-training/queue/luna-queue log champions-gishki-1a2b3c
ssh daniele@luna ygo-training/queue/luna-queue cancel champions-gishki-1a2b3c
ssh daniele@luna ygo-training/queue/luna-queue requeue champions-gishki-1a2b3c
```

- `add NAME --commit COMMIT --hours H [--priority low|high] [--env NAME=VALUE]
  [--after JOB] -- COMMAND...`: the commit must be on luna already; the
  command, after `--`, is run by `bash -c`. It prints the task's job, the
  name and a few letters more.
- `list`: by priority, the tasks running, queued (in their order), waiting
  for a task before them, failed, and the last ten finished.
- `log JOB`: the end of a task's log (`~/ygo-training/queue/logs/JOB.log`),
  which holds what it was told and everything it printed. Once the task has
  ended its log is kept compressed, `JOB.log.zst` (zstd, where the machine has
  it; a task queued again adds its own to the end): `log` reads either, and
  `zstdcat` the whole of one.
- `cancel JOB`: out of the queue, or stopped where it runs, with what its
  command runs at once: it returns when they are gone.
- `requeue JOB`: a failed or stopped task, queued again.
- `pause`: the task running asked to stop where its scripts stop, and no
  other begun. Every task is given `STOP_FILE`, the queue's stop file, which
  the scripts of `experiments/commands/` pass to their trainings (`train
  --stop-file`): each ends after the update it is making, its checkpoint
  written, and `at_once` begins no more. A task that ends while the queue
  is paused fails as paused.
- `resume`: the tasks a pause stopped queued again, each first of its
  priority, and the queue going again. Each goes on from where it stands, as
  a part of a long run does. Not while the task asked to stop is still
  stopping: `list` says when it has.
- `settings`: what a task beginning now is given by the machine's settings.

The dashboard, from here: `ssh -L 9181:127.0.0.1:9181 daniele@luna`, then
<http://localhost:9181>. Redis and the dashboard are reached from luna
alone.

## A machine's settings

A machine may give its tasks variables of its own, by the hour, in
`~/ygo-training/queue/settings` beside the queue (`luna_queue.settings_now`).
Each task reads them as it begins, and its own variables win:

```sh
# The development machine: four at once on the efficient cores by day, while
# the computer is used; six on every core by night.
NICE=19
THREADS=4
DAY_AT_ONCE=4
DAY_CORES=12-23
NIGHT_AT_ONCE=6
NIGHT_CORES=0-23
NIGHT=01:00-07:30
MODE=auto
```

- `NAME=VALUE` is given to every task; `DAY_NAME=VALUE` and
  `NIGHT_NAME=VALUE` to a task that begins by day or by night, in its place.
- `NIGHT` says when the night is (01:00-07:30 unless named; it may go past
  midnight). `MODE=day` or `MODE=night` holds the one whatever the hour.
- Two variables run the task rather than reach it: `CORES`, the processors
  it is pinned to (`taskset -c`), and `NICE`, its priority (`nice -n`).
- A task keeps what it was given as it began: one begun by day goes on by
  day's settings into the night. A task of low priority runs 3 hours at
  most, so the next takes the night's.

Luna has none: its tasks have the machine to themselves.

## The development machine's queue

The development machine runs the same queue, put in place on it
(`HOST= bash tools/queue/deploy.sh`), with these differences:

- **Its checkout**, `~/ygo-training/ygo`, is a worktree of the main checkout,
  so a commit made there reaches the queue with no push. Its submodules are
  filled from the main checkout's copies, through the network not at all:
  `YGO_QUEUE_SUBMODULES` in the worker's environment file,
  `~/ygo-training/queue/environment`, names the main checkout. Its `runs/`
  and `analysis/` are links to the main checkout's, so that a task finds
  what the runs before it made and what it makes is where it is read. Its
  build and its Python environment are its own.
- **Its settings** are the ones above: four at once on the efficient cores by
  day, six on every core by night, every task at the lowest priority.
- **It is used from here**, without ssh:
  `~/ygo-training/queue/luna-queue add NAME --commit COMMIT ...`, and the
  dashboard at <http://localhost:9181>.
- **Linger is off** unless turned on (`loginctl enable-linger`): the worker
  then runs while its user is logged in, and starts with the session.

## Putting it in place

```sh
bash tools/queue/deploy.sh            # Redis and the dashboard up, RQ, the service
START=1 bash tools/queue/deploy.sh    # and the worker started
HOST= bash tools/queue/deploy.sh      # on this machine
```

It copies the queue's files to `~/ygo-training/queue` on luna (or the machine
HOST names; this one with HOST empty), outside the checkout the tasks move
from commit to commit, starts Redis and the dashboard in Docker, installs RQ
in a virtual environment of its own there where it lacks its version, and
installs the worker's user service. The machine's settings and the worker's
environment file are its own, and left as they are. Its versions are pinned: `redis:7.4.11-alpine`,
`cjlapao/rq-dashboard:0.9.0` and `rq` 2.12.0. To update the worker, put it in
place again and restart the service (`systemctl --user restart
ygo-queue-worker`) while no task runs: a restart stops the one running.
