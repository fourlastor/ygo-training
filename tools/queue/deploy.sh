#!/usr/bin/env bash
# Puts a machine's queue of tasks in place (docs/luna-queue.md), from this
# checkout: the queue's files beside each other in PLACE on HOST, Redis and
# the dashboard up in Docker, RQ in a virtual environment of its own, and the
# worker's user service installed. HOST is luna unless named; HOST= (empty)
# puts it in place on this machine. The worker is started only with START=1:
# it takes the machine's checkout over, moving it from commit to commit. The
# machine's own files there, its settings and the worker's environment, are
# its own: this leaves them as they are.
#   bash tools/queue/deploy.sh
#   HOST= bash tools/queue/deploy.sh      on this machine
set -euo pipefail
HOST=${HOST-daniele@luna}
PLACE=${PLACE:-ygo-training/queue}
RQ_VERSION=${RQ_VERSION:-2.12.0}
START=${START:-0}
here=$(cd "$(dirname "$0")" && pwd)

# on COMMAND: COMMAND run on HOST, from its home.
on() {
  if [ -n "$HOST" ]; then
    ssh "$HOST" "$1"
  else
    (cd ~ && bash -c "$1")
  fi
}

# put FOLDER FILE...: the files copied to FOLDER (from HOST's home) on HOST.
put() {
  local folder=$1
  shift
  if [ -n "$HOST" ]; then
    scp -q "$@" "$HOST:$folder/"
  else
    cp "$@" ~/"$folder/"
  fi
}

where=${HOST:-this machine}
on "mkdir -p $PLACE/logs .config/systemd/user"
put "$PLACE" "$here/compose.yaml" "$here/luna_queue.py" "$here/luna-queue"
put .config/systemd/user "$here/ygo-queue-worker.service"
# RQ is put in only where the environment lacks its version.
on "cd $PLACE && chmod +x luna-queue && docker compose up -d \
  && { test -x venv/bin/python || ~/.local/bin/uv venv --quiet venv; } \
  && { venv/bin/python -c \"import importlib.metadata as m, sys; \
sys.exit(m.version('rq') != '$RQ_VERSION')\" 2> /dev/null \
    || ~/.local/bin/uv pip install --quiet --python venv/bin/python rq==$RQ_VERSION; } \
  && systemctl --user daemon-reload"
if [ "$START" = 1 ]; then
  on "systemctl --user enable --now ygo-queue-worker"
  echo "The queue is in place on $where, and its worker runs."
else
  echo "The queue is in place on $where; its worker starts with START=1 (or, there:" \
    "systemctl --user enable --now ygo-queue-worker)."
fi
