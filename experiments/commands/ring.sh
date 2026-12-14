#!/usr/bin/env bash
# One learner made by OF runs of one recipe that make their passes in turn
# (ygo_training/ring.py): RUN/r0 to RUN/r$((OF - 1)), launched together on one machine,
# through MPS on a card (experiments/commands/at-once.sh). The last run's checkpoints
# are the learner's: after N updates of each run, model-(FIRST + N - 1) of
# RUN/r$((OF - 1)) is the learner after N x OF passes, of N x OF x the recipe's duels.
# Run from the repository root.
#
# The arguments are the training's (`train`), given to every run: the recipe. The
# launcher adds each run's folder, its training seed (TRAIN_SEED + its place), its place
# in the ring, the folder the ring shares for this launch (under /dev/shm, removed when
# it ends), the checkpoints it keeps (the learner one every STEP and its latest, the
# others their latest), and how many updates it makes: up to UPDATES of each run.
#
# A ring with no checkpoint begins: from START where it names a checkpoint, at RATE
# (`--resume START --resume-learning-rate RATE`), or from nothing, every run from the
# network of TRAIN_SEED (`--init-seed`) while it plays its own duels. One that has some goes
# on from the learner's latest, every run of it (`--continue --ring-learner`), until it
# has made UPDATES; each launch is one part, as the queue's jobs are. Its runs stand at
# the same update after every launch, ended or stopped: asked to stop (STOP_FILE, `train
# --stop-file`), the ring stops after the round its first run was asked in. A launch that
# failed (a run's error, Ctrl-C) can leave them at different updates: it is then refused
# here, and they are brought to the same update by hand.
#
# With AHEAD=1, the default, a run works out its update's samples, and what any frozen
# networks answer at them, while it waits its turn (`train --ring-ahead`).
#
# With NEW_PINS=1, a ring that goes on does so across a move of the pins (`train
# --new-pins`), for a move whose duels are the old ones: a ring made at an older commit, on
# another machine (the dials' ACH arm, from the CUDA machine to the development machine on
# 2026-12-14). Each run keeps the move with it.
#
#   OF=4 RUN=runs/gen-3/ring UPDATES=320 bash experiments/commands/ring.sh \
#     --device cuda --learner DECKS --duels 520 --eval-every 0 ...
set -euo pipefail
OF=${OF:?OF is how many runs make the ring}
RUN=${RUN:?RUN is the folder of the ring s runs}
UPDATES=${UPDATES:?UPDATES is how many updates each run of the ring makes in all}
DEVICE=${DEVICE:-cuda}
STEP=${STEP:-60}
START=${START:-}
RATE=${RATE:-1e-4}
SEED=${SEED:-2012}
TRAIN_SEED=${TRAIN_SEED:-$SEED}
AHEAD=${AHEAD:-1}
NEW_PINS=${NEW_PINS:-}
STOP_FILE=${STOP_FILE:-}
LOGS=${LOGS:-$RUN/logs}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
if ! [[ "$OF" =~ ^[0-9]+$ ]] || ((OF < 2)); then
  echo "A ring is of two runs at least, not OF=$OF" >&2
  exit 1
fi
learner=$RUN/r$((OF - 1))

# latest RUN: the version of the run's latest checkpoint, or nothing.
latest() {
  local found
  found=$(ls "$1"/checkpoints/model-*.pt 2> /dev/null | sort | tail -1)
  [ -z "$found" ] || echo $((10#$(basename "$found" .pt | sed 's/^model-//')))
}

begun=()
any=
for ((place = 0; place < OF; place++)); do
  begun+=("$(latest "$RUN/r$place")")
  any=$any${begun[$place]}
done
first=()
made=0
if [ -n "$any" ]; then
  for ((place = 0; place < OF; place++)); do
    if [ "${begun[$place]}" != "${begun[$((OF - 1))]}" ]; then
      echo "The runs of the ring stand at different updates: ${begun[*]} (RUN/r0 onwards)" >&2
      exit 1
    fi
  done
  origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$learner/run.json")
  made=$((begun[OF - 1] - origin + 1))
  first=(--continue --ring-learner "$learner")
  [ -z "$NEW_PINS" ] || first+=(--new-pins)
elif [ -n "$START" ]; then
  first=(--resume "$START" --resume-learning-rate "$RATE")
fi
left=$((UPDATES - made))
if ((left <= 0)); then
  echo "$(date +%H:%M) The ring $RUN has made its $UPDATES updates"
  exit 0
fi
if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
  echo "$(date +%H:%M) The ring $RUN does not begin: asked to stop ($STOP_FILE)"
  exit 0
fi

# The folder the ring shares, a new one each launch: one left by a launch that did not
# end is removed, once no run uses it.
shared_root=/dev/shm/ygo-ring/$(printf '%s' "$(realpath -m "$RUN")" | sha1sum | cut -c1-12)
if [ -d "$shared_root" ]; then
  if pgrep -f -- "--ring-dir $shared_root/" > /dev/null; then
    echo "Runs of the ring $RUN are going already" >&2
    exit 1
  fi
  rm -rf "$shared_root"
fi
shared=$shared_root/$(date +%s)
mkdir -p "$shared"

AT_ONCE=$OF
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"
echo "$(date +%H:%M) The ring $RUN: $OF runs, $made updates made, $left to make (${first[*]:-from nothing})"
for ((place = 0; place < OF; place++)); do
  keep=1000000000
  ((place < OF - 1)) || keep=$STEP
  ring=(--ring-of "$OF" --ring-replica "$place" --ring-dir "$shared/")
  [ "$AHEAD" = 0 ] || ring+=(--ring-ahead)
  [ -z "$STOP_FILE" ] || ring+=(--stop-file "$STOP_FILE")
  at_once "r$place" "${python[@]}" -m ygo_training train --device "$DEVICE" "$@" \
    --run "$RUN/r$place" --training-seed $((TRAIN_SEED + place)) --init-seed "$TRAIN_SEED" "${ring[@]}" \
    --keep-checkpoints "$keep" "${first[@]}" --updates "$left"
done
status=0
all_done || status=$?
rm -rf "$shared"
rmdir "$shared_root" 2> /dev/null || true
exit $status
