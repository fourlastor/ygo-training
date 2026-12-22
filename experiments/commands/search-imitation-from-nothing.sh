#!/usr/bin/env bash
# The search imitation from nothing (experiments/2026-12-21-search-imitation-from-nothing.md), as
# parts of experiments/commands/search-taught-start.sh: its branches `replayed` and `searched`
# begun from the initial weights of SEED's run, not from the trunk, each going through the
# searched games PASSES times, 500 of each update's 520 games, in their order each time, a
# checkpoint every BRANCH_STEP updates (a pass of the 20,000 games); their gate at GATE_POINTS,
# the first pass and each doubling of it to the last, with the branches from the trunk at their
# last checkpoint asked beside them (BRANCHED, their checkpoint BRANCHED_AT); then each measured
# at its last checkpoint. Every other setting is search-taught-start.sh's, given to it as it is
# given here (TEACHER, OUT, DEVICE, STOP_FILE...). Run from the repository root, a job of the queue:
#
#   THREADS=20 bash experiments/commands/search-imitation-from-nothing.sh
#
# AGAINST, the BRANCHES of another run of this command with as many passes, asks its students at
# every point in place of the branches from the trunk, as AGAINST_NAME-NAME-POINT: each of its
# pairs told, each student here less its own of the same name, and what the corrections teach here
# less what they teach there (experiments/commands/search-imitation-16m.sh gives it the rest).
#
# PARTS (default "students gate measured"): `students` makes the branches NAMES at once on this
# machine, THREADS shared between them, each one's output in READINGS/students/NAME.log; any other
# part is search-taught-start.sh's (`branches` makes them one after the other). Asked to stop
# (STOP_FILE), no part begins after the one running.
set -euo pipefail
cd "$(dirname "$0")/../.."
PARTS=${PARTS:-students gate measured}
THREADS=${THREADS:-24}
STOP_FILE=${STOP_FILE:-}
PASSES=${PASSES:-32}
BRANCH_STEP=${BRANCH_STEP:-40}
BRANCH_UPDATES=${BRANCH_UPDATES:-$((PASSES * BRANCH_STEP))}
# The branches from the trunk at their last checkpoint: the trunk's 600 updates and their 40.
BRANCHED=${BRANCHED:-runs/gen-3/search-taught/branches}
BRANCHED_AT=${BRANCHED_AT:-00639}
AGAINST=${AGAINST:-}
AGAINST_NAME=${AGAINST_NAME:-7m}
points=
for ((pass = 1; pass < PASSES; pass *= 2)); do
  points+="$((pass * BRANCH_STEP)) "
done
export FROM=nothing PASSES BRANCH_STEP BRANCH_UPDATES STOP_FILE
export BRANCHES=${BRANCHES:-runs/gen-3/search-taught/fresh}
export READINGS=${READINGS:-analysis/gen-3/search-taught/fresh}
export NAMES=${NAMES:-replayed searched}
export GATE_NAMES="replayed searched"
export GATE_POINTS=${GATE_POINTS:-$points$BRANCH_UPDATES}
if [ -z "$AGAINST" ]; then
  BESIDE="branched-replayed=$BRANCHED/replayed/checkpoints/model-$BRANCHED_AT.pt \
branched-searched=$BRANCHED/searched/checkpoints/model-$BRANCHED_AT.pt"
  BESIDE_PAIRS="searched-$BRANCH_UPDATES=branched-searched \
replayed-$BRANCH_UPDATES=branched-replayed"
  BETWEEN=
else
  BESIDE=
  BESIDE_PAIRS=
  BETWEEN=
  for point in $GATE_POINTS; do
    # Its students began from nothing too: the checkpoint after POINT updates is numbered POINT - 1.
    at=$(printf 'checkpoints/model-%05d.pt' $((point - 1)))
    there=$AGAINST_NAME-searched-$point=$AGAINST_NAME-replayed-$point
    BESIDE+="$AGAINST_NAME-replayed-$point=$AGAINST/replayed/$at "
    BESIDE+="$AGAINST_NAME-searched-$point=$AGAINST/searched/$at "
    BESIDE_PAIRS+="$there searched-$point=$AGAINST_NAME-searched-$point "
    BESIDE_PAIRS+="replayed-$point=$AGAINST_NAME-replayed-$point "
    BETWEEN+="searched-$point=replayed-$point:$there "
  done
fi
export BESIDE BESIDE_PAIRS BETWEEN

# students: the branches NAMES at once, the same games in the same order, THREADS shared.
students() {
  local name pids=() failed=0 count share
  count=$(wc -w <<< "$NAMES")
  share=$((THREADS / count))
  mkdir -p "$READINGS/students"
  for name in $NAMES; do
    echo "$(date '+%H:%M') $name begins on $share threads: tail -f $READINGS/students/$name.log"
    env PARTS=branches NAMES="$name" THREADS="$share" \
      bash experiments/commands/search-taught-start.sh > "$READINGS/students/$name.log" 2>&1 &
    pids+=($!)
  done
  for name in $NAMES; do
    wait "${pids[0]}" || failed=1
    pids=("${pids[@]:1}")
    echo "$(date '+%H:%M') $name is over"
    tail -n 2 "$READINGS/students/$name.log"
  done
  return "$failed"
}

for part in $PARTS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date '+%H:%M') Asked to stop ($STOP_FILE): $part does not begin"
    exit 0
  fi
  case $part in
    students) students ;;
    *) env PARTS="$part" THREADS="$THREADS" bash experiments/commands/search-taught-start.sh ;;
  esac
done
