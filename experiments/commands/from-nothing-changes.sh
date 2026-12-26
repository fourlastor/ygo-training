#!/usr/bin/env bash
# What makes a network learn faster? One change at a time to gen 3's recipe from nothing, for its
# first updates (experiments/2026-12-26-what-learns-faster.md): the arm `taken` of
# experiments/commands/from-nothing-arms.sh, made again from the same network of SEED on the same
# lists and deals with the change, and read beside it at the same updates on the same deals. There a
# doubling of the duels is worth some seven points, for one or two to a champion: an hour's run says
# what a day's says of a champion. Run from the repository root, a job of the queue.
#
# CHANGES names the runs to make, one after another, each a change of
# experiments/commands/changes.sh or several joined by a plus (muon+thinned); `recipe` is none.
# PARTS: run, each to LAST updates as from-nothing.sh makes it; measure, its checkpoints after POINTS
# against batch seven on the tournament lists, two games a pairing (READINGS names from-nothing.sh's
# others). The runs in RUNS/CHANGE, what is read of them in OUT/CHANGE; made already, neither is made
# again, and with a larger LAST a run goes on. tools/learns_faster_report.py reads them.
#
#   CHANGES="muon muon-0.8" bash experiments/commands/from-nothing-changes.sh
set -euo pipefail
CHANGES=${CHANGES:?CHANGES names the changes to make, as muon or fast}
PARTS=${PARTS:-run measure}
SEED=${SEED:-2016}
LAST=${LAST:-1000}
POINTS=${POINTS:-500 1000}
READINGS=${READINGS:-lists}
RUNS=${RUNS:-runs/gen-3/what-learns-faster}
OUT=${OUT:-analysis/gen-3/what-learns-faster}
STOP_FILE=${STOP_FILE:-}
rate=${RATE:-1e-4}
MADE=0
here=$(dirname "${BASH_SOURCE[0]}")
# shellcheck source=experiments/commands/changes.sh
source "$here/changes.sh"

for name in $CHANGES; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $name does not begin"
    break
  fi
  # The recipe gen 3 takes, as from-nothing-arms.sh's `taken` at an ENTROPY of 0.03.
  NETWORK="--card-rows cards --member-values levels --effect-index kinds --seat-view kept"
  NETWORK="$NETWORK --entropy-coefficient 0.03"
  RATE=$rate
  MINIBATCH=512
  fewer_steps=1
  falls=
  if [ "$name" != recipe ]; then
    for change in ${name//+/ }; do
      if ! changed "$change"; then
        echo "No change is named $change" >&2
        exit 1
      fi
    done
  fi
  settle_rate
  echo "$(date +%H:%M) $name: a rate of $RATE, $NETWORK"
  env PARTS="$PARTS" SEED="$SEED" LAST="$LAST" POINTS="$POINTS" READINGS="$READINGS" \
    SAMPLED="$LAST" EXPLOIT_AT="$LAST" NETWORK="$NETWORK" RATE="$RATE" STOP_FILE="$STOP_FILE" \
    MINIBATCH="$MINIBATCH" \
    RUN="$RUNS/$name/seed-$SEED" OUT="$OUT/$name/seed-$SEED" LOGS="$OUT/$name/seed-$SEED/logs" \
    bash "$here/from-nothing.sh"
done
