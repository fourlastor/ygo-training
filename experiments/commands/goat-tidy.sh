#!/usr/bin/env bash
# Whether a network taught the tidier of two answers, told by what each leaves as the turn ends,
# wastes less and plays better for it (experiments/2026-12-30-a-correction-for-waste.md). Run from the
# repository root, a job of the queue.
#
# The goat recipe (experiments/commands/goat.sh) gone on with for LAST updates from START, the first
# goat network where its large mistakes stop falling, with a SHARE of its decisions checked for waste
# (`train --tidy-share`): the MOST likeliest answers of each played on to the end of the turn, a pair of
# which one leaves more played again in WORLDS other worlds, and the pairs that are sure taught at WEIGHT
# transactions each.
#
# It is measured at POINTS against the generic pilot and against the networks BESIDE names, and at
# LAST its duels against itself are searched, into OUT. What is there already is not made again.
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from there.
set -euo pipefail
START=${START:?START is the network the run begins from}
SHARE=${SHARE:?SHARE is the share of its decisions checked}
WEIGHT=${WEIGHT:?WEIGHT is what a pair counts for, in transactions}
MOST=${MOST:-4}
WORLDS=${WORLDS:-4}
RUN=${RUN:-runs/gen-3/goat/tidy}
OUT=${OUT:-analysis/gen-3/goat/tidy}
LAST=${LAST:-2000}
POINTS=${POINTS:-500 1000 2000}
STEP=${STEP:-25}
PARTS=${PARTS:-run measure search}
NETWORK=${NETWORK:---entropy-coefficient 0.03 --optimizer muon}
here=$(dirname "${BASH_SOURCE[0]}")

exec env PARTS="$PARTS" START="$START" RUN="$RUN" OUT="$OUT" LAST="$LAST" POINTS="$POINTS" \
  SEARCHED="$LAST" STEP="$STEP" \
  NETWORK="$NETWORK --tidy-share $SHARE --tidy-weight $WEIGHT --tidy-most $MOST --tidy-worlds $WORLDS" \
  bash "$here/goat.sh"
