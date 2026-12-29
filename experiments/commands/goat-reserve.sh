#!/usr/bin/env bash
# Whether a credit for the cards a seat keeps through a duel gives another way of playing
# (experiments/2026-12-29-a-credit-for-cards-kept.md). Run from the repository root, a job of the
# queue.
#
# Each of ARMS is the goat recipe (experiments/commands/goat.sh) gone on with for LAST updates from
# START, the first goat network where its large mistakes stop falling, with WEIGHT of a duel's reward
# no longer its result but what a seat kept (`train --reserve-weight`), CARDS of them a whole one:
#
# hand. The cards in its hand as each of its turns ended.
# lead. How many more than the other player it had then, in the hand and on the field.
#
# Each is measured at POINTS against the generic pilot and against the networks BESIDE names, and at
# LAST its duels against itself are searched, into OUT/ARM. What is there already is not made again.
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from there.
set -euo pipefail
START=${START:?START is the network the arms begin from}
ARMS=${ARMS:-hand lead}
WEIGHT=${WEIGHT:-0.2}
CARDS=${CARDS:-3}
RUNS=${RUNS:-runs/gen-3/goat/reserve}
OUT=${OUT:-analysis/gen-3/goat/reserve}
LAST=${LAST:-2000}
POINTS=${POINTS:-500 1000 2000}
STEP=${STEP:-25}
PARTS=${PARTS:-run measure search}
NETWORK=${NETWORK:---entropy-coefficient 0.03 --optimizer muon}
STOP_FILE=${STOP_FILE:-}
here=$(dirname "${BASH_SOURCE[0]}")

for arm in $ARMS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    break
  fi
  env PARTS="$PARTS" START="$START" RUN="$RUNS/$arm" OUT="$OUT/$arm" LAST="$LAST" POINTS="$POINTS" \
    SEARCHED="$LAST" STEP="$STEP" STOP_FILE="$STOP_FILE" \
    NETWORK="$NETWORK --reserve-weight $WEIGHT --reserve-of $arm --reserve-cards $CARDS" \
    bash "$here/goat.sh"
done
