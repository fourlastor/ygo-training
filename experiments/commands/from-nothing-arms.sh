#!/usr/bin/env bash
# The arms of the network's two by two from nothing (experiments/2026-12-12-width-and-card-rows.md):
# networks other than seed B's 7M of two halves, each made, read and exploited as
# experiments/commands/from-nothing.sh made seed B's, from the network of SEED, to LAST
# updates of the learner. ARMS names them:
#
#   16m        16M (embedding 192, hidden 384), a card's identity two halves
#   rows       7M, a card's identity a row of its own (`train --card-rows cards`)
#   16m-rows   16M, a row of its own
#
# PARTS names what is made, as from-nothing.sh's do, part by part: the run of every arm at
# once on the card, through one MPS server (experiments/commands/at-once.sh), each begun
# STAGGER seconds after the one before it (a launch's first update holds more of the card:
# 2.7 GB a run of 16M at its first, 2.1 GB at its passes after, measured on 2026-12-12), or
# with one arm through its ring's own; every other part arm by arm, each as
# from-nothing.sh makes it.
# An arm's runs, its readings and its exploiters' runs are its own: ARMS_RUNS/ARM/seed-SEED,
# ARMS_OUT/ARM/seed-SEED and ARMS_RUNS/ARM/exploit. The readings' suites, the exploiters'
# pairings and their suites are seed B's; the anchors are not made here. Every other setting
# is given to from-nothing.sh as it is given here (THREADS, AT_ONCE, HOURS, STOP_FILE...).
#
#   ARMS="16m rows" PARTS=run HOURS=3 bash experiments/commands/from-nothing-arms.sh
set -euo pipefail
ARMS=${ARMS:?ARMS names the arms, of 16m, rows and 16m-rows}
PARTS=${PARTS:-run measure exploit report}
SEED=${SEED:-2016}
LAST=${LAST:-16000}
ARMS_RUNS=${ARMS_RUNS:-runs/gen-3/from-nothing/arms}
ARMS_OUT=${ARMS_OUT:-analysis/gen-3/from-nothing/arms}
DEVICE=${DEVICE:-cuda}
STOP_FILE=${STOP_FILE:-}
STAGGER=${STAGGER:-180}
# The measures at a time of each arm's measure part, from-nothing.sh's.
MEASURES=${AT_ONCE:-4}
LOGS=$ARMS_OUT/logs
here=$(dirname "${BASH_SOURCE[0]}")
arms=()
for arm in $ARMS; do
  case $arm in
    16m | rows | 16m-rows) arms+=("$arm") ;;
    *)
      echo "An arm is 16m, rows or 16m-rows, not $arm" >&2
      exit 1
      ;;
  esac
done

# network ARM: the options of `train` that make its network.
network() {
  case $1 in
    16m) echo "--embedding-dim 192 --hidden-dim 384" ;;
    rows) echo "--card-rows cards" ;;
    16m-rows) echo "--embedding-dim 192 --hidden-dim 384 --card-rows cards" ;;
  esac
}

# arm ARM PART MPS: from-nothing.sh's PART of ARM, its ring through an MPS server of its own
# where MPS is 1, through the one it is given where 0.
arm() {
  env PARTS="$2" MPS="$3" SEED="$SEED" LAST="$LAST" NETWORK="$(network "$1")" \
    RUN="$ARMS_RUNS/$1/seed-$SEED" OUT="$ARMS_OUT/$1/seed-$SEED" \
    LOGS="$ARMS_OUT/$1/seed-$SEED/logs" EXPLOIT_RUNS="$ARMS_RUNS/$1/exploit" ANCHORS= \
    AT_ONCE="$MEASURES" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" bash "$here/from-nothing.sh"
}

AT_ONCE=${#arms[@]}
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"
for part in $PARTS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $part does not begin"
    break
  fi
  if [ "$part" = run ] && ((${#arms[@]} > 1)); then
    # Every arm's ring at once, through this script's server.
    for index in "${!arms[@]}"; do
      ((index == 0)) || sleep "$STAGGER"
      at_once "${arms[$index]}" arm "${arms[$index]}" run 0
    done
    all_done
  else
    for name in "${arms[@]}"; do
      echo "$(date +%H:%M) $name: $part"
      arm "$name" "$part" 1
    done
  fi
done
