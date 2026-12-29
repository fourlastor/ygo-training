#!/usr/bin/env bash
# What a network that sees the hidden cards is worth and how it plays, before it is anybody's opponent
# (experiments/2026-12-30-an-opponent-that-sees-the-cards.md). Run from the repository root, a job of the
# queue.
#
# Each of ARMS is START, a network of the goat recipe (experiments/commands/goat.sh), gone on with for LAST
# updates against START itself, which stays as it is in the other seat of every duel:
#
# sighted. It sees the hidden cards (`train --seat-view sighted`), begun from START's weights
# (tools/widen_checkpoint.py), written into RUNS/start.pt. It never plays where people do.
# blind. It is shown what every network is.
#
# Each is measured at POINTS against START, the generic pilot and the networks BESIDE names, into OUT/ARM.
# What is there already is not made again. Asked to stop (STOP_FILE, a queue's pause), it stops at the end of
# an update and goes on from there.
set -euo pipefail
START=${START:?START is the network the arms begin from and play against}
ARMS=${ARMS:-sighted blind}
RUNS=${RUNS:-runs/gen-3/goat/sees}
OUT=${OUT:-analysis/gen-3/goat/sees}
LAST=${LAST:-2000}
POINTS=${POINTS:-500 1000 2000}
STEP=${STEP:-25}
BESIDE=${BESIDE:-}
PARTS=${PARTS:-run measure}
NETWORK=${NETWORK:---entropy-coefficient 0.03 --optimizer muon}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")

for arm in $ARMS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    break
  fi
  case $arm in
    sighted)
      from=$RUNS/start.pt
      seen=(--seat-view sighted)
      if [ ! -f "$from" ]; then
        mkdir -p "$RUNS"
        "${python[@]}" tools/widen_checkpoint.py "$START" --seat-view sighted --output "$from.part"
        mv "$from.part" "$from"
      fi
      ;;
    blind)
      from=$START
      seen=()
      ;;
    *)
      echo "ARMS names no arm $arm" >&2
      exit 1
      ;;
  esac
  env PARTS="$PARTS" START="$from" HELD="$START" RUN="$RUNS/$arm" OUT="$OUT/$arm" LAST="$LAST" \
    POINTS="$POINTS" SEARCHED= STEP="$STEP" STOP_FILE="$STOP_FILE" BESIDE="held=$START $BESIDE" \
    NETWORK="$NETWORK ${seen[*]}" bash "$here/goat.sh"
done
