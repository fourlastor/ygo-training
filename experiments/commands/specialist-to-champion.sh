#!/usr/bin/env bash
# A specialist of one pairing trained on as a champion of its deck
# (experiments/2026-12-26-a-specialist-made-a-champion.md). Run from the repository root, a job of
# the queue. PARTS names what is made, in its order:
#
# run. Two champions of DECK, by self-play against every list of LISTS, each kind by the square
# root of its lists, to LAST updates of the learner: `specialist`, begun from SPECIALIST, and
# `plain`, begun from PLAIN, the network the specialist was made from. Alike in all else
# (experiments/commands/from-nothing.sh, a ring of OF runs), into RUNS/ARM. A checkpoint every
# 100 updates.
#
# measure. Each at its first choice at its start (0) and at POINTS, VICTIM at its first choice in
# the other seat, a network neither has met: DECK against OTHER, the specialist's pairing, against
# each list of the kinds NEAR, OTHER's own, and against each other list, the same deals for all,
# into OUT/ARM/POINT.json, AT_ONCE at a time.
#
# report. tools/specialist_to_champion_report.py over them, into OUT/report.txt.
#
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from
# there when started again.
#
#   bash experiments/commands/specialist-to-champion.sh
set -euo pipefail
PARTS=${PARTS:-run measure report}
DECK=${DECK:-zombie}
OTHER=${OTHER:-lightsworn}
NEAR=${NEAR:-9}
SPECIALIST=${SPECIALIST:-runs/gen-3/exploiters-from-the-network/itself/$DECK-vs-$OTHER/checkpoints/model-04239.pt}
PLAIN=${PLAIN:-runs/gen-3/from-nothing/seed-2016/r3/checkpoints/model-03999.pt}
VICTIM=${VICTIM:-runs/gen-3/from-nothing/dials/both/seed-2016/r3/checkpoints/model-03999.pt}
RUNS=${RUNS:-runs/gen-3/specialist-to-champion/$DECK}
OUT=${OUT:-analysis/gen-3/specialist-to-champion/$DECK}
LOGS=${LOGS:-$OUT/logs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
# The networks' own bonus, so that nothing of their training changes but whom they meet.
NETWORK=${NETWORK:---entropy-coefficient 0.01}
SEED=${SEED:-2016}
OF=${OF:-4}
LAST=${LAST:-1000}
POINTS=${POINTS:-100 200 500 1000}
# A run's updates between kept checkpoints: a divisor of where each arm begins (4,240 and 4,000), as
# its past selves must be among them.
STEP=${STEP:-5}
GAMES=${GAMES:-4096}
EACH=${EACH:-80 8}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
SUITE_SEED=${SUITE_SEED:-2012}
AT_ONCE=${AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-64}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
for file in "$SPECIALIST" "$PLAIN" "$VICTIM" "$KINDS"; do
  [ -f "$file" ] || { echo "Missing $file" >&2; exit 1; }
done
mkdir -p "$RUNS" "$OUT" "$LOGS"

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# start ARM: the network an arm begins from.
start() {
  if [ "$1" = specialist ]; then echo "$SPECIALIST"; else echo "$PLAIN"; fi
}

if [[ " $PARTS " == *" run "* ]]; then
  "${python[@]}" tools/specialist_to_champion_report.py weights "$KINDS" "$DECK" \
    --output "$RUNS/weights.json"
  decks=$DECK,$(cd "$LISTS" && ls tl-*.ydk | sed 's/\.ydk$//' | paste -sd, -)
  for arm in specialist plain; do
    ! asked || exit 0
    echo "$(date +%H:%M) $DECK, $arm, begun from $(start "$arm")"
    env PARTS=run SEED="$SEED" LAST="$LAST" POINTS="$LAST" STEP="$STEP" START="$(start "$arm")" \
      WEIGHTS="$RUNS/weights.json" LEARNERS="$decks" NETWORK="$NETWORK" RUN="$RUNS/$arm" \
      OUT="$OUT/$arm" LOGS="$LOGS/$arm" LISTS="$LISTS" UNSEEN= OF="$OF" THREADS="$THREADS" \
      WORKERS="$WORKERS" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" \
      bash "$here/from-nothing.sh"
  done
fi

# checkpoint ARM POINT: an arm's network after POINT updates, its start at 0.
checkpoint() {
  local learner=$RUNS/$1/r$((OF - 1)) origin
  if ((OF == 1)); then learner=$RUNS/$1; fi
  if (($2 == 0)); then
    start "$1"
    return
  fi
  origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$learner/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + $2 / OF - 1))
}

failed() {
  grep -q '"error_type"' "$1"
}

playing() {
  mkdir -p "$(dirname "$1")"
  "${python[@]}" -m ygo_training evaluate-suite "$2" --opponent-checkpoint "$VICTIM" --together \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --seed "$SUITE_SEED" --suite "$OUT/suite.json" \
    --output "$1.part" > /dev/null
  if failed "$1.part"; then
    echo "A case of $1 failed: $1.part" >&2
    return 1
  fi
  mv "$1.part" "$1"
  echo "$(date +%H:%M) $1"
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  export YGO_EXTRA_DECKS=$LISTS
  # shellcheck disable=SC2086 # the kinds and the two numbers of games, one word each
  "${python[@]}" tools/specialist_to_champion_report.py suite "$KINDS" "$DECK" "$OTHER" \
    --near $NEAR --games "$GAMES" --each $EACH --output "$OUT/suite.json"
  for point in 0 $POINTS; do
    for arm in specialist plain; do
      network=$(checkpoint "$arm" "$point")
      if [ ! -f "$network" ]; then
        echo "$arm: $point updates are not made yet"
      elif [ ! -f "$OUT/$arm/$point.json" ]; then
        at_once "$arm-$point" playing "$OUT/$arm/$point.json" "$network"
      fi
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  # shellcheck disable=SC2086 # the points, one word each
  "${python[@]}" tools/specialist_to_champion_report.py report "$OUT" --points $POINTS
fi
