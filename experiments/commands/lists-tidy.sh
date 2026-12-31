#!/usr/bin/env bash
# The correction for waste on gen 3's lists (experiments/2026-12-30-a-correction-for-waste.md): whether
# what it does on goat's twelve lists (experiments/commands/goat-tidy.sh) it does on the tournament lists
# of 2011, with the network of the newest design. Run from the repository root, a job of the queue.
#
# The run of DESIGN from nothing (experiments/commands/from-nothing-changes.sh) gone on with for LAST
# updates from START, its network after 4,000, with a SHARE of its decisions checked for waste and the
# sure pairs taught at WEIGHT transactions each. What it is read beside is that run's own networks,
# trained as long without it. PARTS names what is made, in its order:
#
# run. The run, into RUNS.
# measure. After each of POINTS on the lists against batch seven, as every arm of that run's record; and
#   against each network BESIDE names, NAME=CHECKPOINT, on the same games of each of SEEDS
#   (OUT/POINT/NAME-SEED.json).
# search. What the network search finds in GAMES of its duels against itself after LAST, and in those of
#   each network SEARCHED names, on the same deals (OUT/POINT/own and OUT/NAME); once more on the deals
#   of each other of SEARCH_SEEDS (OUT/POINT/own-SEED).
#
# CHANGE names another change of experiments/commands/changes.sh in the correction's place, and nothing
# else is another (experiments/commands/lists-pushed.sh).
#
# What is there already is not made again. Asked to stop (STOP_FILE, a queue's pause), the run stops at
# the end of an update and goes on from there, and no measure or search is begun.
set -euo pipefail
START=${START:?START is the network the run begins from}
DESIGN=${DESIGN:-muon+reading+full}
SHARE=${SHARE:-0.03}
CHANGE=${CHANGE:-tidy-$SHARE}
WEIGHT=${WEIGHT:-10}
SEED=${SEED:-2016}
LAST=${LAST:-2000}
POINTS=${POINTS:-1000 2000}
BESIDE=${BESIDE:-}
SEARCHED=${SEARCHED:-}
SEEDS=${SEEDS:-2012 2013}
GAMES=${GAMES:-600}
SEARCH_SEEDS=${SEARCH_SEEDS:-7100}
PARTS=${PARTS:-run measure search}
RUNS=${RUNS:-runs/gen-3/tidy-lists}
OUT=${OUT:-analysis/gen-3/tidy-lists}
SUITES=${SUITES:-analysis/gen-3/from-nothing/suites}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
DEVICE=${DEVICE:-cuda}
MEASURE_THREADS=${MEASURE_THREADS:-16}
OF=${OF:-4}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
name=$DESIGN+$CHANGE
run=$RUNS/$name/seed-$SEED
out=$OUT/$name/seed-$SEED

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# checkpoint POINT: the learner's after POINT updates, counted from START.
checkpoint() {
  local learner=$run/r$((OF - 1)) origin
  origin=$("${python[@]}" -c \
    'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' "$learner/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + $1 / OF - 1))
}

made=
for part in run measure; do
  [[ " $PARTS " != *" $part "* ]] || made="$made $part"
done
if [ -n "$made" ]; then
  env CHANGES="$name" TIDY_WEIGHT="$WEIGHT" PARTS="${made# }" SEED="$SEED" START="$START" \
    LAST="$LAST" POINTS="$POINTS" RUNS="$RUNS" OUT="$OUT" LISTS="$LISTS" SUITES="$SUITES" OF="$OF" \
    DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing-changes.sh"
fi

if [[ " $PARTS " == *" measure "* ]]; then
  for point in $POINTS; do
    network=$(checkpoint "$point")
    [ -f "$network" ] || break
    for other in $BESIDE; do
      for seed in $SEEDS; do
        ! asked || break 3
        at=$out/$point/${other%%=*}-$seed
        [ ! -f "$at.json" ] || continue
        mkdir -p "$(dirname "$at")"
        if ! YGO_EXTRA_DECKS=$LISTS "${python[@]}" -m ygo_training evaluate-suite "$network" \
          --opponent-checkpoint "${other#*=}" --together --device "$DEVICE" --workers 24 \
          --pool-threads "$MEASURE_THREADS" --pool-slots 64 --seed "$seed" \
          --suite "$SUITES/lists.json" --output "$at.json.part" > "$at.log" 2>&1; then
          echo "The measure of $at.json failed:" >&2
          tail -n 20 "$at.log" >&2
          exit 1
        fi
        mv "$at.json.part" "$at.json"
        echo "$(date +%H:%M) $at.json"
      done
    done
  done
fi

if [[ " $PARTS " == *" search "* ]]; then
  network=$(checkpoint "$LAST")
  for seed in $SEARCH_SEEDS; do
    for other in "$LAST/own=$network" $SEARCHED; do
      ! asked || break 2
      [ -f "${other#*=}" ] || continue
      at=$out/${other%%=*}
      [ "$seed" = 7100 ] || at=$at-$seed
      env CHECKPOINT="${other#*=}" OUT="$at" LISTS="$LISTS" GAMES="$GAMES" SEED="$seed" \
        DEVICE="$DEVICE" PYTHON="$PYTHON" bash "$here/own-duels.sh"
    done
  done
fi
