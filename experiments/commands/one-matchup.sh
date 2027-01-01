#!/usr/bin/env bash
# How far does a network go in one matchup? (experiments/2027-01-01-one-matchup-alone.md). The network START
# goes on for LAST updates with every duel between the lists MATCHUP names, both seats its own: with one
# list, that deck's mirror. Run from the repository root, a job of the queue.
#
# PARTS: run, CHANGE of experiments/commands/changes.sh (`muon+reading+full` is the recipe) into
# RUNS/CHANGE, its updates and points counted from START; measure, the network after each of POINTS
# against START with those lists, GAMES games on each of SEEDS, both seats going first
# (OUT/CHANGE/POINT-SEED.json). What is there already is not made again, and with a larger LAST a run goes
# on. Asked to stop (STOP_FILE, a queue's pause), the run stops at the end of an update, and no measure is
# begun.
#
#   START=preview.pt MATCHUP=tl-00009 bash experiments/commands/one-matchup.sh
set -euo pipefail
START=${START:?START is the network the run begins from}
MATCHUP=${MATCHUP:?MATCHUP names the lists that are played, apart by commas}
CHANGE=${CHANGE:-muon+reading+full}
SEED=${SEED:-2016}
LAST=${LAST:-4000}
POINTS=${POINTS:-250 500 1000 2000 4000}
STEP=${STEP:-25}
SEEDS=${SEEDS:-2012 2013}
GAMES=${GAMES:-4096}
PARTS=${PARTS:-run measure}
RUNS=${RUNS:-runs/gen-3/one-matchup/$MATCHUP}
OUT=${OUT:-analysis/gen-3/one-matchup/$MATCHUP}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
MEASURE_THREADS=${MEASURE_THREADS:-16}
SLOTS=${SLOTS:-64}
OF=${OF:-4}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")

if [[ " $PARTS " == *" run "* ]]; then
  env CHANGES="$CHANGE" PARTS=run LEARNERS="$MATCHUP" START="$START" SEED="$SEED" LAST="$LAST" \
    POINTS="$POINTS" STEP="$STEP" RUNS="$RUNS" OUT="$OUT" LISTS="$LISTS" OF="$OF" DEVICE="$DEVICE" \
    WORKERS="$WORKERS" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing-changes.sh"
fi

[[ " $PARTS " == *" measure "* ]] || exit 0
mkdir -p "$OUT/$CHANGE"
"${python[@]}" - "$MATCHUP" "$GAMES" "$OUT/suite.json" <<'PY'
import json, sys

lists, games = sys.argv[1].split(","), int(sys.argv[2])
cases = [
    {
        "name": f"{one}-{other}",
        "learner": one,
        "opponent": other,
        "opponent_policy": "checkpoint",
        "games": games,
    }
    for one in lists
    for other in lists
    if one != other or len(lists) == 1
]
json.dump({"name": "one-matchup", "primary": cases[0]["name"], "cases": cases}, open(sys.argv[3], "w"))
PY
learner=$RUNS/$CHANGE/seed-$SEED/r$((OF - 1))
origin=$("${python[@]}" -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' "$learner/run.json")
for point in $POINTS; do
  network=$learner/checkpoints/$(printf 'model-%05d.pt' $((origin + point / OF - 1)))
  [ -f "$network" ] || break
  for seed in $SEEDS; do
    if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then exit 0; fi
    at=$OUT/$CHANGE/$point-$seed
    [ ! -f "$at.json" ] || continue
    if ! YGO_EXTRA_DECKS=$LISTS "${python[@]}" -m ygo_training evaluate-suite "$network" \
      --opponent-checkpoint "$START" --together --device "$DEVICE" --workers "$WORKERS" \
      --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" --seed "$seed" --suite "$OUT/suite.json" \
      --output "$at.json.part" > "$at.log" 2>&1; then
      echo "The measure of $at.json failed:" >&2
      tail -n 20 "$at.log" >&2
      exit 1
    fi
    mv "$at.json.part" "$at.json"
    echo "$(date +%H:%M) $at.json"
  done
done
