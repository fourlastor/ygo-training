#!/usr/bin/env bash
# The distillation of every deck (experiments/2026-11-17-champions-distilled.md, its section
# "The distillation of every deck"): the champions of the 512 decks that take a learner's
# seat (TEACHERS_FILE, data/deck-clusters/batch-seven-teachers-512.json: the 256's in their
# order, then the rest by name; none of the 32 held out, nor game-0195 and game-0484, which
# fill the engine's memory), each its run's mean at 960 updates teaching its own deck's
# seats, every other decision held to batch seven's network. One student, on-policy as
# `16m` was, from batch seven's network four times as wide (`37m`, the start of
# `37m-record`): seed 2012, 520 duels an update, the 512 decks alone in the learner's seat and
# each alike, the other seat a deck of the pool by cluster; distillation alone at 1e-4,
# minibatches of 512, one pass; UPDATES updates, every teacher kept on the card (TRAIN_ARGS).
# Run from the repository root on the CUDA machine once every champion is measured, as
# experiments/commands/teachers-256.sh runs the 256's students. PARTS names what is made,
# in its order:
#
# teachers. TEACHERS_FILE where it is not there (tools/deck_clusters.py every).
#
# widen, before, run, measure. As experiments/commands/teachers-256.sh makes them: the
# student's start checked against its fingerprint, the champions' measures linked into
# BEFORE, the run to LAST in this job (a job of the queue is a part of it), and its measure
# at POINTS on a quarter of the games (experiments/2026-12-02-student-measure-budget.md):
# each deck 4 games against each deck met, the first four of its champion's measure's
# deals, no rest of the pool (every deck that takes a seat is taught) and, with
# HELD_LEARNERS=1, the decks held out in the learner's seat beside them, batch seven's
# network and the student 4 games against each deck met.
#
# report. The readings as fixed before it ran (tools/every_deck_report.py), against
# `37m-record` at 4,096 updates where its measures are (RECORD), into OUT/report.txt.
#
#   bash experiments/commands/teachers-512.sh
set -euo pipefail
PARTS=${PARTS:-teachers widen before run measure report}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
FIRST_TEACHERS=${FIRST_TEACHERS:-data/deck-clusters/batch-seven-teachers-256.json}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers-512.json}
ARMS=${ARMS:-37m}
UPDATES=${UPDATES:-8192}
LAST=${LAST:-$UPDATES}
POINTS=${POINTS:-4096 8192}
RUNS=${RUNS:-runs/gen2-students-512}
OUT=${OUT:-analysis/gen2-students-512}
BEFORE=${BEFORE:-$OUT/before}
TRAIN_ARGS=${TRAIN_ARGS:---resident-teachers 512}
MEASURE_GAMES=${MEASURE_GAMES:-4}
HELD_LEARNERS=${HELD_LEARNERS:-1}
RECORD=${RECORD:-analysis/gen2-students-256-record/37m}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")

if [[ " $PARTS " == *" teachers "* ]] && [ ! -f "$TEACHERS_FILE" ]; then
  "${python[@]}" tools/deck_clusters.py every "$CLUSTERS" --first "$FIRST_TEACHERS" \
    --output "$TEACHERS_FILE"
fi
# shellcheck disable=SC2086
rest=$(printf '%s\n' $PARTS | grep -vx 'teachers\|report' | tr '\n' ' ' || true)
if [ -n "${rest// /}" ]; then
  env TEACHERS_FILE="$TEACHERS_FILE" ARMS="$ARMS" UPDATES="$UPDATES" LAST="$LAST" \
    POINTS="$POINTS" RUNS="$RUNS" OUT="$OUT" BEFORE="$BEFORE" TRAIN_ARGS="$TRAIN_ARGS" \
    MEASURE_GAMES="$MEASURE_GAMES" REST_PER_CLUSTER=0 DRAWN_HELD_GAMES=0 \
    HELD_LEARNERS="$HELD_LEARNERS" PYTHON="$PYTHON" PARTS="$rest" bash "$here/teachers-256.sh"
fi

if [[ " $PARTS " == *" report "* ]]; then
  record=()
  [ ! -d "$RECORD" ] || record=(--record "$RECORD" --record-teachers "$FIRST_TEACHERS")
  for name in $ARMS; do
    # shellcheck disable=SC2086
    "${python[@]}" tools/every_deck_report.py "$TEACHERS_FILE" "$BEFORE" "$OUT/$name" \
      --points $POINTS "${record[@]}" --runs "$RUNS/$name" --output "$OUT/report-$name.json" |
      tee "$OUT/report-$name.txt"
  done
fi
