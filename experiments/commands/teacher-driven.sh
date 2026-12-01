#!/usr/bin/env bash
# Distillation on the teachers' duels (experiments/2026-12-01-teacher-driven-distillation.md):
# the student of sixteen teachers, the control (experiments/commands/many-teachers.sh, its
# distill part; its measures in CONTROL), made again with each decision of its duels answered
# by the network the decision is held to (`train --frozen-play`): at that network's first
# choice (`first`), and drawing at the run's temperature by the decision's own seed
# (`drawn`). The arms of ARMS go at once through MPS (experiments/commands/at-once.sh), each
# with THREADS threads; everything else is the control's. Run from the repository root.
# PARTS names what is made, in its order:
#
# before. The champions' measures (MEASURED) linked as the distillation reads them, into
# BEFORE (many-teachers.sh, its before part).
#
# run. Each arm's student, UPDATES updates, a checkpoint every STEP, each going on from its
# last checkpoint where it stops (experiments/commands/champions-distilled.sh).
#
# measure. Each arm's checkpoint at each of POINTS on the control's deals: the sixteen decks'
# suites (BEFORE), and the control's sixteen decks of the rest, their suites and the start's
# games there linked from CONTROL; MEASURE_AT_ONCE at a time; then the arm's own report
# (tools/deck_clusters.py distilled-report).
#
# report. tools/teacher_driven_report.py: each arm against the control and the arms against
# each other, paired deck by deck on the same deals, into OUT/report.txt.
#
#   nice -n 19 ionice -c 3 bash experiments/commands/teacher-driven.sh
set -euo pipefail
PARTS=${PARTS:-before run measure report}
ARMS=${ARMS:-first drawn}
UPDATES=${UPDATES:-512}
POINTS=${POINTS:-256 512}
STEP=${STEP:-16}
THREADS=${THREADS:-8}
DEVICE=${DEVICE:-cuda}
DUELS=${DUELS:-520}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers.json}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
SINGLE=${SINGLE:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
CONTROL=${CONTROL:-analysis/many-teachers/student}
RUNS=${RUNS:-runs/teacher-driven}
OUT=${OUT:-analysis/teacher-driven}
BEFORE=${BEFORE:-$OUT/before}
LOGS=${LOGS:-$OUT/logs}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-3}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
AT_ONCE=2
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"

for arm in $ARMS; do
  case $arm in
    first | drawn) ;;
    *)
      echo "ARMS are first and drawn, not $arm" >&2
      exit 1
      ;;
  esac
done
if [ ! -d "$CONTROL" ]; then
  echo "Missing $CONTROL, the control's measures" >&2
  exit 1
fi

# student ARM PARTS: ARM's student, those of its parts (run, measure, report), every
# variable the scripts beneath read named here.
student() {
  env PARTS=distill DISTILL_PARTS="$2" TEACHERS_FILE="$TEACHERS_FILE" RUNS="$SINGLE" \
    MEASURED="$MEASURED" BEFORE="$BEFORE" STUDENT_RUNS="$RUNS/$1" STUDENT_OUT="$OUT/$1" \
    UPDATES="$UPDATES" POINTS="$POINTS" STEP="$STEP" STUDENT_THREADS="$THREADS" \
    DUELS="$DUELS" MEASURE_AT_ONCE="$MEASURE_AT_ONCE" TRAIN_ARGS="--frozen-play $1" \
    DEVICE="$DEVICE" PYTHON="$PYTHON" bash "$here/many-teachers.sh"
}

if [[ " $PARTS " == *" before "* ]]; then
  env PARTS=before TEACHERS_FILE="$TEACHERS_FILE" MEASURED="$MEASURED" BEFORE="$BEFORE" \
    PYTHON="$PYTHON" bash "$here/many-teachers.sh"
fi

if [[ " $PARTS " == *" run "* ]]; then
  for arm in $ARMS; do
    at_once "$arm" student "$arm" run
  done
  all_done
fi

if [[ " $PARTS " == *" measure "* ]]; then
  for arm in $ARMS; do
    # The rest of the pool on the control's deals, against the start's games there.
    for folder in "$CONTROL"/others/*/; do
      deck=$(basename "$folder")
      mkdir -p "$OUT/$arm/others/$deck"
      for file in suite start; do
        ln -sfn "$(realpath "$folder/$file.json")" "$OUT/$arm/others/$deck/$file.json"
      done
    done
    student "$arm" "measure report"
  done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/teacher_driven_report.py "$CLUSTERS" "$TEACHERS_FILE" "$MEASURED" \
    "$CONTROL" "$OUT" --arms $ARMS --points $POINTS | tee "$OUT/report.txt"
fi
