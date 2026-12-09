#!/usr/bin/env bash
# Sixteen teachers at once, and sixty-four (experiments/2026-11-17-champions-distilled.md,
# its sections of those names): single-deck champions of PER_CLUSTER decks of each of the
# pool's sixteen clusters, distilled together into batch seven's network. Run from the
# repository root on the CUDA machine. PARTS names what is made, in its order:
#
# teachers. TEACHERS_FILE, the clusters of CLUSTERS with PER_CLUSTER test decks in each
# (tools/deck_clusters.py teachers): with one, the three test decks of before and thirteen
# more; with more, each cluster's first as with one and the rest drawn among its game
# Decks.
#
# champions. A champion of each test deck as the champions against the clusters were
# made (experiments/commands/cluster-champions.sh, the `clusters` arm, 960 updates),
# AT_ONCE at a time with THREADS threads each, into RUNS; those already made are not made
# again. Each measured on its deck's suite against the start, by the start and by its
# mean at 960, into MEASURED/DECK.
#
# before. Those measures as the distillation reads them: BEFORE/cluster-CLUSTER/DECK,
# the suite, the start's games and the champion's (single.json), linked.
#
# distill. The student: distillation alone (experiments/commands/champions-distilled.sh,
# its default), the test decks in the learner's seat each taught by its champion, UPDATES
# updates read at POINTS, the rest of the pool a deck of every cluster, never a test deck;
# into STUDENT_RUNS and STUDENT_OUT, with its report. DISTILL_PARTS names what of it is
# made (run, measure, report), STUDENT_THREADS the student's threads, WIDTHS its widths
# where they are not START's (experiments/commands/champions-distilled.sh). STUDENT_FROM and
# STUDENT_FROM_POINT go on from a student's run before, its FROM and FROM_POINT there, and
# STUDENT_POLICY_LOSS_WEIGHT turns PPO's policy loss on (0 by default: distillation alone).
# The measure's own variables (MEASURE_GAMES, REST_PER_CLUSTER, DRAWN_HELD_GAMES,
# HELD_LEARNERS, MEASURE_AT_ONCE...) reach it from the environment.
#
#   bash experiments/commands/many-teachers.sh
set -euo pipefail
PARTS=${PARTS:-teachers champions before distill}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers.json}
PER_CLUSTER=${PER_CLUSTER:-1}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
RUNS=${RUNS:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
BEFORE=${BEFORE:-analysis/many-teachers/before}
STUDENT_RUNS=${STUDENT_RUNS:-runs/many-teachers}
STUDENT_OUT=${STUDENT_OUT:-analysis/many-teachers/student}
UPDATES=${UPDATES:-256}
POINTS=${POINTS:-128 256}
STEP=${STEP:-16}
DISTILL_PARTS=${DISTILL_PARTS:-run measure report}
STUDENT_THREADS=${STUDENT_THREADS:-16}
STUDENT_FROM=${STUDENT_FROM:-}
STUDENT_FROM_POINT=${STUDENT_FROM_POINT:-0}
STUDENT_POLICY_LOSS_WEIGHT=${STUDENT_POLICY_LOSS_WEIGHT:-0}
WIDTHS=${WIDTHS:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")

if [[ " $PARTS " == *" teachers "* ]]; then
  "${python[@]}" tools/deck_clusters.py teachers "$CLUSTERS" --per-cluster "$PER_CLUSTER" \
    --output "$TEACHERS_FILE"
fi
if [ ! -f "$TEACHERS_FILE" ]; then
  echo "Missing $TEACHERS_FILE: PARTS=teachers makes it" >&2
  exit 1
fi
mapfile -t tests < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["test"]))' "$TEACHERS_FILE")
# The taught clusters, each once, however many test decks each has.
clusters=$(python3 -c 'import json, sys; f = json.load(open(sys.argv[1])); print(" ".join(str(c) for c in sorted({f["clusters"][d] for d in f["test"]})))' "$TEACHERS_FILE")

if [[ " $PARTS " == *" champions "* ]]; then
  # UPDATES named here as POINTS is: the student's UPDATES, given to this script from the
  # environment, would otherwise reach the champions and make them that long.
  CLUSTERS=$TEACHERS_FILE ARMS=clusters AT_ONCE=$AT_ONCE THREADS=$THREADS UPDATES=960 \
    POINTS=960 RUNS=$RUNS OUT=$MEASURED PARTS="run measure" PYTHON=$PYTHON \
    bash "$here/cluster-champions.sh"
fi

if [[ " $PARTS " == *" before "* ]]; then
  for deck in "${tests[@]}"; do
    cluster=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["clusters"][sys.argv[2]])' "$TEACHERS_FILE" "$deck")
    folder=$BEFORE/cluster-$cluster/$deck
    mkdir -p "$folder"
    for pair in suite:suite start:start single:clusters-960; do
      source=$MEASURED/$deck/${pair#*:}.json
      if [ ! -f "$source" ]; then
        echo "Missing $source, $deck's champion measured" >&2
        exit 1
      fi
      ln -sfn "$(realpath "$source")" "$folder/${pair%%:*}.json"
    done
  done
fi

if [[ " $PARTS " == *" distill "* ]]; then
  # shellcheck disable=SC2086
  CLUSTERS=$TEACHERS_FILE TAUGHT="$clusters" TEACHERS=single LEARNER=taught \
    POLICY_LOSS_WEIGHT=$STUDENT_POLICY_LOSS_WEIGHT FROM=$STUDENT_FROM FROM_POINT=$STUDENT_FROM_POINT \
    SINGLE=$RUNS BEFORE=$BEFORE RUNS=$STUDENT_RUNS OUT=$STUDENT_OUT UPDATES=$UPDATES \
    POINTS="$POINTS" STEP=$STEP MEAN_KEPT=1 AMONG=all PARTS="$DISTILL_PARTS" \
    THREADS=$STUDENT_THREADS WIDTHS="$WIDTHS" PYTHON=$PYTHON bash "$here/champions-distilled.sh"
fi
