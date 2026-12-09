#!/usr/bin/env bash
# A tail of self-play after the distillation, the teachers held
# (experiments/2026-12-03-self-play-tail.md): two arms from the student `37m-record` at
# FROM_POINT updates, its checkpoint and its optimizer's state (FROM, the record students'
# runs), the same in all but PPO's policy term: `tail` with it on (POLICY_LOSS_WEIGHT 1),
# `control` with it off, the distillation going on. Each as the 256's students were made
# (experiments/commands/teachers-256.sh, its FROM): the 256 champions teaching their decks'
# seats (TEACHERS_FILE, SINGLE), the champions' decks in the learner's seat and the other
# seat by cluster, 520 duels an update played anew with the teachers answering, every
# teacher on the card, seed 2012, a rate of 1e-4, to UPDATES counted from the
# distillation's start. One arm after the other on the development machine's card. Run
# from the repository root. PARTS names what is made, in its order:
#
# run. Each arm of ARMS to LAST in this job (a job of the queue is a part of it), going on
# from its last checkpoint.
#
# measure. Each arm at POINTS on a quarter of the games
# (experiments/2026-12-02-student-measure-budget.md): the 256 decks 4 games against each
# deck met, the first four of the deals of their champions' measures (BEFORE), and the rest
# of the pool, four decks of each cluster none of which is taught, 4 games against each deck
# met. Beside them the student at FROM_POINT on the rest's decks (OUT/student); its measures
# on the 256 decks (STUDENT) are read on the same deals by the report.
#
# head. `tail` against `control` at the last of POINTS, head to head: on the first test
# deck of each cluster in TEACHERS_FILE, each arm in the learner's seat against each deck
# met played by the other, 4 games against each, the deals of that deck's quarter
# (OUT/head/DECK/ARM.json).
#
# report. tools/self_play_tail_report.py, into OUT/report.txt.
#
# With GAMES=16 the measures are the full sixteen games where a reading is nearer one of
# its marks than a quarter of a point (the design: such a reading is measured longer), into
# OUT-16; the report reads them as it reads a quarter.
#
#   bash experiments/commands/self-play-tail.sh
set -euo pipefail
PARTS=${PARTS:-run measure head report}
ARMS=${ARMS:-tail control}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers-256.json}
# The 256 teachers where the development machine keeps them (the CUDA machine's
# runs/cluster-champions).
SINGLE=${SINGLE:-runs/distill-record-256/champions/runs/cluster-champions}
BEFORE=${BEFORE:-analysis/gen2-students-256-record/before}
FROM=${FROM:-runs/gen2-students-256-record}
FROM_POINT=${FROM_POINT:-4096}
STUDENT=${STUDENT:-analysis/gen2-students-256-record/37m}
UPDATES=${UPDATES:-5120}
LAST=${LAST:-$UPDATES}
POINTS=${POINTS:-4608 5120}
GAMES=${GAMES:-4}
RUNS=${RUNS:-runs/self-play-tail}
OUT=${OUT:-analysis/self-play-tail}
[ "$GAMES" = 4 ] || OUT=$OUT-$GAMES
DEVICE=${DEVICE:-cuda}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-6}
MEASURE_THREADS=${MEASURE_THREADS:-4}
MEASURE_GROUPS=${MEASURE_GROUPS:-2}
WORKERS=${WORKERS:-24}
SLOTS=${SLOTS:-64}
SEED=${SEED:-2012}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
# Where batch seven's network four times as wide is, the student's widths' start, which
# experiments/commands/teachers-256.sh checks is there.
WIDENED=${WIDENED:-runs/expanded-pool}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
AT_ONCE=$MEASURE_AT_ONCE
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"

last=${POINTS##* }
# arm ARM PARTS: ARM's run or measure, through experiments/commands/teachers-256.sh.
arm() {
  local weight
  case $1 in
    tail) weight=1 ;;
    control) weight=0 ;;
    *)
      echo "ARMS are tail and control, not $1" >&2
      return 1
      ;;
  esac
  env PARTS="$2" ARMS=37m TEACHERS_FILE="$TEACHERS_FILE" SINGLE="$SINGLE" BEFORE="$BEFORE" \
    FROM="$FROM" FROM_POINT="$FROM_POINT" POLICY_LOSS_WEIGHT="$weight" UPDATES="$UPDATES" \
    LAST="$LAST" POINTS="$POINTS" RUNS="$RUNS/$1" OUT="$OUT/$1" DEVICE="$DEVICE" \
    MEASURE_GAMES="$GAMES" DRAWN_GAMES="$GAMES" REST_PER_CLUSTER=4 DRAWN_HELD_GAMES=0 \
    MEASURE_AT_ONCE="$MEASURE_AT_ONCE" MEASURE_THREADS="$MEASURE_THREADS" \
    MEASURE_GROUPS="$MEASURE_GROUPS" START="$START" WIDENED="$WIDENED" PYTHON="$PYTHON" \
    bash "$here/teachers-256.sh"
}

if [[ " $PARTS " == *" run "* ]]; then
  for name in $ARMS; do
    arm "$name" run
  done
fi

# playing FILE SUITE NETWORK OPPONENT: NETWORK on SUITE against OPPONENT, into FILE.json.
playing() {
  local file=$1 suite=$2 network=$3 opponent=$4
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$opponent" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --pool-groups "$MEASURE_GROUPS" --seed "$SEED" --suite "$suite" \
    --output "$file.json.part" > /dev/null
  if grep -q '"error_type"' "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}
played() {
  [ -f "$1.json" ] || at_once "$(basename "$(dirname "$1")")-$(basename "$1")" playing "$@"
}

if [[ " $PARTS " == *" measure "* ]]; then
  for name in $ARMS; do
    arm "$name" measure
  done
  # The student at FROM_POINT on the rest's decks, on the suites the arms played there.
  from=$FROM/37m/student-mean/$FROM_POINT.pt
  if [ ! -f "$from" ]; then
    echo "Missing $from, the student the arms go on from" >&2
    exit 1
  fi
  first=${ARMS%% *}
  for folder in "$OUT/$first/37m/others"/*/; do
    deck=$(basename "$folder")
    played "$OUT/student/others/$deck/student-$FROM_POINT" "$folder/suite.json" "$from" "$START"
  done
  all_done
fi

if [[ " $PARTS " == *" head "* ]]; then
  tail_net=$RUNS/tail/37m/student-mean/$last.pt
  control_net=$RUNS/control/37m/student-mean/$last.pt
  for path in "$tail_net" "$control_net"; do
    if [ ! -f "$path" ]; then
      echo "Missing $path: PARTS=measure makes it" >&2
      exit 1
    fi
  done
  for deck in $(python3 -c '
import json, sys
f = json.load(open(sys.argv[1]))
first = {}
for deck in f["test"]:
    first.setdefault(f["clusters"][deck], deck)
print(" ".join(first[c] for c in sorted(first)))' "$TEACHERS_FILE"); do
    cluster=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["clusters"][sys.argv[2]])' "$TEACHERS_FILE" "$deck")
    suite=$OUT/tail/37m/cluster-$cluster/$deck/suite-$GAMES.json
    if [ ! -f "$suite" ]; then
      echo "Missing $suite: PARTS=measure makes it" >&2
      exit 1
    fi
    played "$OUT/head/$deck/tail" "$suite" "$tail_net" "$control_net"
    played "$OUT/head/$deck/control" "$suite" "$control_net" "$tail_net"
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/self_play_tail_report.py "$TEACHERS_FILE" "$BEFORE" "$STUDENT" "$OUT" \
    --points $POINTS --from-point "$FROM_POINT" --runs "$RUNS" | tee "$OUT/report.txt"
fi
