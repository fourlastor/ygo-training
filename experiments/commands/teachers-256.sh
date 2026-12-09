#!/usr/bin/env bash
# Two hundred and fifty-six teachers, the student on-policy (`16m` of
# experiments/2026-11-17-champions-distilled.md, its section "Two hundred and fifty-six
# teachers, on-policy and from a record"): the champions of the 256 decks of TEACHERS_FILE,
# sixteen of each cluster, distilled together as the hundred and twenty-eight's were
# (experiments/commands/teachers-128.sh), 520 duels an update. A student is batch seven's
# network (START) widened so that it plays as START does when it begins
# (tools/widen_checkpoint.py, seed 2012); more than one go at once through MPS
# (experiments/commands/at-once.sh). The teachers and START, which every other deck is
# held to, are read at their own widths and all kept on the card (TRAIN_ARGS, further
# train flags, by default `--resident-teachers 256`): a run that has the card to itself.
# Run from the repository root on the CUDA machine once every champion is measured. ARMS
# names the students, each by its size:
#
#   7m   START itself, 7,243,755 weights.
#   16m  a card's identity 192 wide and a decision 384, 15,731,883 weights: the
#        hundred and twenty-eight's `wide` start (runs/expanded-pool/batch-seven-wide).
#   26m  288 and 576, 25,547,115 weights.
#   37m  384 and 768, 36,689,451 weights.
#   95m  768 and 1536, 94,529,835 weights (2026-12-05, from the record; checked on 200
#        of the record's deals at every seat's first choice: 199 games the same, the
#        other parted at a near tie, batch seven's two best answers 3e-5 apart; the
#        scores of the rest within 7.3e-4).
#
# PARTS names what is made, in its order:
#
# widen. Each student's start, START widened under seed 2012 where it is not there, its
# weights checked against the fingerprint fixed for it: that of the network made on the
# development machine and checked there to give START's answers and play START's games.
#
# before. The champions' measures (MEASURED) linked as the distillation reads them, into
# BEFORE (experiments/commands/many-teachers.sh, its before part).
#
# run. The students of ARMS, at once, each with THREADS threads for its duels: UPDATES
# updates of DUELS duels, IN_FLIGHT of them in flight, a checkpoint kept every STEP, to
# LAST at most in this job (a job of the queue is a part of it), each going on from its
# last checkpoint (experiments/commands/champions-distilled.sh).
#
# With FROM naming the RUNS of students before, each student of ARMS goes on from where its
# namesake there stood after FROM_POINT updates, its checkpoint and optimizer's state, its
# updates counted from the distillation's start (LAST and POINTS beyond FROM_POINT); with
# POLICY_LOSS_WEIGHT 1, PPO's policy loss on, each seat still held to its deck's champion
# (experiments/2026-12-03-self-play-tail.md). Unset, and 0, the default: each student from its
# start, distillation alone.
#
# measure. Each student measured at POINTS on the 256 decks' suites and on a deck of each
# cluster of the rest, MEASURE_AT_ONCE measures at a time with MEASURE_THREADS threads
# each, their duels taken forward by MEASURE_GROUPS groups (two from 2026-12-02: the
# games of one but where two answers of a decision score the same to their last digits;
# `16m`'s measures were made by one), and its report, one student after the other. A
# quarter of the games where named (experiments/commands/champions-distilled.sh, its
# measure): MEASURE_GAMES against each deck met on the taught decks, REST_PER_CLUSTER decks
# of each cluster in the rest (none at 0) with DRAWN_HELD_GAMES against each held out, and
# with HELD_LEARNERS=1 the decks held out in the learner's seat beside them.
#
#   bash experiments/commands/teachers-256.sh
set -euo pipefail
PARTS=${PARTS:-widen before run measure}
DEVICE=${DEVICE:-cuda}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers-256.json}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
ARMS=${ARMS:-16m}
UPDATES=${UPDATES:-4096}
LAST=${LAST:-$UPDATES}
POINTS=${POINTS:-2048 4096}
STEP=${STEP:-16}
DUELS=${DUELS:-520}
IN_FLIGHT=${IN_FLIGHT:-$((2 * DUELS))}
THREADS=${THREADS:-8}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-6}
MEASURE_THREADS=${MEASURE_THREADS:-4}
MEASURE_GROUPS=${MEASURE_GROUPS:-2}
SINGLE=${SINGLE:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
WIDENED=${WIDENED:-runs/expanded-pool}
FROM=${FROM:-}
FROM_POINT=${FROM_POINT:-0}
POLICY_LOSS_WEIGHT=${POLICY_LOSS_WEIGHT:-0}
RUNS=${RUNS:-runs/gen2-students-256}
OUT=${OUT:-analysis/gen2-students-256}
BEFORE=${BEFORE:-$OUT/before}
LOGS=${LOGS:-$OUT/logs}
PYTHON=${PYTHON:-}
TRAIN_ARGS=${TRAIN_ARGS:---resident-teachers 256}
MEASURE_GAMES=${MEASURE_GAMES:-}
REST_PER_CLUSTER=${REST_PER_CLUSTER:-1}
DRAWN_HELD_GAMES=${DRAWN_HELD_GAMES:-4}
HELD_LEARNERS=${HELD_LEARNERS:-0}
# The scripts beneath read it from the environment.
export TRAIN_ARGS
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
AT_ONCE=2
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"

for path in "$START" "$TEACHERS_FILE"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done

# arm ARM: the student's widths, its start and the fingerprint its start is checked
# against, into widths, start and fingerprint.
arm() {
  case $1 in
    7m)
      widths="" start=$START fingerprint=""
      ;;
    16m)
      widths="--embedding-dim 192 --hidden-dim 384"
      start=$WIDENED/batch-seven-wide/3840.pt
      fingerprint=931b8905226fd4de697d05cb1c365445f07fe051b065d11bb9347b823d7743f8
      ;;
    26m)
      widths="--embedding-dim 288 --hidden-dim 576"
      start=$WIDENED/batch-seven-26m/3840.pt
      fingerprint=9ce2e6301ecfded02f078be892a50e07387f6fe5e349ca58f83618997405afbb
      ;;
    37m)
      widths="--embedding-dim 384 --hidden-dim 768"
      start=$WIDENED/batch-seven-37m/3840.pt
      fingerprint=6dc582727eb33ba4a60c6b94f301d181632edc087b5da2d472644d53fbea2e8c
      ;;
    95m)
      widths="--embedding-dim 768 --hidden-dim 1536"
      start=$WIDENED/batch-seven-95m/3840.pt
      fingerprint=1efe41e0a071bb36d52bd1ada433cd1ca7374b78003e5ec35c2361933cec9b18
      ;;
    *)
      echo "ARMS are students of 7m, 16m, 26m, 37m or 95m, not $1" >&2
      exit 1
      ;;
  esac
}

# student ARM PARTS: ARM's student, those of its parts (run, measure, report), every
# variable the scripts beneath read named here.
student() {
  local widths start fingerprint
  arm "$1"
  env PARTS=distill DISTILL_PARTS="$2" TEACHERS_FILE="$TEACHERS_FILE" RUNS="$SINGLE" \
    MEASURED="$MEASURED" BEFORE="$BEFORE" STUDENT_RUNS="$RUNS/$1" STUDENT_OUT="$OUT/$1" \
    UPDATES="$LAST" POINTS="$POINTS" STEP="$STEP" STUDENT_THREADS="$THREADS" \
    DUELS="$DUELS" IN_FLIGHT="$IN_FLIGHT" MEASURE_AT_ONCE="$MEASURE_AT_ONCE" \
    MEASURE_THREADS="$MEASURE_THREADS" MEASURE_GROUPS="$MEASURE_GROUPS" WIDTHS="$widths" \
    MEASURE_GAMES="$MEASURE_GAMES" REST_PER_CLUSTER="$REST_PER_CLUSTER" \
    DRAWN_HELD_GAMES="$DRAWN_HELD_GAMES" HELD_LEARNERS="$HELD_LEARNERS" \
    STUDENT_FROM="${FROM:+$FROM/$1}" STUDENT_FROM_POINT="$FROM_POINT" \
    STUDENT_POLICY_LOSS_WEIGHT="$POLICY_LOSS_WEIGHT" \
    START="$START" DEVICE="$DEVICE" PYTHON="$PYTHON" bash "$here/many-teachers.sh"
}

if [[ " $PARTS " == *" widen "* ]]; then
  for name in $ARMS; do
    arm "$name"
    [ -n "$fingerprint" ] || continue
    if [ ! -f "$start" ]; then
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES="" "${python[@]}" tools/widen_checkpoint.py "$START" $widths \
        --seed 2012 --output "$start"
    fi
    made=$(CUDA_VISIBLE_DEVICES="" "${python[@]}" -c '
import sys
from ygo_training.checkpoints import load_inference_model, value_fingerprint
model, _ = load_inference_model(sys.argv[1])
print(value_fingerprint(model.state_dict()))' "$start")
    if [ "$made" != "$fingerprint" ]; then
      echo "$start is not the network fixed ($made, not $fingerprint)" >&2
      exit 1
    fi
    echo "$(date +%H:%M) $start checked: $made"
  done
fi

if [[ " $PARTS " == *" before "* ]]; then
  env PARTS=before TEACHERS_FILE="$TEACHERS_FILE" MEASURED="$MEASURED" BEFORE="$BEFORE" \
    PYTHON="$PYTHON" bash "$here/many-teachers.sh"
fi

if [[ " $PARTS " == *" run "* ]]; then
  for name in $ARMS; do
    arm "$name"
    if [ "$start" = "$START" ]; then
      continue
    fi
    if [ ! -f "$start" ]; then
      echo "Missing $start: PARTS=widen makes it" >&2
      exit 1
    fi
    mkdir -p "$RUNS/$name"
    echo "$start" > "$RUNS/$name/student.start"
  done
  for name in $ARMS; do
    at_once "$name" student "$name" run
  done
  all_done
fi

if [[ " $PARTS " == *" measure "* ]]; then
  for name in $ARMS; do
    student "$name" "measure report"
  done
fi
