#!/usr/bin/env bash
# A hundred and twenty-eight teachers, and a student twice as wide
# (experiments/2026-11-17-champions-distilled.md, its section of that name): the champions
# of the 128 decks of TEACHERS_FILE, eight of each cluster, distilled together into batch
# seven's network as the sixty-four's were (experiments/commands/many-teachers.sh, its
# distill part), by two students at once through MPS (experiments/commands/at-once.sh):
# `standard`, START itself, and `wide`, START twice as wide (tools/widen_checkpoint.py, a
# card's identity 192 wide and a decision 384), which plays as START does when it begins.
# The teachers and START, which every other deck is held to, are read at their own widths.
# Run from the repository root on the CUDA machine once every champion is measured. PARTS
# names what is made, in its order:
#
# widen. WIDE, START widened under seed 2012, its weights checked against FINGERPRINT:
# those made on the development machine on 2026-11-24, where it was checked to give
# START's answers and to play START's games.
#
# before. The champions' measures (MEASURED) linked as the distillation reads them, into
# BEFORE (experiments/commands/many-teachers.sh, its before part).
#
# run. The students in ARMS, at once, each with THREADS threads for its duels: UPDATES
# updates, a checkpoint kept every STEP. Each goes on from its last checkpoint where it
# stops (experiments/commands/champions-distilled.sh).
#
# measure. Each student measured at POINTS on the 128 decks' suites and on a deck of each
# cluster of the rest, and its report, one student after the other.
#
#   bash experiments/commands/teachers-128.sh
set -euo pipefail
PARTS=${PARTS:-widen before run measure}
DEVICE=${DEVICE:-cuda}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers-128.json}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
WIDE=${WIDE:-runs/expanded-pool/batch-seven-wide/3840.pt}
WIDE_WIDTHS=${WIDE_WIDTHS:---embedding-dim 192 --hidden-dim 384}
FINGERPRINT=${FINGERPRINT:-931b8905226fd4de697d05cb1c365445f07fe051b065d11bb9347b823d7743f8}
ARMS=${ARMS:-standard wide}
UPDATES=${UPDATES:-4096}
POINTS=${POINTS:-2048 4096}
STEP=${STEP:-16}
THREADS=${THREADS:-8}
SINGLE=${SINGLE:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
RUNS=${RUNS:-runs/many-teachers-128}
OUT=${OUT:-analysis/many-teachers-128}
BEFORE=${BEFORE:-$OUT/before}
LOGS=${LOGS:-$OUT/logs}
PYTHON=${PYTHON:-}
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

# student ARM PARTS: ARM's student, those of its parts (run, measure, report), every
# variable the scripts beneath read named here.
student() {
  local arm=$1 parts=$2 widths=""
  [ "$arm" != wide ] || widths=$WIDE_WIDTHS
  env PARTS=distill DISTILL_PARTS="$parts" TEACHERS_FILE="$TEACHERS_FILE" RUNS="$SINGLE" \
    MEASURED="$MEASURED" BEFORE="$BEFORE" STUDENT_RUNS="$RUNS/$arm" STUDENT_OUT="$OUT/$arm" \
    UPDATES="$UPDATES" POINTS="$POINTS" STEP="$STEP" STUDENT_THREADS="$THREADS" \
    WIDTHS="$widths" START="$START" DEVICE="$DEVICE" PYTHON="$PYTHON" \
    bash "$here/many-teachers.sh"
}

if [[ " $PARTS " == *" widen "* ]]; then
  if [ ! -f "$WIDE" ]; then
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="" "${python[@]}" tools/widen_checkpoint.py "$START" $WIDE_WIDTHS \
      --seed 2012 --output "$WIDE"
  fi
  made=$(CUDA_VISIBLE_DEVICES="" "${python[@]}" -c '
import sys
from ygo_training.checkpoints import load_inference_model, value_fingerprint
model, _ = load_inference_model(sys.argv[1])
print(value_fingerprint(model.state_dict()))' "$WIDE")
  if [ "$made" != "$FINGERPRINT" ]; then
    echo "$WIDE is not the network fixed ($made, not $FINGERPRINT)" >&2
    exit 1
  fi
  echo "$(date +%H:%M) $WIDE checked: $made"
fi

if [[ " $PARTS " == *" before "* ]]; then
  env PARTS=before TEACHERS_FILE="$TEACHERS_FILE" MEASURED="$MEASURED" BEFORE="$BEFORE" \
    PYTHON="$PYTHON" bash "$here/many-teachers.sh"
fi

if [[ " $PARTS " == *" run "* ]]; then
  if [[ " $ARMS " == *" wide "* ]]; then
    if [ ! -f "$WIDE" ]; then
      echo "Missing $WIDE: PARTS=widen makes it" >&2
      exit 1
    fi
    mkdir -p "$RUNS/wide"
    echo "$WIDE" > "$RUNS/wide/student.start"
  fi
  for arm in $ARMS; do
    at_once "$arm" student "$arm" run
  done
  all_done
fi

if [[ " $PARTS " == *" measure "* ]]; then
  for arm in $ARMS; do
    student "$arm" "measure report"
  done
fi
