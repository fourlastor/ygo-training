#!/usr/bin/env bash
# Champions twice as wide (experiments/2026-11-25-wide-champions.md): whether a deck's
# champion made by the champions' recipe from batch seven's network twice as wide plays its
# deck better than the champion of the same recipe at the network's width, for the decks
# of CLUSTERS whose champions the development machine made (STANDARD_RUNS). Run from the
# repository root on a machine with a card. PARTS names what is made, in its order:
#
# run. The wide champions (experiments/commands/cluster-champions.sh, the `clusters` arm),
# from WIDE, its weights checked against FINGERPRINT (as experiments/commands/teachers-128.sh
# made and checked it), built at WIDTHS: UPDATES updates, AT_ONCE at a time through MPS,
# then their means at POINTS. With STOP_FILE there, each stops once its update is made and
# the script ends, exit 3, measuring nothing; started again with the file gone, the runs
# go on from where they stand.
#
# measure. On each deck's suite against START, as the champions are measured
# (tools/deck_clusters.py suite): START itself, the standard champion's means at POINTS,
# made from its checkpoints in STANDARD_RUNS (linked into RUNS/standard), and the wide
# one's, on the same deals (the standard measure's suites, copied); MEASURE_AT_ONCE at a
# time.
#
# report. tools/wide_champions_report.py, into OUT/report.txt and OUT/report.json.
#
#   bash experiments/commands/wide-champions.sh
set -euo pipefail
PARTS=${PARTS:-run measure report}
DEVICE=${DEVICE:-cuda}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven-wide-champions.json}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
WIDE=${WIDE:-runs/expanded-pool/batch-seven-wide/3840.pt}
WIDTHS=${WIDTHS:---embedding-dim 192 --hidden-dim 384}
FINGERPRINT=${FINGERPRINT:-931b8905226fd4de697d05cb1c365445f07fe051b065d11bb9347b823d7743f8}
STANDARD_RUNS=${STANDARD_RUNS:-../ygo-second/runs/cluster-champions}
UPDATES=${UPDATES:-960}
POINTS=${POINTS:-480 960}
AT_ONCE=${AT_ONCE:-4}
THREADS=${THREADS:-6}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-6}
MEASURE_THREADS=${MEASURE_THREADS:-4}
RUNS=${RUNS:-runs/wide-champions}
OUT=${OUT:-analysis/wide-champions}
LOGS=${LOGS:-$OUT/logs}
STOP_FILE=${STOP_FILE:-$OUT/stop}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
mapfile -t tests < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["test"]))' "$CLUSTERS")
mkdir -p "$RUNS" "$OUT" "$LOGS"

# champions PART RUNS OUT START AT_ONCE THREADS [NAME=VALUE...]: cluster-champions.sh's
# PART for these decks, with the settings named after them besides.
champions() {
  local part=$1 runs=$2 out=$3 start=$4 at_once=$5 threads=$6
  shift 6
  env CLUSTERS="$CLUSTERS" ARMS=clusters PARTS="$part" RUNS="$runs" OUT="$out" START="$start" \
    AT_ONCE="$at_once" THREADS="$threads" UPDATES="$UPDATES" POINTS="$POINTS" LOGS="$LOGS" \
    DEVICE="$DEVICE" PYTHON="$PYTHON" "$@" bash "$here/cluster-champions.sh"
}

if [[ " $PARTS " == *" run "* ]]; then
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
  champions run "$RUNS/wide" "$OUT/wide" "$WIDE" "$AT_ONCE" "$THREADS" \
    WIDTHS="$WIDTHS" STOP_FILE="$STOP_FILE"
  if [ -f "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Stopped as asked ($STOP_FILE): started again with the file gone, the runs go on from where they stand"
    exit 3
  fi
  champions mean "$RUNS/wide" "$OUT/wide" "$WIDE" "$AT_ONCE" "$THREADS" WIDTHS="$WIDTHS"
fi

if [[ " $PARTS " == *" measure "* ]]; then
  mkdir -p "$RUNS/standard"
  for deck in "${tests[@]}"; do
    if [ ! -d "$STANDARD_RUNS/$deck-clusters/checkpoints" ]; then
      echo "Missing $STANDARD_RUNS/$deck-clusters: the standard champion's run" >&2
      exit 1
    fi
    [ -e "$RUNS/standard/$deck-clusters" ] ||
      ln -s "$(realpath "$STANDARD_RUNS/$deck-clusters")" "$RUNS/standard/$deck-clusters"
  done
  champions measure "$RUNS/standard" "$OUT/standard" "$START" "$MEASURE_AT_ONCE" "$MEASURE_THREADS"
  for deck in "${tests[@]}"; do
    mkdir -p "$OUT/wide/$deck"
    for file in suite start; do
      [ -f "$OUT/wide/$deck/$file.json" ] || cp "$OUT/standard/$deck/$file.json" "$OUT/wide/$deck/$file.json"
    done
  done
  champions measure "$RUNS/wide" "$OUT/wide" "$START" "$MEASURE_AT_ONCE" "$MEASURE_THREADS"
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/wide_champions_report.py "$CLUSTERS" "$OUT" --points $POINTS \
    --output "$OUT/report.json" | tee "$OUT/report.txt"
fi
