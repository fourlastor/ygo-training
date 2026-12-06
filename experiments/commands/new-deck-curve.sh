#!/usr/bin/env bash
# The curve of the new decks' champions (experiments/2026-12-06-new-deck-champions-curve.md):
# each champion's single checkpoints at POINTS updates measured on its deck's suite against
# batch seven at its first choice, on the deals its mean at 960, batch seven and the students
# were measured on (experiments/commands/new-deck-champions.sh's `students` part, one deck at a
# time with that deck's checkpoints), into OUT/DECK/single-POINT.json beside links to the
# measures made before (MEASURED/DECK: suite.json, start.json, clusters-960.json). Run from the
# repository root. PARTS names what is made, in its order:
#
# measure. The checkpoints not measured yet. A champion's update N is its version FIRST - 1 + N.
#
# report. The curve as the pool's champions' lengths were read (tools/deck_clusters.py
# lengths-report: each point's gain over batch seven, each cluster alike, the decks pooled, its
# share of the last point's and what the mean adds), into OUT/lengths.json and OUT/lengths.txt;
# and each point's share of the champion's gain as made, its mean at 960, paired deal by deal
# (new-decks-report), into OUT/report.json and OUT/report.txt.
#
#   YGO_EXTRA_DECKS=/path/of/the/lists bash experiments/commands/new-deck-curve.sh
set -euo pipefail
export YGO_EXTRA_DECKS=${YGO_EXTRA_DECKS:?the folder of the new decks lists}
NEW=${NEW:-rd-0001=13 rd-0002=4 rd-0003=1}
RUNS=${RUNS:-runs/new-deck-champions}
MEASURED=${MEASURED:-analysis/new-deck-champions}
OUT=${OUT:-$MEASURED/curve}
FIRST=${FIRST:-82800}
POINTS=${POINTS:-320 640 960}
PARTS=${PARTS:-measure report}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
for part in $PARTS; do
  case $part in
    measure | report) ;;
    *)
      echo "PARTS names measure and report, not $part" >&2
      exit 1
      ;;
  esac
done

names=()
for point in $POINTS; do
  names+=("single-$point")
done

if [[ " $PARTS " == *" measure "* ]]; then
  for pair in $NEW; do
    deck=${pair%%=*}
    mkdir -p "$OUT/$deck"
    for name in suite start clusters-960; do
      ln -sfn "$(realpath --relative-to="$OUT/$deck" "$MEASURED/$deck/$name.json")" \
        "$OUT/$deck/$name.json"
    done
    networks=()
    for point in $POINTS; do
      network=$RUNS/$deck-clusters/checkpoints/model-$((FIRST - 1 + point)).pt
      [ -f "$network" ] || { echo "no $network" >&2; exit 1; }
      networks+=("single-$point=$network")
    done
    NEW=$pair RUNS=$RUNS OUT=$OUT PARTS=students STUDENTS="${networks[*]}" PYTHON="$PYTHON" \
      bash "$(dirname "${BASH_SOURCE[0]}")/new-deck-champions.sh"
  done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/deck_clusters.py lengths-report "$RUNS/clusters.json" "$OUT" \
    --points $POINTS --output "$OUT/lengths.json" | tee "$OUT/lengths.txt"
  "${python[@]}" tools/deck_clusters.py new-decks-report "$RUNS/clusters.json" "$OUT" \
    --names "${names[@]}" | tee "$OUT/report.txt"
fi
