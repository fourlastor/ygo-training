#!/usr/bin/env bash
# A cap on the champions' backrow (experiments/2026-11-28-backrow-cap.md): each champion of
# DECKS (CHAMPIONS/DECK-clusters-mean/960.pt) on its deck's suite against START at its first
# choice, as its own measure was made (MEASURED/DECK/suite.json), by tools/backrow_cap.py play:
# uncapped, and kept from setting a spell or trap where it holds each of CAPS face-down. Run
# from the repository root on a machine with a card. PARTS names what is made, in its order:
#
# measure. OUT/DECK/uncapped.json and OUT/DECK/cap-CAP.json, MEASURE_AT_ONCE at a time through
# MPS (experiments/commands/at-once.sh), each with MEASURE_THREADS threads.
#
# report. tools/backrow_cap.py report, into OUT/report.txt and OUT/report.json: each uncapped
# measure held to MEASURED/DECK/clusters-960.json game for game.
#
#   bash experiments/commands/backrow-cap.sh
set -euo pipefail
PARTS=${PARTS:-measure report}
DEVICE=${DEVICE:-cuda}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
DECKS=${DECKS:-game-0226 game-0348 game-0106 game-0153 game-0179 game-0449 game-0104 game-0446 game-0471 game-0413 game-0140 game-0207 game-0125 game-0307 game-0391 game-0008}
CAPS=${CAPS:-1 2}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
SEED=${SEED:-2012}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-6}
MEASURE_THREADS=${MEASURE_THREADS:-4}
MEASURE_SLOTS=${MEASURE_SLOTS:-64}
OUT=${OUT:-analysis/backrow-cap}
LOGS=${LOGS:-$OUT/logs}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
AT_ONCE=$MEASURE_AT_ONCE
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"

for deck in $DECKS; do
  for path in "$CHAMPIONS/$deck-clusters-mean/960.pt" "$MEASURED/$deck/suite.json" \
    "$MEASURED/$deck/clusters-960.json" "$MEASURED/$deck/start.json"; do
    if [ ! -f "$path" ]; then
      echo "Missing $path" >&2
      exit 1
    fi
  done
done
cargo build --release
mkdir -p "$OUT" "$LOGS"

# capped FILE DECK [CAP]: the deck's champion on its suite, kept by CAP where one is named.
capped() {
  local file=$1 deck=$2 cap=${3:-}
  local arguments=()
  [ -z "$cap" ] || arguments=(--cap "$cap")
  "${python[@]}" tools/backrow_cap.py play "$CHAMPIONS/$deck-clusters-mean/960.pt" \
    --held "$START" --suite "$MEASURED/$deck/suite.json" "${arguments[@]}" --seed "$SEED" \
    --device "$DEVICE" --pool-threads "$MEASURE_THREADS" --pool-slots "$MEASURE_SLOTS" \
    --output "$file.part"
  mv "$file.part" "$file"
}

if [[ " $PARTS " == *" measure "* ]]; then
  for deck in $DECKS; do
    file=$OUT/$deck/uncapped.json
    [ -f "$file" ] || at_once "$deck.uncapped" capped "$file" "$deck"
    for cap in $CAPS; do
      file=$OUT/$deck/cap-$cap.json
      [ -f "$file" ] || at_once "$deck.cap-$cap" capped "$file" "$deck" "$cap"
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/backrow_cap.py report "$OUT" --measured "$MEASURED" --clusters "$CLUSTERS" \
    --start "$START" --champions "$CHAMPIONS" --decks $DECKS --caps $CAPS | tee "$OUT/report.txt"
fi
