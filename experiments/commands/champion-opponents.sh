#!/usr/bin/env bash
# Whether a champion plays the other seat better or worse than the network it began from
# (experiments/2026-11-26-champion-other-seat.md, its first reading): each deck of DECKS,
# its champion at 960 updates (RUNS/DECK-clusters-mean/960.pt) on its deck's suite with
# the champion in the other seat as well, at its first choice, on the deals its measure
# against START was played on (CHAMPIONS/DECK: suite.json, clusters-960.json); and CHECK's
# measure against START played again beside it, to be the same game for game. Then the
# second reading: the champion's deck at its first choice as before, and in the other seat
# the champion and START each drawing its answers at TEMPERATURE, as a network draws in
# the games it trains on (`evaluate-suite --opponent-temperature`). With the settings the
# champions were measured at (cluster-champions.sh), AT_ONCE at a time through MPS; then
# tools/champion_opponents_report.py, into OUT/report.txt. The third reading: START playing
# the deck at its first choice and the champion the other seat, as START plays itself in
# CHAMPIONS/DECK/start.json: whether what the champion plays better there is of the other
# seat in general, or counterplay against its own deck's play.
#
# On the CUDA machine, from the repository root:
#
#   bash experiments/commands/champion-opponents.sh
set -euo pipefail
DECKS=${DECKS:-game-0010 game-0368 game-0387 malefic game-0089 game-0344}
CHECK=${CHECK:-game-0010}
CHAMPIONS=${CHAMPIONS:-analysis/many-teachers/champions}
RUNS=${RUNS:-runs/cluster-champions}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
OUT=${OUT:-analysis/champion-opponents}
LOGS=${LOGS:-$OUT/logs}
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-6}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-6}
SLOTS=${SLOTS:-64}
SEED=${SEED:-2012}
TEMPERATURE=${TEMPERATURE:-1.0}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

failed() {
  grep -q '"error_type"' "$1"
}
# playing FILE SUITE NETWORK OTHER [DRAWN]: NETWORK on the suite against OTHER in the other
# seat, each at its first choice, or OTHER drawing its answers at DRAWN, with how each game
# ended, into FILE.json.
playing() {
  local file=$1 suite=$2 network=$3 other=$4 drawn=${5:-}
  local by=()
  [ -z "$drawn" ] || by=(--opponent-temperature "$drawn")
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$other" \
    "${by[@]}" --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" \
    --pool-slots "$SLOTS" --seed "$SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}
played() {
  if [ ! -f "$1.json" ] || failed "$1.json"; then
    at_once "$(basename "$(dirname "$1")")-$(basename "$1")" playing "$@"
  fi
}

for deck in $DECKS; do
  for path in "$CHAMPIONS/$deck/suite.json" "$CHAMPIONS/$deck/start.json" \
    "$CHAMPIONS/$deck/clusters-960.json" \
    "$RUNS/$deck-clusters-mean/960.pt"; do
    if [ ! -f "$path" ]; then
      echo "Missing $path" >&2
      exit 1
    fi
  done
done
for deck in $DECKS; do
  champion=$RUNS/$deck-clusters-mean/960.pt
  played "$OUT/$deck/itself" "$CHAMPIONS/$deck/suite.json" "$champion" "$champion"
  played "$OUT/$deck/itself-drawn" "$CHAMPIONS/$deck/suite.json" "$champion" "$champion" \
    "$TEMPERATURE"
  played "$OUT/$deck/start-drawn" "$CHAMPIONS/$deck/suite.json" "$champion" "$START" \
    "$TEMPERATURE"
  played "$OUT/$deck/start-against-champion" "$CHAMPIONS/$deck/suite.json" "$START" "$champion"
done
played "$OUT/$CHECK/start-again" "$CHAMPIONS/$CHECK/suite.json" "$RUNS/$CHECK-clusters-mean/960.pt" \
  "$START"
all_done

# shellcheck disable=SC2086
"${python[@]}" tools/champion_opponents_report.py "$CLUSTERS" "$CHAMPIONS" "$OUT" --decks $DECKS \
  --check "$CHECK" | tee "$OUT/report.txt"
