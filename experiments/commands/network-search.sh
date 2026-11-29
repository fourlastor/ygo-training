#!/usr/bin/env bash
# A search with the network as its judge (experiments/2026-11-29-network-search.md):
# game-0104's champion at 960 updates searched, its 15,360 beside it, then at 15,360,
# each against batch seven held, one game against each deck met on its measure's deals.
#
#   bash experiments/commands/network-search.sh          # both arms, then the rules read
#   GAMES=24 OUT=/tmp/trial bash experiments/commands/network-search.sh   # a trial
#
# PARTS: "960 15360" (default), either alone. The search runs at the lowest priority, so that
# whatever else the machine does comes first; THREADS engine threads (24 by default), kept to
# the processors CORES lists (taskset's list, e.g. 12-23; every one by default).
set -euo pipefail
cd "$(dirname "$0")/../.."

PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-../ygo-second/runs/cluster-champions/game-0104-clusters-mean}
OUT=${OUT:-analysis/network-search}
PARTS=${PARTS:-960 15360}
THREADS=${THREADS:-24}
CORES=${CORES:-}
low=(nice -n 19)
[[ -z $CORES ]] || low+=(taskset -c "$CORES")
SUITE=analysis/many-teachers/champions/game-0104/suite.json
HELD=runs/expanded-pool/batch-seven-mean/3840.pt
declare -A MEASURED=(
    [960]=analysis/many-teachers/champions/game-0104/clusters-960.json
    [15360]=analysis/champion-extended/game-0104/clusters-15360.json
)
mkdir -p "$OUT"

for point in $PARTS; do
    beside=()
    if [[ $point == 960 ]]; then
        beside=(--compare "$RUNS/15360.pt")
    fi
    "${low[@]}" "$PYTHON" tools/network_search.py play "$OUT/$point.json" \
        --checkpoint "$RUNS/$point.pt" --opponent "$HELD" --suite "$SUITE" "${beside[@]}" \
        --threads "$THREADS" ${GAMES:+--games "$GAMES"} > "$OUT/$point.log" 2>&1
    "$PYTHON" tools/network_search.py report "$OUT/$point.json" \
        --measured "${MEASURED[$point]}" > "$OUT/$point.txt"
done
if [[ -f $OUT/960.json && -f $OUT/15360.json ]]; then
    "$PYTHON" tools/network_search.py decide "$OUT/960.json" "$OUT/15360.json" \
        > "$OUT/decided.txt"
fi
