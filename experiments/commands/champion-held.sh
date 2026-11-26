#!/usr/bin/env bash
# Arm (c) of experiments/2026-11-26-champion-other-seat.md: the champions' recipe
# (cluster-champions.sh, the `clusters` arm, 960 updates, the mean of the last six
# checkpoints) on DECKS, with START held in the other seat of every duel at its first choice
# and only the champion's own seat learned from (`train --self-play-held`), into RUNS and OUT;
# then each measured on its deck's suite, both seats at their first choice, on the deals the
# deck's champion of the current recipe was measured on (CHAMPIONS/DECK): against START, as
# cluster-champions.sh measures, and against that champion (BASELINE) in the other seat. Then
# tools/champion_held_report.py, into OUT/report.txt, against the current recipe's measures
# (CHAMPIONS/DECK/clusters-960.json, AGAINST/DECK/itself.json).
#
# On the CUDA machine, from the repository root:
#
#   bash experiments/commands/champion-held.sh
set -euo pipefail
DECKS=${DECKS:-game-0010 game-0368 game-0387 malefic game-0089 game-0344}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
CHAMPIONS=${CHAMPIONS:-analysis/many-teachers/champions}
BASELINE=${BASELINE:-runs/cluster-champions}
AGAINST=${AGAINST:-analysis/champion-opponents}
RUNS=${RUNS:-runs/champion-held}
OUT=${OUT:-analysis/champion-held}
LOGS=${LOGS:-$OUT/logs}
PARTS=${PARTS:-run against report}
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-6}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-4}
SLOTS=${SLOTS:-64}
SEED=${SEED:-2012}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for deck in $DECKS; do
  for path in "$CHAMPIONS/$deck/suite.json" "$CHAMPIONS/$deck/start.json" \
    "$CHAMPIONS/$deck/clusters-960.json" "$BASELINE/$deck-clusters-mean/960.pt" \
    "$AGAINST/$deck/itself.json"; do
    if [ ! -f "$path" ]; then
      echo "Missing $path" >&2
      exit 1
    fi
  done
done
mkdir -p "$OUT"
# The decks as a lot of the clusters, and each deck's deals and start as the current
# recipe's champion was measured on them.
# shellcheck disable=SC2086
"${python[@]}" - "$CLUSTERS" "$OUT/decks.json" $DECKS << 'PY'
import json, sys
f = json.load(open(sys.argv[1]))
decks = sys.argv[3:]
bad = [d for d in decks if d not in f["clusters"] or d in set(f["held"])]
if bad:
    sys.exit(f"not decks of the pool, or held out: {bad}")
json.dump({**f, "test": decks}, open(sys.argv[2], "w"))
PY
for deck in $DECKS; do
  mkdir -p "$OUT/$deck"
  for file in suite start; do
    [ -f "$OUT/$deck/$file.json" ] || cp "$CHAMPIONS/$deck/$file.json" "$OUT/$deck/$file.json"
  done
done

if [[ " $PARTS " == *" run "* ]]; then
  env PYTHON="${PYTHON:-}" DEVICE="$DEVICE" CLUSTERS="$OUT/decks.json" ARMS=clusters \
    AT_ONCE="$AT_ONCE" THREADS="$THREADS" POINTS=960 UPDATES=960 RUNS="$RUNS" OUT="$OUT" \
    LOGS="$LOGS" PARTS="run measure" START="$START" \
    TRAIN_ARGS="--self-play-held --opponent-checkpoint $START" \
    bash "$(dirname "${BASH_SOURCE[0]}")/cluster-champions.sh"
fi

failed() {
  grep -q '"error_type"' "$1"
}
# playing FILE SUITE NETWORK OTHER: NETWORK on the suite against OTHER in the other seat,
# each at its first choice, into FILE.json.
playing() {
  local file=$1 suite=$2 network=$3 other=$4
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$other" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}
if [[ " $PARTS " == *" against "* ]]; then
  for deck in $DECKS; do
    file=$OUT/$deck/against-baseline
    if [ ! -f "$file.json" ] || failed "$file.json"; then
      at_once "$deck-against-baseline" playing "$file" "$OUT/$deck/suite.json" \
        "$RUNS/$deck-clusters-mean/960.pt" "$BASELINE/$deck-clusters-mean/960.pt"
    fi
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/champion_held_report.py "$CLUSTERS" "$CHAMPIONS" "$AGAINST" "$OUT" \
    --decks $DECKS --runs "$RUNS" --baseline "$BASELINE" | tee "$OUT/report.txt"
fi
