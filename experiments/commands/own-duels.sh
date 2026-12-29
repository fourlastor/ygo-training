#!/usr/bin/env bash
# What the network search finds in a network's own duels among the tournament lists, by the agreed
# screen, on the deals of the first searched games of gen 3 (runs/gen-3/search-taught/searches/chunk-0,
# seed 7100): CHECKPOINT against itself, or against OPPONENT where one is named, GAMES games, into
# OUT/search.json and its txt. Run from the repository root, a job of the queue. What is there already is
# not made again.
set -euo pipefail
CHECKPOINT=${CHECKPOINT:?the network to search}
OUT=${OUT:?the folder of its search}
OPPONENT=${OPPONENT:-$CHECKPOINT}
LISTS=${LISTS:-data/decks/tournament-lists-2011}
GAMES=${GAMES:-1000}
SEED=${SEED:-7100}
SEARCH_THREADS=${SEARCH_THREADS:-24}
DEVICE=${DEVICE:-cuda}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
YGO_EXTRA_DECKS=$(realpath "$LISTS")
export YGO_EXTRA_DECKS

mkdir -p "$OUT"
if [ ! -f "$OUT/search.json" ]; then
  echo "$(date +%H:%M) searching $CHECKPOINT"
  if ! "${python[@]}" tools/network_search.py play "$OUT/search.json.part" --checkpoint "$CHECKPOINT" \
    --opponent "$OPPONENT" --lists "$LISTS" --games "$GAMES" --seed "$SEED" --screen \
    --threads "$SEARCH_THREADS" --device "$DEVICE" --records "$OUT/search.records.jsonl" \
    > "$OUT/search.log" 2>&1; then
    echo "The search of $CHECKPOINT failed:" >&2
    tail -n 20 "$OUT/search.log" >&2
    exit 1
  fi
  mv "$OUT/search.json.part" "$OUT/search.json"
fi
"${python[@]}" tools/network_search.py report "$OUT/search.json" > "$OUT/search.txt"
echo "$(date +%H:%M) $OUT/search.txt"
