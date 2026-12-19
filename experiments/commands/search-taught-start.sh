#!/usr/bin/env bash
# A start taught by the search (experiments/2026-12-19-search-taught-start.md): the teacher's
# searched games. The teacher (TEACHER, the entropy arm's learner at 16,000 updates) searched by
# the agreed screen (tools/network_search.py --screen) against itself held, among the lists of
# LISTS, each seat on any list as training draws its pairs, in chunks: chunk K is GAMES games on
# the deals of seed BASE + K, the held-out chunk HELD_GAMES games on HELD_SEED. Game i of a chunk
# is dealt from its seed + 10,000 i, so chunks of seeds apart by less than 10,000 share no deal,
# nor any with the readings, whose seeds are 2012 and its multiples of 10,000 added. Each chunk's
# search, its games' records and its report into OUT/chunk-K (OUT/held): .json, .records.jsonl,
# .log, .txt. A chunk already made is not made again, so the chunks may be shared out between
# machines and a part stopped goes on where it was. Run from the repository root, a part a job of
# the queue; with STOP_FILE there, no chunk begins.
#
#   PARTS=search CHUNKS="0 1 2" THREADS=24 bash experiments/commands/search-taught-start.sh
#   PARTS=search CHUNKS=held THREADS=24 bash experiments/commands/search-taught-start.sh
#   PARTS=search CHUNKS=0 GAMES=4 OUT=/tmp/trial bash experiments/commands/search-taught-start.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PARTS=${PARTS:-search}
CHUNKS=${CHUNKS:?CHUNKS, the chunks searched: numbers from 0, or held}
TEACHER=${TEACHER:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-03999.pt}
LISTS=${LISTS:-data/decks/tournament-lists-2011}
OUT=${OUT:-runs/gen-3/search-taught/searches}
GAMES=${GAMES:-1000}
BASE=${BASE:-7100}
HELD_SEED=${HELD_SEED:-7199}
HELD_GAMES=${HELD_GAMES:-1028}
THREADS=${THREADS:-24}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-.venv/bin/python}

[ -f "$TEACHER" ] || { echo "No teacher $TEACHER" >&2; exit 1; }
[ -d "$LISTS" ] || { echo "No folder of lists $LISTS" >&2; exit 1; }
YGO_EXTRA_DECKS=$(cd "$LISTS" && pwd)${YGO_EXTRA_DECKS:+:$YGO_EXTRA_DECKS}
export YGO_EXTRA_DECKS
mkdir -p "$OUT"

# search CHUNK: the chunk's search, made where it is not there.
search() {
  local chunk=$1 seed games at
  if [ "$chunk" = held ]; then
    seed=$HELD_SEED
    games=$HELD_GAMES
    at=$OUT/held
  else
    [[ "$chunk" =~ ^[0-9]+$ ]] || { echo "A chunk is a number or held, not $chunk" >&2; exit 2; }
    seed=$((BASE + chunk))
    games=$GAMES
    at=$OUT/chunk-$chunk
    if [ "$seed" = "$HELD_SEED" ]; then
      echo "Chunk $chunk would be dealt as the held-out chunk is" >&2
      exit 2
    fi
  fi
  if [ ! -f "$at.json" ]; then
    echo "$(date '+%H:%M') searching $at: $games games among the lists, seed $seed"
    nice -n 19 "$PYTHON" tools/network_search.py play "$at.json.part" --checkpoint "$TEACHER" \
      --opponent "$TEACHER" --lists "$LISTS" --games "$games" --seed "$seed" \
      --threads "$THREADS" --records "$at.records.jsonl" --screen > "$at.log" 2>&1
    mv "$at.json.part" "$at.json"
  fi
  "$PYTHON" tools/network_search.py report "$at.json" > "$at.txt"
  echo "$(date '+%H:%M') $at searched: $at.txt"
}

for part in $PARTS; do
  case $part in
    search)
      for chunk in $CHUNKS; do
        if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
          echo "$(date '+%H:%M') Asked to stop ($STOP_FILE): chunk $chunk does not begin"
          exit 0
        fi
        search "$chunk"
      done
      ;;
    *)
      echo "A part is search, not $part" >&2
      exit 2
      ;;
  esac
done
