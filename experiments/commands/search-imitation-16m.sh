#!/usr/bin/env bash
# The search imitation at 16M (experiments/2026-12-22-search-imitation-16m.md): the students of
# experiments/commands/search-imitation-from-nothing.sh taught again as they were, the same
# searched games in the same order as many times, each a network twice as wide (embedding 192,
# hidden 384, a card's identity two halves as theirs). Its parts, in their order (PARTS):
#
# search. A second thousand games held out, the teacher searched against itself as in every chunk,
#   chunk 98 (its seed 7198), taught to none.
# students, gate, measured. That command's: the two students at once; the gate, with the 7M students
#   (AGAINST) asked beside at every point and what the corrections teach at 16M less what they teach
#   at 7M (READINGS/gate/told.txt), the same in chunks 0 and 19, which they were taught, and in
#   chunk 98; each student measured at its last checkpoint.
#
# Then the record's readings: the two sets of new games told together (READINGS/gate/new.txt) and
# the two chunks taught (READINGS/gate/taught.txt), at every point. Every setting of that command is
# given here as it is given there. Run from the repository root, a job of the queue:
#
#   THREADS=20 bash experiments/commands/search-imitation-16m.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PARTS=${PARTS:-search students gate measured}
export CHUNKS=${CHUNKS:-98}
export TAUGHT_CHUNKS=${TAUGHT_CHUNKS:-0 19 98}
export BRANCH_NETWORK=${BRANCH_NETWORK:---embedding-dim 192 --hidden-dim 384}
export BRANCHES=${BRANCHES:-runs/gen-3/search-taught/fresh-16m}
export READINGS=${READINGS:-analysis/gen-3/search-taught/fresh-16m}
export AGAINST=${AGAINST:-runs/gen-3/search-taught/fresh}
export AGAINST_NAME=7m
export GATE_POINTS=${GATE_POINTS:-40 80 160 320 640 1280}
PYTHON=${PYTHON:-.venv/bin/python}
bash experiments/commands/search-imitation-from-nothing.sh

pairs=()
between=()
for point in $GATE_POINTS; do
  pairs+=("searched-$point=replayed-$point" "7m-searched-$point=7m-replayed-$point"
    "searched-$point=7m-searched-$point" "replayed-$point=7m-replayed-$point")
  between+=(--between "searched-$point=replayed-$point:7m-searched-$point=7m-replayed-$point")
done
# together TO ONE OTHER: two searches' decisions read as one, where the gate asked both.
together() {
  [ -f "$2" ] && [ -f "$3" ] || return 0
  "$PYTHON" tools/every_answer.py told "$2" "${pairs[@]}" "${between[@]}" --also "$3" > "$1"
  echo "$(date '+%H:%M') told together: $1"
}
gate=$READINGS/gate
together "$gate/new.txt" "$gate/mistakes.json" "$gate/chunk-98/mistakes.json"
together "$gate/taught.txt" "$gate/chunk-0/mistakes.json" "$gate/chunk-19/mistakes.json"
