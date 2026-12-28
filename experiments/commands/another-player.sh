#!/usr/bin/env bash
# Does a player of another kind make as many large mistakes?
# (experiments/2026-12-28-does-another-player-know-better.md): the games of GAMES, played before by
# another player against NETWORK, and NETWORK's own on their deals, each searched at every decision as
# it was played (tools/network_search.py play --follow) by the screen every search is made with, and
# NETWORK's first choice beside each. OUT/search.json. Run from the repository root, a job of the
# queue; made already, it is not made again, and with a STOP_FILE it does not begin once it is there.
#   bash experiments/commands/another-player.sh
set -euo pipefail
NETWORK=${NETWORK:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-03999.pt}
OUT=${OUT:-analysis/gen-3/llm-mistakes/own-duels}
GAMES=${GAMES:-analysis/gen-3/llm-mistakes/follow.json}
SHARDS=${SHARDS:-3}
THREADS=${THREADS:-24}
DEVICE=${DEVICE:-cuda}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
export YGO_EXTRA_DECKS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
  echo "$(date +%H:%M) Asked to stop ($STOP_FILE)"
  exit 0
fi
if [ -f "$OUT/search.json" ]; then
  echo "$OUT/search.json is made already"
  exit 0
fi
mkdir -p "$OUT"
"${python[@]}" tools/network_search.py play "$OUT/search.json" --checkpoint "$NETWORK" \
  --opponent "$NETWORK" --compare "$NETWORK" --follow "$GAMES" --screen 2 3.09 2 \
  --threads "$THREADS" --shards "$SHARDS" --device "$DEVICE"
