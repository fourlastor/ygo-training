#!/usr/bin/env bash
# Do winning lines hold when the unseen cards are dealt again?
# (experiments/2026-12-28-do-winning-lines-hold.md): TURNS turns NETWORK plays against itself on the
# tournament lists, each searched as whole lines, as the lines of its very deal, and one decision at
# a time (tools/whole_lines.py), shared out among SHARDS processes on one card, THREADS threads in
# all. OUT/seed-SEED/shard-N.json and report.txt. Run from the repository root, a job of the queue;
# a shard made already is not made again, and with a STOP_FILE none begins once it is there.
#   bash experiments/commands/whole-lines.sh
set -euo pipefail
NETWORK=${NETWORK:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-03999.pt}
OUT=${OUT:-analysis/gen-3/whole-lines}
SEED=${SEED:-2029}
TURNS=${TURNS:-300}
SHARDS=${SHARDS:-3}
THREADS=${THREADS:-24}
COPIES=${COPIES:-16}
DEVICE=${DEVICE:-cuda}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
export YGO_EXTRA_DECKS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
into=$OUT/seed-$SEED
mkdir -p "$into"
if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
  echo "$(date +%H:%M) Asked to stop ($STOP_FILE)"
  exit 0
fi
made=()
going=()
for ((shard = 0; shard < SHARDS; shard++)); do
  file=$into/shard-$shard.json
  made+=("$file")
  [ ! -f "$file" ] || continue
  "${python[@]}" tools/whole_lines.py play "$NETWORK" "$file" --turns "$TURNS" --seed "$SEED" \
    --shard "$shard" --shards "$SHARDS" --copies "$COPIES" --threads $((THREADS / SHARDS)) \
    --device "$DEVICE" > "$into/shard-$shard.log" 2>&1 &
  going+=($!)
done
failed=0
for process in "${going[@]}"; do
  wait "$process" || failed=1
done
if [ "$failed" -ne 0 ]; then
  tail -n 5 "$into"/shard-*.log >&2
  exit 1
fi
"${python[@]}" tools/whole_lines.py report "${made[@]}" > "$into/report.part"
mv "$into/report.part" "$into/report.txt"
cat "$into/report.txt"
