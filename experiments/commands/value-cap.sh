#!/usr/bin/env bash
# The value's cap, offline (experiments/2026-12-15-value-cap-offline.md): seed B at 16,000 updates
# against itself on its training lists, then values alone fitted on its duels by three shapes and
# two views (tools/value_cap.py). Run from the repository root, a part a job of the queue. PARTS
# names what is made, in its order:
#
#   play         the 330,000 duels, OUT/data (some 31 GB), going on from where they stood
#   deals        the deal's share: 512 deals, 16 plays each, OUT/deals.npz
#   fits-SIZE    the six fits of a size (each view, each shape), AT_ONCE at a time; at 80,000
#                also (a)'s second fit and (a) as wide, both on the seat's view. A fit made is not
#                made again; one stopped begins again.
#   screen-SIZE  the attention block's shape screened (experiments/2026-12-16-attention-block-
#                screen.md): on the seat's view, (c)'s second fit and its five variants of
#                tools/value_cap.py's ATTENTION, AT_ONCE at a time, (c)'s first fit made by fits-SIZE
#   report       the readings of every fit made, OUT/report.txt
#
#   PARTS="play deals" bash experiments/commands/value-cap.sh
#   PARTS="fits-80000 report" bash experiments/commands/value-cap.sh
#   PARTS="fits-20000 fits-300000 report" AT_ONCE=3 bash experiments/commands/value-cap.sh
#   PARTS="screen-80000 report" bash experiments/commands/value-cap.sh
set -euo pipefail
PARTS=${PARTS:-play deals fits-80000 report}
CHECKPOINT=${CHECKPOINT:-runs/gen-3/from-nothing/seed-2016/r3/checkpoints/model-03999.pt}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
OUT=${OUT:-analysis/value-cap}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-18}
AT_ONCE=${AT_ONCE:-4}
# More of tools/value_cap.py fit's options, for a trial at a small size.
read -ra fit_options <<< "${FIT_OPTIONS:-}"
python=(uv run python)
[ -z "${PYTHON:-}" ] || python=("$PYTHON")
export YGO_EXTRA_DECKS=$LISTS
mkdir -p "$OUT/logs"

fits() {
  # The fits of SIZE, each VIEW:SHAPE:SEED, AT_ONCE at a time; fails if any fails.
  local size=$1
  shift
  local fit view shape seed name
  for fit in "$@"; do
    IFS=: read -r view shape seed <<< "$fit"
    name=$view-$shape-$size-s$seed
    rm -f "$OUT/logs/$name.status"
    while [ "$(jobs -rp | wc -l)" -ge "$AT_ONCE" ]; do
      sleep 10
    done
    (
      set +e
      "${python[@]}" tools/value_cap.py fit "$OUT" --view "$view" --shape "$shape" \
        --duels "$size" --seed "$seed" --checkpoint "$CHECKPOINT" --device "$DEVICE" \
        "${fit_options[@]}"
      echo $? > "$OUT/logs/$name.status"
    ) > "$OUT/logs/$name.log" 2>&1 &
  done
  wait
  for fit in "$@"; do
    IFS=: read -r view shape seed <<< "$fit"
    name=$view-$shape-$size-s$seed
    if [ "$(cat "$OUT/logs/$name.status" 2> /dev/null)" != 0 ]; then
      echo "The fit $name failed: $OUT/logs/$name.log" >&2
      exit 1
    fi
  done
}

for part in $PARTS; do
  echo "$(date '+%F %T') $part"
  case $part in
    play)
      "${python[@]}" tools/value_cap.py play "$CHECKPOINT" --lists "$LISTS" --output "$OUT" \
        --device "$DEVICE" --threads "$THREADS"
      ;;
    deals)
      [ -f "$OUT/deals.npz" ] || "${python[@]}" tools/value_cap.py deals "$CHECKPOINT" \
        --lists "$LISTS" --output "$OUT" --device "$DEVICE" --threads "$THREADS"
      ;;
    fits-*)
      size=${part#fits-}
      each=(seat:mean:1 seat:groups:1 seat:attention:1 whole:mean:1 whole:groups:1 whole:attention:1)
      [ "$size" != 80000 ] || each+=(seat:mean:2 seat:wide:1)
      fits "$size" "${each[@]}"
      ;;
    screen-*)
      size=${part#screen-}
      [ -d "$OUT/fits/seat-attention-$size-s1" ] || {
        echo "(c)'s first fit at $size is made by fits-$size first" >&2
        exit 1
      }
      fits "$size" seat:attention:2 seat:attention-1:1 seat:attention-4:1 seat:attention-192:1 \
        seat:attention-token:1 seat:attention-field:1
      ;;
    report)
      "${python[@]}" tools/value_cap.py report "$OUT"
      ;;
    *)
      echo "A part is play, deals, fits-SIZE, screen-SIZE or report, not $part" >&2
      exit 1
      ;;
  esac
done
echo "$(date '+%F %T') done"
