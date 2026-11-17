#!/usr/bin/env bash
# A champion of its mirror against the pool's network (experiments/2026-11-02-expanded-pool.md,
# "Outside the mirror against the pool's network"): whether the network a champion is
# measured against hides some of what it lacks against decks it never met. Run from the
# repository root, on any device: a processor plays the card's games.
#
# For each side, Blackwing alone playing Blackwing and cyber-old playing Cyber, and each
# OPPONENT, all71 and the pool's network (POOL), playing each deck outside the thirteen
# at its first choice, GAMES games a deck from both seats, the same deals for all:
#
#   OUT/OPPONENT/SIDE-POINT.json   the champion after POINT updates of PPO
#   OUT/OPPONENT/SIDE-all71.json   all71 playing the side's deck
#   OUT/OPPONENT/SIDE-pool.json    the pool's network playing it, beside
#
# Then the report (tools/outside_the_mirror_pool_report.py), into OUT/report.txt.
# About an hour on sixteen of the development machine's cores.
#   OMP_NUM_THREADS=8 taskset -c 8-23 nice -n 10 bash experiments/commands/outside-the-mirror-pool.sh
set -euo pipefail
DEVICE=${DEVICE:-cpu}
WORKERS=${WORKERS:-16}
THREADS=${THREADS:-16}
SLOTS=${SLOTS:-16}
SEED=${SEED:-2012}
GAMES=${GAMES:-128}
COPY=${COPY:-240}
POINTS=${POINTS:-480 600 720}
ALL71=${ALL71:-runs/seventy-one-decks/all71/checkpoints/model-27599.pt}
POOL=${POOL:-runs/expanded-pool/batch-seven-mean/3840.pt}
ALONE=${ALONE:-runs/two-decks/blackwing}
CYBER=${CYBER:-runs/cyber-champion/cyber-old}
OUT=${OUT:-analysis/outside-the-mirror-pool}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")

# Each side: its file stem, its champion's run and its panel of the decks outside the
# thirteen (experiments/commands/outside-the-mirror.sh's).
sides=(
  "blackwing $ALONE eval_suites/blackwing-against-others-checkpoint.json"
  "cyber $CYBER eval_suites/cyber-against-others-checkpoint.json"
)
# checkpoint RUN POINT: the champion's checkpoint after POINT updates of PPO past its copy.
checkpoint() {
  printf '%s/checkpoints/model-%05d.pt' "$1" $((COPY + $2 - 1))
}
for path in "$ALL71" "$POOL"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
for told in "${sides[@]}"; do
  read -r stem run panel <<< "$told"
  [ -f "$panel" ] || { echo "Missing $panel" >&2; exit 1; }
  for point in $POINTS; do
    [ -f "$(checkpoint "$run" "$point")" ] || { echo "Missing $(checkpoint "$run" "$point")" >&2; exit 1; }
  done
done
mkdir -p "$OUT/suites" "$OUT/all71" "$OUT/pool"

# suite FILE SUITE NETWORK OPPONENT: NETWORK in the learner's seat of SUITE against
# OPPONENT, with how each game ended, into OUT/FILE.json.
suite() {
  local file=$1 played=$2 network=$3 opponent=$4
  if [ ! -f "$OUT/$file.json" ]; then
    "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$opponent" \
      --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
      --seed "$SEED" --suite "$played" --output "$OUT/$file.json.part" > /dev/null
    mv "$OUT/$file.json.part" "$OUT/$file.json"
    echo "$(date +%H:%M) $file"
  fi
}

for told in "${sides[@]}"; do
  read -r stem run panel <<< "$told"
  # The panel at GAMES games a deck.
  played=$OUT/suites/$stem.json
  python3 - "$panel" "$GAMES" "$played" <<'SCRIPT'
import json, sys
suite = json.load(open(sys.argv[1]))
suite["name"] = f"{suite['name']}-{sys.argv[2]}"
for case in suite["cases"]:
    case["games"] = int(sys.argv[2])
json.dump(suite, open(sys.argv[3], "w"), indent=1)
SCRIPT
  for name in all71 pool; do
    opponent=$ALL71
    [ "$name" = all71 ] || opponent=$POOL
    for point in $POINTS; do
      suite "$name/$stem-$point" "$played" "$(checkpoint "$run" "$point")" "$opponent"
    done
    suite "$name/$stem-all71" "$played" "$ALL71" "$opponent"
    suite "$name/$stem-pool" "$played" "$POOL" "$opponent"
  done
done
# shellcheck disable=SC2086
"${python[@]}" tools/outside_the_mirror_pool_report.py "$OUT" --points $POINTS | tee "$OUT/report.txt"
