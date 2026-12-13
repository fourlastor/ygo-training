#!/usr/bin/env bash
# A network from nothing against `fourteen-decks` at home, on the five of its decks the
# network knows (experiments/2026-12-11-from-nothing-tournament-lists.md, reading 2, agreed
# on 2026-12-13): each point's checkpoint against `fourteen-decks` on every ordered pairing
# of Blackwing, Lightsworn, Infernity, Gladiator Beasts and Monarchs, 128 games each, 64
# from each seat (eval_suites/from-nothing-fourteen.json), into OUT/POINT/fourteen.json;
# batch seven against it on the same deals, into OUT/fourteen-batch-seven.json; then the
# run's report (tools/from_nothing_report.py, its column `fourteen`) into OUT/report.txt and
# OUT/report.json. A file already measured is kept.
#
#   SEED=2016 OF=4 POINTS="500 1000 2000 4000 8000 16000" \
#     bash experiments/commands/from-nothing-fourteen.sh
#
# The deals are the run's measures' (SUITE_SEED, WORKERS); the threads and slots only set
# the pace, so it can share a card with a run (MEASURE_THREADS, SLOTS).
set -euo pipefail
cd "$(dirname "$0")/../.."

SEED=${SEED:?the seed of the run, as experiments/commands/from-nothing.sh has it}
OF=${OF:-4}
POINTS=${POINTS:-500 1000 2000 4000 8000 16000}
RUN=${RUN:-runs/gen-3/from-nothing/seed-$SEED}
OUT=${OUT:-analysis/gen-3/from-nothing/seed-$SEED}
SUITE=${SUITE:-eval_suites/from-nothing-fourteen.json}
FOURTEEN=${FOURTEEN:-runs/fourteen-decks/quarter/checkpoints/model-06559.pt}
BATCH_SEVEN=${BATCH_SEVEN:-runs/expanded-pool/batch-seven-mean/3840.pt}
SUITE_SEED=${SUITE_SEED:-2012}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-28}
DUELS=${DUELS:-520}
OTHER=${OTHER:-}
read -ra python <<< "${PYTHON:-uv run python}"

learner=$RUN
((OF == 1)) || learner=$RUN/r$((OF - 1))

for file in "$FOURTEEN" "$BATCH_SEVEN" "$SUITE" "$learner/run.json"; do
  if [ ! -f "$file" ]; then
    echo "$file is not there" >&2
    exit 1
  fi
done
origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
  "$learner/run.json")

# played FILE CHECKPOINT: CHECKPOINT against `fourteen-decks` on the suite's deals, into FILE.
played() {
  local file=$1 network=$2
  [ -f "$file" ] && return 0
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$FOURTEEN" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --seed "$SUITE_SEED" --suite "$SUITE" --output "$file.part" > /dev/null
  if grep -q '"error_type"' "$file.part"; then
    echo "A case of $file failed: $file.part" >&2
    return 1
  fi
  mv "$file.part" "$file"
  echo "$(date +%H:%M) $file"
}

for point in $POINTS; do
  network=$(printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + point / OF - 1)))
  if [ ! -f "$network" ]; then
    echo "$(date +%H:%M) $network is not there: measured once it is"
    continue
  fi
  played "$OUT/$point/fourteen.json" "$network"
done
played "$OUT/fourteen-batch-seven.json" "$BATCH_SEVEN"

other=()
[ -z "$OTHER" ] || other=(--other "$OTHER")
# shellcheck disable=SC2086
"${python[@]}" tools/from_nothing_report.py "$OUT" --points $POINTS --duels "$DUELS" "${other[@]}" \
  --output "$OUT/report.json" | tee "$OUT/report.txt"
