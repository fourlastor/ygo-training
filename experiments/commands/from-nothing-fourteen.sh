#!/usr/bin/env bash
# A network from nothing against `fourteen-decks` at both their homes
# (experiments/2026-12-11-from-nothing-tournament-lists.md, reading 2, agreed on 2026-12-13).
# At the home of `fourteen-decks`: each point's checkpoint against it on every ordered pairing
# of its Blackwing, Lightsworn, Infernity, Gladiator Beasts and Monarchs, 128 games each, 64
# from each seat (eval_suites/from-nothing-fourteen.json), into OUT/POINT/fourteen.json. At
# the network's: the same on five of the lists it trained on, one of each of those
# archetypes (eval_suites/from-nothing-fourteen-lists.json, the lists from LISTS), into
# OUT/POINT/fourteen-lists.json. Batch seven against it on the same deals, once at each home,
# into OUT/fourteen-batch-seven.json and OUT/fourteen-lists-batch-seven.json; then the run's
# report (tools/from_nothing_report.py, its columns `fourteen` and `fourteen-lists`) into
# OUT/report.txt and OUT/report.json. A file already measured is kept.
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
LISTS_SUITE=${LISTS_SUITE:-eval_suites/from-nothing-fourteen-lists.json}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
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

for file in "$FOURTEEN" "$BATCH_SEVEN" "$SUITE" "$LISTS_SUITE" "$learner/run.json"; do
  if [ ! -f "$file" ]; then
    echo "$file is not there" >&2
    exit 1
  fi
done
if ! ls "$LISTS"/tl-*.ydk > /dev/null 2>&1; then
  echo "No list is staged in $LISTS (tools/tournament_lists.py stage)" >&2
  exit 1
fi
origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
  "$learner/run.json")

# played FILE CHECKPOINT SUITE [LISTS]: CHECKPOINT against `fourteen-decks` on the suite's
# deals, into FILE; the decks of LISTS brought in beside the pool's where it is given.
played() {
  local file=$1 network=$2 suite=$3 extra=()
  [ -f "$file" ] && return 0
  [ -z "${4:-}" ] || extra=("YGO_EXTRA_DECKS=$4")
  mkdir -p "$(dirname "$file")"
  env "${extra[@]}" "${python[@]}" -m ygo_training evaluate-suite "$network" \
    --opponent-checkpoint "$FOURTEEN" --device "$DEVICE" --workers "$WORKERS" \
    --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" --seed "$SUITE_SEED" \
    --suite "$suite" --output "$file.part" > /dev/null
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
  played "$OUT/$point/fourteen.json" "$network" "$SUITE"
  played "$OUT/$point/fourteen-lists.json" "$network" "$LISTS_SUITE" "$LISTS"
done
played "$OUT/fourteen-batch-seven.json" "$BATCH_SEVEN" "$SUITE"
played "$OUT/fourteen-lists-batch-seven.json" "$BATCH_SEVEN" "$LISTS_SUITE" "$LISTS"

other=()
[ -z "$OTHER" ] || other=(--other "$OTHER")
# shellcheck disable=SC2086
"${python[@]}" tools/from_nothing_report.py "$OUT" --points $POINTS --duels "$DUELS" "${other[@]}" \
  --output "$OUT/report.json" | tee "$OUT/report.txt"
