#!/usr/bin/env bash
# How short a champion can be (experiments/2026-11-17-champions-distilled.md, told beside
# the sixteen teachers): each champion of TEACHERS_FILE's test decks, its single checkpoint
# at each of POINTS, on its deck's suite against the start, beside its mean of 960 and the
# start's games measured by experiments/commands/many-teachers.sh (MEASURED/DECK). Run
# from the repository root on the CUDA machine once those champions and their measures
# exist. Nothing is trained. AT_ONCE measures go at a time through MPS, THREADS threads each:
# six and four, as many-teachers.sh measures the champions.
#
#   bash experiments/commands/champion-lengths.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
WORKERS=${WORKERS:-24}
# A measure's duels in flight a thread: 64 play some 1.46 times the games of 16, six
# measures at once, and ended no game otherwise (experiments/commands/measure-speed.sh,
# 2026-11-19; docs/commands.md, `evaluate-suite`).
SLOTS=${SLOTS:-64}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
FIRST=${FIRST:-82800}
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers.json}
RUNS=${RUNS:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
POINTS=${POINTS:-120 240 480 960}
SEED=${SEED:-2012}
LOGS=${LOGS:-$MEASURED/logs}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

mapfile -t tests < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["test"]))' "$TEACHERS_FILE")
for deck in "${tests[@]}"; do
  for needed in "$MEASURED/$deck/suite.json" "$MEASURED/$deck/start.json"; do
    if [ ! -f "$needed" ]; then
      echo "Missing $needed: experiments/commands/many-teachers.sh measures the champions first" >&2
      exit 1
    fi
  done
  for point in $POINTS; do
    checkpoint=$(printf '%s/%s-clusters/checkpoints/model-%05d.pt' "$RUNS" "$deck" $((FIRST + point - 1)))
    if [ ! -f "$checkpoint" ]; then
      echo "Missing $checkpoint, $deck's champion at $point updates" >&2
      exit 1
    fi
  done
done
cargo build --release

failed() {
  grep -q '"error_type"' "$1"
}
# playing FILE SUITE CHECKPOINT: the checkpoint on the suite against START, into FILE.json.
playing() {
  local file=$1 suite=$2 network=$3
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

for deck in "${tests[@]}"; do
  for point in $POINTS; do
    file=$MEASURED/$deck/single-$point
    [ -f "$file.json" ] && ! failed "$file.json" && continue
    checkpoint=$(printf '%s/%s-clusters/checkpoints/model-%05d.pt' "$RUNS" "$deck" $((FIRST + point - 1)))
    at_once "$deck-single-$point" playing "$file" "$MEASURED/$deck/suite.json" "$checkpoint"
  done
done
all_done

# shellcheck disable=SC2086
"${python[@]}" tools/deck_clusters.py lengths-report "$TEACHERS_FILE" "$MEASURED" --points $POINTS \
  | tee "$MEASURED/lengths.txt"
