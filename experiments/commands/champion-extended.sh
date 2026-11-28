#!/usr/bin/env bash
# A champion sixteen times as long (experiments/2026-11-28-champion-extended.md): DECK's
# champion, its run made by tools/second_machine.sh in WORKTREE (RUNS/DECK-clusters, 960
# updates of cluster-champions.sh with HELD=1), continued by the same recipe to each of
# POINTS in turn: by WORKTREE's own cluster-champions.sh, at the commit the run was made at
# (its run.json's trainer_revision), alone on the card with THREADS engine threads. At each
# point the mean of its last six checkpoints (cluster-champions.sh's mean part) is measured
# on the deck's suite against START at its first choice, as its own measure at 960 was
# (MEASURED/DECK/suite.json; MEASURE_THREADS threads and MEASURE_SLOTS slots, which the
# games depend on), into OUT/DECK/clusters-POINT.json, while the training goes on to the
# next point; then tools/champion_extended.py report, into OUT/report.txt and
# OUT/report.json, the points measured so far. Run from the repository root on the
# development machine:
#
#   bash experiments/commands/champion-extended.sh
#
# With the file OUT/stop there, the training stops once the update it is making is made, its
# checkpoint written; the script waits for a measure going on, takes the file away and ends.
# Started again, it goes on from where the run stands.
set -euo pipefail
DECK=${DECK:-game-0104}
POINTS=${POINTS:-1920 3840 7680 15360}
WORKTREE=${WORKTREE:-../ygo-second}
# Within WORKTREE.
RUNS=${RUNS:-runs/cluster-champions}
FIRST=${FIRST:-82800}
THREADS=${THREADS:-24}
DEVICE=${DEVICE:-cuda}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
MEASURE_THREADS=${MEASURE_THREADS:-4}
MEASURE_SLOTS=${MEASURE_SLOTS:-64}
WORKERS=${WORKERS:-24}
SEED=${SEED:-2012}
OUT=${OUT:-analysis/champion-extended}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")

worktree=$(cd "$WORKTREE" && pwd)
out=$(pwd)/$OUT
run=$worktree/$RUNS/$DECK-clusters
for path in "$run/run.json" "$worktree/$RUNS/$DECK-clusters-mean/960.pt" "$START" \
  "$MEASURED/$DECK/suite.json" "$MEASURED/$DECK/start.json" "$MEASURED/$DECK/clusters-960.json"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
made_at=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["trainer_revision"]["commit"])' \
  "$run/run.json")
at=$(git -C "$worktree" rev-parse HEAD)
if [ "$at" != "$made_at" ]; then
  echo "$WORKTREE is at $at; the run was made at $made_at" >&2
  exit 1
fi
mkdir -p "$out/$DECK" "$out/logs"
# The pool's clusters with DECK the one to train, as tools/second_machine.sh gives them.
teachers=$out/teachers.json
python3 - "$CLUSTERS" "$teachers" "$DECK" << 'EOF'
import json
import sys

clusters, out, deck = sys.argv[1:]
found = json.load(open(clusters))
if deck not in found["clusters"] or deck in found["held"]:
    sys.exit(f"{deck}: not a deck of the pool champions are made of")
json.dump({**found, "test": [deck]}, open(out, "w"), indent=1)
EOF
cargo build --release

# trained POINT: the run continued to POINT in WORKTREE, as it was made, and its mean there;
# nothing more once the stop file is there.
trained() {
  local point=$1 part
  for part in run mean; do
    [ ! -f "$out/stop" ] || return 0
    (
      cd "$worktree"
      STOP_FILE=$out/stop AT_ONCE=1 THREADS=$THREADS HELD=1 CLUSTERS=$teachers ARMS=clusters \
        UPDATES=$point POINTS=$point FIRST=$FIRST RUNS=$RUNS OUT=$out/cluster-champions \
        LOGS=$out/logs PARTS=$part DEVICE=$DEVICE PYTHON=$worktree/.venv/bin/python \
        bash experiments/commands/cluster-champions.sh
    )
  done
}

reported() {
  # shellcheck disable=SC2086
  "${python[@]}" tools/champion_extended.py report "$OUT" --deck "$DECK" --points $POINTS \
    --measured "$MEASURED" --clusters "$CLUSTERS" --start "$START" --runs "$worktree/$RUNS" \
    > "$OUT/report.txt"
}

# measured POINT: the mean at POINT on the deck's suite against START, as its 960 was, and
# the report of the points measured so far.
measured() {
  local point=$1 file=$OUT/$DECK/clusters-$1.json
  if [ ! -f "$file" ]; then
    "${python[@]}" -m ygo_training evaluate-suite "$worktree/$RUNS/$DECK-clusters-mean/$point.pt" \
      --opponent-checkpoint "$START" --device "$DEVICE" --workers "$WORKERS" \
      --pool-threads "$MEASURE_THREADS" --pool-slots "$MEASURE_SLOTS" --seed "$SEED" \
      --suite "$MEASURED/$DECK/suite.json" --output "$file.part" > "$out/logs/measure-$point.log" 2>&1
    if grep -q '"error_type"' "$file.part"; then
      echo "A case of $file failed: $file.part" >&2
      return 1
    fi
    mv "$file.part" "$file"
    echo "$(date +%H:%M) $file"
  fi
  reported
}

measuring=
for point in $POINTS; do
  trained "$point"
  [ ! -f "$out/stop" ] || break
  [ -z "$measuring" ] || wait "$measuring"
  measured "$point" &
  measuring=$!
done
[ -z "$measuring" ] || wait "$measuring"
if [ -f "$out/stop" ]; then
  rm -f "$out/stop"
  echo "$(date +%H:%M) Stopped as asked: started again, the run goes on from where it stands"
  exit 0
fi
cat "$OUT/report.txt"
