#!/usr/bin/env bash
# The newest design from nothing on the whole pool's decks, corrected for waste from its first update
# (experiments/2026-12-31-the-whole-pool-from-nothing.md), read beside the same design's network of the
# tournament lists alone after as many updates. Run from the repository root, a job of the queue.
#
# The lists learned are the tournament lists (LISTS) and the new decks (NEW) that
# experiments/commands/wider-pool.sh learned, every kind and every theme alike, by its files in WIDER
# (split.json, every-kind.json), so that the lists it held out are held out here. PARTS names what is
# made, in its order:
#
# run. DESIGN to LAST updates (experiments/commands/from-nothing-changes.sh), into RUNS.
# measure. After each of POINTS, and PLAIN's network after LAST, against gen 1's network (OTHER) on the
#   five groups of the wider pool's suites, the same deals: OUT/whole/POINT and OUT/plain/LAST.
# report. tools/wider_pool.py report, the gains over PLAIN's, into OUT/report.txt and OUT/report.json.
#
# With SHARES, the groups of lists and their shares of the seats as tools/wider_pool.py shares takes
# them (0.5=data/deck-clusters/tournament-lists-2011.json 0.1=hand-made), the run learns every list
# of them, nothing held out, and MORE names the folders of lists beside LISTS and NEW, by colons. Its
# gains are told over PLAIN's network after PLAIN_AT updates.
#
# What is there already is not made again. Asked to stop (STOP_FILE, a queue's pause), the run stops at
# the end of an update and goes on from there, and no measure is begun.
set -euo pipefail
PARTS=${PARTS:-run measure report}
DESIGN=${DESIGN:-muon+reading+full+tidy-0.03}
SEED=${SEED:-2016}
LAST=${LAST:-4000}
POINTS=${POINTS:-$LAST 2000 1000}
RUNS=${RUNS:-runs/gen-3/whole-pool}
OUT=${OUT:-analysis/gen-3/whole-pool}
WIDER=${WIDER:-runs/gen-3/wider-pool}
SUITES=${SUITES:-analysis/gen-3/wider-pool/suites}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
NEW=${NEW:-$HOME/ygo-training/new-decks-2026-12-25}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
SHARES=${SHARES:-}
MORE=${MORE:-}
PLAIN_AT=${PLAIN_AT:-$LAST}
PLAIN=${PLAIN:-runs/gen-3/what-learns-faster/muon+reading+full/seed-2016/r3/checkpoints}
OTHER=${OTHER:-runs/expanded-pool/batch-seven-mean/3840.pt}
SUITE_SEED=${SUITE_SEED:-2012}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
MEASURE_THREADS=${MEASURE_THREADS:-16}
SLOTS=${SLOTS:-64}
OF=${OF:-4}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
run=$RUNS/$DESIGN/seed-$SEED

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

weights=$WIDER/every-kind.json
folders=$LISTS:$NEW${MORE:+:$MORE}
if [ -n "$SHARES" ]; then
  weights=$OUT/shares.json
  if [ ! -f "$weights" ]; then
    # shellcheck disable=SC2086
    "${python[@]}" tools/wider_pool.py shares "$weights" $SHARES
  fi
fi

for file in "$WIDER/split.json" "$weights" "$SUITES/tournament.json" "$OTHER"; do
  if [ ! -f "$file" ]; then
    echo "Missing $file (experiments/commands/wider-pool.sh)" >&2
    exit 1
  fi
done

if [[ " $PARTS " == *" run "* ]]; then
  if [ -n "$SHARES" ]; then
    learners=$("${python[@]}" -c 'import json, sys
print(",".join(sorted({name for pair in json.load(open(sys.argv[1])) for name in pair.split(">")})))' \
      "$weights")
  else
    learners=$("${python[@]}" -c 'import json, sys
kinds, split = (json.load(open(path)) for path in sys.argv[1:])
print(",".join([*sorted(kinds["clusters"]), *split["learned"]]))' "$KINDS" "$WIDER/split.json")
  fi
  env CHANGES="$DESIGN" PARTS=run SEED="$SEED" LAST="$LAST" POINTS="$LAST" RUNS="$RUNS" \
    OUT="$OUT/runs" LISTS="$folders" LEARNERS="$learners" WEIGHTS="$weights" UNSEEN= \
    OF="$OF" WORKERS="$WORKERS" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" \
    bash "$here/from-nothing-changes.sh"
fi

# measured NETWORK/POINT CHECKPOINT: the network on every group.
measured() {
  local suite file
  if [ ! -f "$2" ]; then
    echo "Not made yet: $2"
    return
  fi
  for suite in "$SUITES"/*.json; do
    file=$OUT/$1/$(basename "$suite" .json).json
    ! asked || return 0
    [ ! -f "$file" ] || continue
    mkdir -p "$(dirname "$file")"
    YGO_EXTRA_DECKS=$folders "${python[@]}" -m ygo_training evaluate-suite "$2" \
      --opponent-checkpoint "$OTHER" --together --device "$DEVICE" --workers "$WORKERS" \
      --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" --seed "$SUITE_SEED" \
      --suite "$suite" --output "$file.part" > /dev/null
    "${python[@]}" tools/wider_pool.py whole "$file.part"
    mv "$file.part" "$file"
    echo "$(date +%H:%M) $file"
  done
}

if [[ " $PARTS " == *" measure "* ]]; then
  measured "plain/$PLAIN_AT" "$(printf '%s/model-%05d.pt' "$PLAIN" $((PLAIN_AT / OF - 1)))"
  for point in $POINTS; do
    measured "whole/$point" \
      "$(printf '%s/r%d/checkpoints/model-%05d.pt' "$run" $((OF - 1)) $((point / OF - 1)))"
  done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/wider_pool.py report "$OUT" --start "plain/$PLAIN_AT" | tee "$OUT/report.txt"
fi
