#!/usr/bin/env bash
# Champions past 960 updates (agreed on 2026-11-20; told beside the sixty-four, outside
# its design: experiments/2026-11-17-champions-distilled.md, its section on the
# sixty-four). The sixty-four's first job gave its champions the student's 2,048 updates
# (mended in 2883a4db): ten went on past 960 before it was stopped, six of the new decks
# and four of the sixteen made before. Each is measured here as at 960, by its mean of
# the last six checkpoints at its last multiple of 60 (2,040; game-0010, stopped at
# 2,011, at 1,980), on its deck's suite against the start, beside its measure at 960;
# and told as the champions' lengths were (tools/deck_clusters.py lengths-report, here by
# their means): the gain at 960 as a share of the gain at the longer point, and what the
# longer adds. Run from the repository root on the CUDA machine once the sixty-four's
# champions are measured:
#
#   bash experiments/commands/champions-past-960.sh
set -euo pipefail
TEACHERS_FILE=${TEACHERS_FILE:-data/deck-clusters/batch-seven-teachers-64.json}
RUNS=${RUNS:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")

# past POINT DECK...: the decks' champions measured at POINT and told beside 960, into
# MEASURED/past-960-POINT.txt.
past() {
  local point=$1 file=$MEASURED/past-960-$1.json deck
  shift
  for deck in "$@"; do
    if [ ! -f "$MEASURED/$deck/clusters-960.json" ]; then
      echo "Missing $MEASURED/$deck/clusters-960.json: $deck's champion measured at 960" >&2
      exit 1
    fi
  done
  python3 - "$TEACHERS_FILE" "$file" "$@" << 'EOF'
import json
import sys

clusters, out, decks = sys.argv[1], sys.argv[2], sys.argv[3:]
found = json.load(open(clusters))
json.dump({**found, "test": decks}, open(out, "w"), indent=1)
EOF
  CLUSTERS=$file ARMS=clusters UPDATES=960 POINTS=$point RUNS=$RUNS OUT=$MEASURED \
    PARTS=measure AT_ONCE=$AT_ONCE THREADS=$THREADS PYTHON=$PYTHON bash "$here/cluster-champions.sh"
  "${python[@]}" tools/deck_clusters.py lengths-report "$file" "$MEASURED" --arm clusters \
    --points 960 "$point" --output "$MEASURED/past-960-$point.lengths.json" \
    | tee "$MEASURED/past-960-$point.txt"
}

past 2040 game-0213 game-0109 game-0255 game-0323 game-0482 game-0043 game-0286 game-0086 \
  game-0177
past 1980 game-0010
