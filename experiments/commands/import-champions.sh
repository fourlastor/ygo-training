#!/usr/bin/env bash
# Champions made on a second machine (tools/second_machine.sh), taken into this checkout
# from INBOX and measured as this machine's own (2026-11-19). The second machine brings
# each champion made to INBOX at the paths it has in a checkout
# (runs/cluster-champions/DECK-clusters-mean/960.pt, its run's last checkpoint, run.json,
# metrics.jsonl and weights), and marks it INBOX/sent/DECK once there to its checksums.
# Each deck so marked is copied in here, never over a file this checkout has: a deck
# with a file here that differs from the inbox's (a champion made here too) is left as
# it is here and named. Then each deck brought in whose champion is not measured is
# measured as experiments/commands/many-teachers.sh measures its champions
# (cluster-champions.sh, its measure part): its suite against the start, by the start
# and by the champion's mean at POINTS, into MEASURED/DECK. Run from the repository root
# on the CUDA machine, as a job of its queue:
#
#   bash experiments/commands/import-champions.sh
set -euo pipefail
INBOX=${INBOX:-$HOME/ygo-training/inbox}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
RUNS=${RUNS:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
POINTS=${POINTS:-960}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
PYTHON=${PYTHON:-}
here=$(dirname "${BASH_SOURCE[0]}")

brought=()
for marked in "$INBOX"/sent/*; do
  [ -e "$marked" ] || continue
  deck=$(basename "$marked")
  mapfile -t found < <(cd "$INBOX" && find "$RUNS/$deck-clusters-mean" "$RUNS/$deck-clusters" \
    "$RUNS/$deck-clusters.weights.json" -type f 2> /dev/null | LC_ALL=C sort)
  if [ ! -f "$INBOX/$RUNS/$deck-clusters-mean/$POINTS.pt" ]; then
    echo "$deck: marked sent without its mean at $POINTS in $INBOX" >&2
    continue
  fi
  differs=
  for file in "${found[@]}"; do
    if [ -e "$file" ] && ! cmp -s "$file" "$INBOX/$file"; then
      differs=$file
      break
    fi
  done
  if [ -n "$differs" ]; then
    echo "$deck: $differs here differs from the inbox's; the deck is left as it is here" >&2
    continue
  fi
  for file in "${found[@]}"; do
    [ ! -e "$file" ] || continue
    mkdir -p "$(dirname "$file")"
    cp -p "$INBOX/$file" "$file.part"
    mv "$file.part" "$file"
    cmp -s "$file" "$INBOX/$file"
  done
  brought+=("$deck")
done
echo "$(date +%H:%M) ${#brought[@]} champions in $INBOX, taken in: ${brought[*]:-none}"

# The decks brought whose champion is not measured, as the test decks of the clusters.
mkdir -p "$MEASURED"
unmeasured=()
for deck in "${brought[@]}"; do
  [ -f "$MEASURED/$deck/clusters-$POINTS.json" ] || unmeasured+=("$deck")
done
if ((${#unmeasured[@]} == 0)); then
  echo "Nothing to measure"
  exit 0
fi
python3 - "$CLUSTERS" "$MEASURED/imported.json" "${unmeasured[@]}" << 'EOF'
import json
import sys

clusters, out, decks = sys.argv[1], sys.argv[2], sys.argv[3:]
found = json.load(open(clusters))
json.dump({**found, "test": decks}, open(out, "w"), indent=1)
EOF
CLUSTERS=$MEASURED/imported.json ARMS=clusters POINTS=$POINTS RUNS=$RUNS OUT=$MEASURED \
  PARTS=measure AT_ONCE=$AT_ONCE THREADS=$THREADS PYTHON=$PYTHON bash "$here/cluster-champions.sh"
echo "$(date +%H:%M) measured: ${unmeasured[*]}"
