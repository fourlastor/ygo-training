#!/usr/bin/env bash
# Where a champion's update spends its time on the card, alone and six at once
# (docs/commands.md, its section on a watched update): the champions' recipe
# (cluster-champions.sh, its `clusters` arm, from the pool's batch seven) on PROFILED, and in
# the last setting on the five decks of BESIDE with it, the update at PLACE of PROFILED's run
# watched by PyTorch's profiler (`train --profile-updates`, ygo_training/profiling.py). The
# settings, in their order:
#
#   alone      PROFILED alone, the card to itself;
#   alone-mps  PROFILED alone through an MPS server, as runs at once are;
#   six        PROFILED and BESIDE, six at once through an MPS server, as the
#              development machine makes its champions.
#
# Every run has THREADS engine threads, so that PROFILED's games and pass are the same work
# in all three (the same deals, the same minibatches, their pieces of the card's work one for
# one), and UPDATES updates, so that the others are under way through the watched one. The
# card is sampled every half second (busy, memory, power, clocks, why its clocks are held
# back) and every processor every second. Then tools/card_profile_report.py, into
# REPORT.
#
# From the repository root on the development machine's card, nothing else training:
# some 15 minutes. Each start writes a folder of its own under runs/card-profile.
#
#   bash experiments/commands/card-profile.sh
set -euo pipefail
PYTHON=${PYTHON:-.venv/bin/python}
PROFILED=${PROFILED:-game-0109}
BESIDE=${BESIDE:-game-0255 game-0323 game-0045 game-0468 game-0303}
THREADS=${THREADS:-4}
PLACE=${PLACE:-4}
UPDATES=${UPDATES:-8}
SETTINGS=${SETTINGS:-alone alone-mps six}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
HERE=${HERE:-runs/card-profile/$(date +%Y%m%d-%H%M)}
REPORT=${REPORT:-analysis/card-profile/report.txt}

if pgrep -f -- "-m ygo_training" > /dev/null; then
  echo "A training or measure is running here (pgrep -f -- '-m ygo_training'): the card is not free" >&2
  exit 1
fi
if [ -e "$HERE" ]; then
  echo "$HERE is there already: name another HERE" >&2
  exit 1
fi
for setting in $SETTINGS; do
  case $setting in
    alone | alone-mps | six) ;;
    *)
      echo "SETTINGS names alone, alone-mps and six, not $setting" >&2
      exit 1
      ;;
  esac
done
mkdir -p "$HERE" "$(dirname "$REPORT")"
echo "$(date '+%F %T') card-profile: $PROFILED (update $PLACE watched), beside it $BESIDE; $THREADS threads a run, $UPDATES updates; into $HERE" | tee "$HERE/time.log"
nvidia-smi -q -d PERFORMANCE > "$HERE/clocks-before.txt"

samplers=()
stop_samplers() {
  local pid
  for pid in "${samplers[@]}"; do
    kill "$pid" 2> /dev/null || true
  done
  samplers=()
}
trap stop_samplers EXIT

for setting in $SETTINGS; do
  case $setting in
    alone) at_once=1 decks=$PROFILED ;;
    alone-mps) at_once=2 decks=$PROFILED ;;
    six) at_once=6 decks="$PROFILED $BESIDE" ;;
  esac
  out=$HERE/$setting
  mkdir -p "$out"
  # shellcheck disable=SC2086
  "$PYTHON" - "$CLUSTERS" "$out/teachers.json" $decks << 'PY'
import json, sys
f = json.load(open(sys.argv[1]))
decks = sys.argv[3:]
bad = [d for d in decks if d not in f["clusters"] or d in set(f["held"])]
if bad:
    sys.exit(f"not decks of the pool, or held out: {bad}")
json.dump({**f, "test": decks}, open(sys.argv[2], "w"))
PY
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active \
    --format=csv,noheader,nounits -lms 500 > "$out/card.csv" &
  samplers+=($!)
  LC_ALL=C mpstat -P ALL 1 > "$out/processors.txt" &
  samplers+=($!)
  echo "$(date '+%F %T') $setting begins ($at_once at once)" | tee -a "$HERE/time.log"
  status=0
  env PYTHON="$PYTHON" DEVICE=cuda AT_ONCE=$at_once THREADS="$THREADS" CLUSTERS="$out/teachers.json" \
    ARMS=clusters UPDATES="$UPDATES" POINTS="$UPDATES" STEP="$UPDATES" MEAN_KEPT=1 RUNS="$out" \
    OUT="$out/measures" LOGS="$out/logs" PARTS=run PROFILE_RUN="$PROFILED-clusters" \
    PROFILE_ARGS="--profile-updates $PLACE" \
    bash experiments/commands/cluster-champions.sh > "$out/run.log" 2>&1 || status=$?
  stop_samplers
  echo "$(date '+%F %T') $setting ends ($status)" | tee -a "$HERE/time.log"
  if ((status)); then
    tail -n 20 "$out/run.log" >&2
    exit "$status"
  fi
done
nvidia-smi -q -d PERFORMANCE > "$HERE/clocks-after.txt"
"$PYTHON" tools/card_profile_report.py "$HERE" --profiled "$PROFILED-clusters" --place "$PLACE" \
  --output "$REPORT"
echo "$(date '+%F %T') report: $REPORT" | tee -a "$HERE/time.log"
