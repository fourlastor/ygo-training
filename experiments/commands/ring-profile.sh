#!/usr/bin/env bash
# Where the time of a ring's round goes: timing only, nothing of what is learned is read. Under each
# of SETTINGS, one after another, a ring (experiments/commands/ring.sh) goes on from START for UPDATES
# updates a run with gen 3's recipe that reads the cards, and every run of it watches the same
# updates: CLOCK's by the processor's clock, CARD's with the card's work too, OPERATIONS's by
# PyTorch's operations (`train --profile-clock`, `--profile-card`, `--profile-updates`), the rest as
# they are. The last updates are among CARD's: there the runs before have no games left, and the last
# run's pass has the machine to itself. tools/ring_profile_report.py reads them. Run from the
# repository root, a job of the queue with the machine to itself, and no other program on its
# processors but those a setting begins.
#
# A setting is NAME:OF[:HOW], the runs of its ring, and HOW the programs beside it are run: nice, at
# the queue's own niceness, or idle, under SCHED_IDLE (`chrt --idle 0`, which takes a processor only
# where nothing else wants it); none without. They are BESIDE programs on the processors BESIDE_ON,
# each going over more memory than the caches hold and multiplying matrices, as a network measured
# on the processor does.
#
#   bash experiments/commands/ring-profile.sh
#   SETTINGS="four:4" bash experiments/commands/ring-profile.sh
set -euo pipefail
SETTINGS=${SETTINGS:-four:4 three:3 beside-nice:4:nice beside-idle:4:idle}
START=${START:-runs/gen-3/what-learns-faster/muon+reading+full/seed-2016/r3/checkpoints/model-00999.pt}
reading="--card-rows cards --member-values levels --effect-index kinds --seat-view full"
NETWORK=${NETWORK:-$reading --entropy-coefficient 0.03 --optimizer muon --answer-layers 2}
UPDATES=${UPDATES:-18}
WARM=${WARM:-3}
CLOCK=${CLOCK:-7-8}
CARD=${CARD:-11-12,17-18}
OPERATIONS=${OPERATIONS:-15}
THREADS=${THREADS:-36}
BUILDERS=${BUILDERS:-3}
MINIBATCH=${MINIBATCH:-512}
BESIDE=${BESIDE:-14}
BESIDE_ON=${BESIDE_ON:-10-23}
RUNS=${RUNS:-runs/gen-3/ring-profile}
OUT=${OUT:-analysis/gen-3/ring-profile}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
if [ ! -f "$START" ]; then
  echo "Missing $START, the checkpoint every setting goes on from" >&2
  exit 1
fi

others=()
end_others() {
  local pid
  for pid in "${others[@]}"; do
    kill "$pid" 2> /dev/null || true
  done
  others=()
}
trap end_others EXIT

# begin_others HOW: the programs beside a setting.
begin_others() {
  local how=() count
  case $1 in
    nice) how=(nice -n 19) ;;
    idle) how=(chrt --idle 0) ;;
    *)
      echo "Programs beside a ring are run nice or idle, not $1" >&2
      return 1
      ;;
  esac
  for ((count = 0; count < BESIDE; count++)); do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$BESIDE_ON" "${how[@]}" "${interpreter[@]}" -c '
import numpy as np
wide = np.ones(1 << 24, dtype=np.float32)
square = np.random.default_rng(0).random((256, 256), dtype=np.float32)
while True:
    wide *= 1.0
    for _ in range(20):
        square @ square
' &
    others+=($!)
  done
}

# The interpreter itself, so that the process begun is the one to end.
interpreter=("$("${python[@]}" -c 'import sys; print(sys.executable)')")
mkdir -p "$OUT"
names=()
for setting in $SETTINGS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $setting does not begin"
    break
  fi
  IFS=: read -r name of how <<< "$setting"
  echo "$(date +%H:%M) $name: a ring of $of${how:+, $BESIDE programs beside it, $how}"
  [ -z "$how" ] || begin_others "$how"
  machine="--pool-yields"
  [ -z "$CLOCK" ] || machine="$machine --profile-clock $CLOCK"
  [ -z "$CARD" ] || machine="$machine --profile-card $CARD"
  [ -z "$OPERATIONS" ] || machine="$machine --profile-updates $OPERATIONS"
  last=$((UPDATES * of))
  # What else the processors were at, by its command alone: a program beside a ring counts.
  ps -eo ni,cls,pcpu,comm --sort=-pcpu | sed -n 1,25p > "$OUT/$name-beside.txt" || true
  env PARTS=run OF="$of" LAST="$last" POINTS="$last" SAMPLED="$last" EXPLOIT_AT="$last" \
    NETWORK="$NETWORK" START="$START" THREADS="$THREADS" BUILDERS="$BUILDERS" MACHINE="$machine" \
    MINIBATCH="$MINIBATCH" STOP_FILE="$STOP_FILE" RUN="$RUNS/$name" OUT="$OUT/$name" \
    LOGS="$OUT/$name/logs" PYTHON="$PYTHON" bash "$here/from-nothing.sh"
  end_others
  names+=("$name")
done
"${python[@]}" tools/ring_profile_report.py "$RUNS" "${names[@]}" --warm "$WARM" | tee "$OUT/report.txt"
