#!/usr/bin/env bash
# How fast a machine makes gen 3's recipe, by how its threads are laid out: timing only, nothing of
# what is learned is read. A ring of four (experiments/commands/ring.sh) goes on from START for
# UPDATES updates under each of SETTINGS, one after another, and tools/ring_pace.py reads each one's
# rows past the first WARM: how long a round of the ring took, and what its runs waited for. Run from
# the repository root, a job of the queue with the machine to itself.
#
# A setting is NAME:THREADS:BUILDERS:MINIBATCH, the threads of the machine's duels (shared out among
# the four runs, and more than the machine has where a run's stand idle while others make their
# passes), those that build a pass's minibatches, and a minibatch's decisions; a fifth part, yields,
# has the duels' threads give way to every other (`train --pool-yields`), and a sixth, padded, has
# the passes work out every place their minibatches are padded with (`train --padded-minibatches`).
# NETWORK is START's own flags: gen 3's first recipe unless it is given.
#
#   bash experiments/commands/ring-pace.sh
#   SETTINGS="padded:36:3:512:yields:padded held:36:3:512:yields" START=... NETWORK=... \
#     bash experiments/commands/ring-pace.sh
set -euo pipefail
SETTINGS=${SETTINGS:-one:24:1:512 three:24:3:512 more:36:3:512 yields:36:3:512:yields wide:36:3:1024:yields}
START=${START:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016/r3/checkpoints/model-00249.pt}
UPDATES=${UPDATES:-100}
WARM=${WARM:-6}
RUNS=${RUNS:-runs/gen-3/ring-pace}
OUT=${OUT:-analysis/gen-3/ring-pace}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
if [ ! -f "$START" ]; then
  echo "Missing $START, the checkpoint every setting goes on from" >&2
  exit 1
fi
first="--card-rows cards --member-values levels --effect-index kinds --seat-view kept"
NETWORK=${NETWORK:-$first --entropy-coefficient 0.03}
names=()
for setting in $SETTINGS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $setting does not begin"
    break
  fi
  IFS=: read -r name threads builders minibatch yields padded <<< "$setting"
  machine=
  [ -z "$yields" ] || machine=--pool-yields
  [ -z "$padded" ] || machine="$machine --padded-minibatches"
  echo "$(date +%H:%M) $name: $threads threads for the duels, $builders for the minibatches of $minibatch $machine"
  env PARTS=run LAST="$UPDATES" POINTS="$UPDATES" SAMPLED="$UPDATES" EXPLOIT_AT="$UPDATES" \
    NETWORK="$NETWORK" START="$START" THREADS="$threads" BUILDERS="$builders" MACHINE="$machine" \
    MINIBATCH="$minibatch" STOP_FILE="$STOP_FILE" RUN="$RUNS/$name" OUT="$OUT/$name" \
    LOGS="$OUT/$name/logs" PYTHON="$PYTHON" bash "$here/from-nothing.sh"
  names+=("$name")
done
mkdir -p "$OUT"
"${python[@]}" tools/ring_pace.py "$RUNS" "${names[@]}" --warm "$WARM" | tee "$OUT/report.txt"
