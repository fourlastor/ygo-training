#!/usr/bin/env bash
# What makes a network learn faster? One change at a time to gen 3's recipe from nothing, for its
# first updates (experiments/2026-12-26-what-learns-faster.md): the arm `taken` of
# experiments/commands/from-nothing-arms.sh, made again from the same network of SEED on the same
# lists and deals with the change, and read beside it at the same updates on the same deals. There a
# doubling of the duels is worth some seven points, for one or two to a champion: an hour's run says
# what a day's says of a champion. Run from the repository root, a job of the queue.
#
# CHANGES names the runs to make, one after another, each a change of
# experiments/commands/changes.sh, `full` or `certain` (`train --seat-view`) or several joined by a plus
# (muon+thinned); `recipe` is none.
# PARTS: run, each to LAST updates as from-nothing.sh makes it; measure, its checkpoints after POINTS
# against batch seven on the tournament lists, two games a pairing (READINGS names from-nothing.sh's
# others); mean, the mean of its checkpoints after each of MEAN_OVER updates (tools/mean_checkpoint.py;
# a run keeps them with STEP=25) on those lists and deals, the chance its steps leave in the weights
# taken out. The runs in RUNS/CHANGE, what is read of them in OUT/CHANGE; made already, neither is made
# again, and with a larger LAST a run goes on. tools/learns_faster_report.py reads them.
#
#   CHANGES="muon muon-0.8" bash experiments/commands/from-nothing-changes.sh
set -euo pipefail
CHANGES=${CHANGES:?CHANGES names the changes to make, as muon or fast}
PARTS=${PARTS:-run measure}
SEED=${SEED:-2016}
LAST=${LAST:-1000}
POINTS=${POINTS:-500 1000}
READINGS=${READINGS:-lists}
MEAN_OVER=${MEAN_OVER:-600 700 800 900 1000}
RUNS=${RUNS:-runs/gen-3/what-learns-faster}
OUT=${OUT:-analysis/gen-3/what-learns-faster}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
rate=${RATE:-1e-4}
MADE=0
here=$(dirname "${BASH_SOURCE[0]}")
# shellcheck source=experiments/commands/changes.sh
source "$here/changes.sh"

# averaged NAME: the mean of the checkpoints NAME's run kept after MEAN_OVER updates, measured.
averaged() {
  local run=$RUNS/$1/seed-$SEED made=() update file
  local at=${MEAN_OVER%% *}-${MEAN_OVER##* }
  if [ ! -f "$run/r3/checkpoints/$(printf 'model-%05d.pt' $((${MEAN_OVER##* } / 4 - 1)))" ]; then
    echo "$1 has not made ${MEAN_OVER##* } updates: its mean is measured once it has"
    return 0
  fi
  for update in $MEAN_OVER; do
    file=$run/r3/checkpoints/$(printf 'model-%05d.pt' $((update / 4 - 1)))
    if [ ! -f "$file" ]; then
      echo "Not kept: $file, for the mean of $1's checkpoints (STEP=25 keeps it)" >&2
      return 1
    fi
    made+=("$file")
  done
  local lists=$OUT/$1/seed-$SEED/mean-$at/lists.json
  [ ! -f "$lists" ] || return 0
  mkdir -p "$(dirname "$lists")"
  "${python[@]}" tools/mean_checkpoint.py "${made[@]}" --output "$run/mean-$at.pt"
  YGO_EXTRA_DECKS=${LISTS:-$HOME/ygo-training/tournament-lists-2011} "${python[@]}" -m ygo_training \
    evaluate-suite "$run/mean-$at.pt" \
    --opponent-checkpoint "${BATCH_SEVEN:-runs/expanded-pool/batch-seven-mean/3840.pt}" \
    --together --device "${DEVICE:-cuda}" --workers 24 --pool-threads "${MEAN_THREADS:-16}" \
    --pool-slots 64 --seed 2012 \
    --suite "${SUITES:-analysis/gen-3/from-nothing/suites}/lists.json" --output "$lists.part" > /dev/null
  mv "$lists.part" "$lists"
  echo "$(date +%H:%M) $lists"
}

for name in $CHANGES; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $name does not begin"
    break
  fi
  # The recipe gen 3 takes, as from-nothing-arms.sh's `taken` at an ENTROPY of 0.03.
  NETWORK="--card-rows cards --member-values levels --effect-index kinds --seat-view kept"
  NETWORK="$NETWORK --entropy-coefficient 0.03"
  RATE=$rate
  MINIBATCH=512
  fewer_steps=1
  falls=
  if [ "$name" != recipe ]; then
    for change in ${name//+/ }; do
      # Shown all a player can tell of the duel from its first update (the champions' series widens a
      # trained network for it), or that and what follows from it by elimination.
      if [ "$change" = full ] || [ "$change" = certain ]; then
        NETWORK=${NETWORK/--seat-view kept/--seat-view $change}
        continue
      fi
      if ! changed "$change"; then
        echo "No change is named $change" >&2
        exit 1
      fi
    done
  fi
  settle_rate
  echo "$(date +%H:%M) $name: a rate of $RATE, $NETWORK"
  # Empty, from-nothing.sh would make all its parts.
  parts=${PARTS/mean/}
  if [ -n "${parts// /}" ]; then
    env PARTS="$parts" SEED="$SEED" LAST="$LAST" POINTS="$POINTS" READINGS="$READINGS" \
      SAMPLED="$LAST" EXPLOIT_AT="$LAST" NETWORK="$NETWORK" RATE="$RATE" STOP_FILE="$STOP_FILE" \
      MINIBATCH="$MINIBATCH" \
      RUN="$RUNS/$name/seed-$SEED" OUT="$OUT/$name/seed-$SEED" LOGS="$OUT/$name/seed-$SEED/logs" \
      bash "$here/from-nothing.sh"
  fi
  case " $PARTS " in *" mean "*) averaged "$name" ;; esac
done
