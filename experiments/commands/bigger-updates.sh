#!/usr/bin/env bash
# Bigger updates (experiments/2026-11-17-bigger-updates.md): whether an update of PPO of
# twice the duels learns as much for the duels it plays, so that several machines could
# share one run. Run from the repository root on the CUDA machine. PARTS names what is
# made, in its order:
#
# run. The first half of batch seven again (experiments/commands/pool-batch-seven.sh's
# decks, distillation and settings, by experiments/commands/pool-batch.sh's run) from
# START, in two arms: UPDATES updates of DUELS duels, a checkpoint every STEP, and half as
# many updates of twice the duels, a checkpoint every half STEP, in minibatches of the same
# size: the same duels and as many steps of the optimizer. Both at once through MPS, each
# with THREADS of the processor's threads; an arm stopped (the card's memory, which two
# runs share) goes on from its last checkpoint, TRIES times at most.
#
# measure. Into OUT, by START and by each arm's mean of its last MEAN_KEPT checkpoints at
# its half and its end: each new deck against START at each old deck (SUITE), the same
# deals for every network.
#
# report. tools/bigger_updates_report.py, into OUT/report.txt.
#
#   bash experiments/commands/bigger-updates.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-2}
THREADS=${THREADS:-10}
WORKERS=${WORKERS:-24}
SLOTS=${SLOTS:-16}
PARTS=${PARTS:-run measure report}
START=${START:-runs/expanded-pool/batch-six-pooled-mean/7680.pt}
FIRST=${FIRST:-78960}
DISTILL_SECOND=${DISTILL_SECOND:-runs/seventy-one-champions/ppo-mean/21900.pt}
RUNS=${RUNS:-runs/bigger-updates}
OUT=${OUT:-analysis/bigger-updates}
LOGS=${LOGS:-$OUT/logs}
SUITE=${SUITE:-eval_suites/pool-batch-bigger-updates-pairings-checkpoint.json}
DUELS=${DUELS:-520}
UPDATES=${UPDATES:-1920}
STEP=${STEP:-60}
MEAN_KEPT=${MEAN_KEPT:-6}
TRIES=${TRIES:-5}
SEED=${SEED:-2012}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for path in "$START" "$DISTILL_SECOND" "$SUITE"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
if ((UPDATES % 4 || STEP % 2)); then
  echo "UPDATES is a multiple of 4 and STEP of 2: the larger arm has half of each" >&2
  exit 1
fi
mkdir -p "$RUNS" "$OUT"
# The arms: name, duels an update, updates, a checkpoint every.
arms=("$DUELS $DUELS $UPDATES $STEP" "$((2 * DUELS)) $((2 * DUELS)) $((UPDATES / 2)) $((STEP / 2))")

# arm NAME DUELS UPDATES STEP: batch seven's first half at that size, gone on from its
# last checkpoint where it stops.
arm() {
  local name=$1 duels=$2 updates=$3 step=$4 try in_flight
  in_flight=$((2 * duels))
  for ((try = 1; try <= TRIES; try++)); do
    if RUN=bigger-updates-$name RUNS=$RUNS OUT=$OUT/$name NETWORK=$START PARTS=run \
      FIRST=$FIRST UPDATES=$updates STEP=$step POINTS="$((updates / 2)) $updates" \
      OLD_POINTS=$updates DUELS=$duels IN_FLIGHT=$in_flight THREADS=$THREADS \
      FAST_SLOTS=$(((in_flight + THREADS - 1) / THREADS)) WORKERS=$WORKERS SEED=$SEED \
      NEW=$(printf "game-%04d," $(seq 370 378) $(seq 380 396) $(seq 398 484) | sed "s/,$//") \
      EARLIER=$(printf "game-%04d," $(seq 1 36) $(seq 38 64) $(seq 66 92) $(seq 94 166) \
        $(seq 168 170) $(seq 172 232) $(seq 234 334) $(seq 336 369) | sed "s/,$//") \
      OLD_SCALE=0.4 DISTILL_REFERENCE=$START DISTILL_SECOND=$DISTILL_SECOND \
      PAIRINGS=eval_suites/pool-batch-seven-pairings-checkpoint.json HELD_OUT= \
      PILOTS=eval_suites/pool-batch-seven-against-pilots.json \
      OLD=eval_suites/pool-batch-seven-old-pairings-checkpoint.json \
      DEVICE=$DEVICE AT_ONCE=1 PYTHON=$PYTHON LOGS=$LOGS/$name \
      bash "$(dirname "${BASH_SOURCE[0]}")/pool-batch.sh"; then
      return 0
    fi
    echo "$(date +%H:%M) $name stopped, try $try of $TRIES: on from its last checkpoint" >&2
  done
  return 1
}

# checkpoint NAME POINT: the checkpoint the arm kept after POINT updates.
checkpoint() {
  printf '%s/bigger-updates-%s/checkpoints/model-%05d.pt' "$RUNS" "$1" $((FIRST + $2 - 1))
}

if [[ " $PARTS " == *" run "* ]]; then
  for told in "${arms[@]}"; do
    read -r name duels updates step <<< "$told"
    at_once "$name" arm "$name" "$duels" "$updates" "$step"
  done
  all_done
fi

failed() {
  grep -q '"error_type"' "$1"
}
# played FILE NETWORK: the network on the suite against START, into FILE.json.
played() {
  if [ ! -f "$1.json" ] || failed "$1.json"; then
    at_once "measure-$(basename "$(dirname "$1")")-$(basename "$1")" playing "$@"
  fi
}
playing() {
  local file=$1 network=$2
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$SUITE" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" measure "* ]]; then
  for told in "${arms[@]}"; do
    read -r name duels updates step <<< "$told"
    for point in $((updates / 2)) "$updates"; do
      mean=$RUNS/bigger-updates-$name-mean/$point.pt
      if [ ! -f "$mean" ]; then
        kept=()
        for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
          kept+=("$(checkpoint "$name" $((point - back * step)))")
        done
        mkdir -p "$(dirname "$mean")"
        "${python[@]}" tools/mean_checkpoint.py "${kept[@]}" --output "$mean"
      fi
    done
  done
  played "$OUT/start" "$START"
  for told in "${arms[@]}"; do
    read -r name duels updates step <<< "$told"
    for point in "$updates" $((updates / 2)); do
      played "$OUT/$name/$point" "$RUNS/bigger-updates-$name-mean/$point.pt"
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  "${python[@]}" tools/bigger_updates_report.py "$OUT" --runs "$RUNS" --duels "$DUELS" \
    --updates "$UPDATES" | tee "$OUT/report.txt"
fi
