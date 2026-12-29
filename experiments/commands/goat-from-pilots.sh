#!/usr/bin/env bash
# Whether a way of playing taken from pilots outlasts self-play
# (experiments/2026-12-29-a-start-from-pilots.md). Run from the repository root, a job of the queue.
#
# PARTS names what is made, in its order:
#
# copy. A network from nothing that imitates the four goat decks' own pilots over COPY updates of 520
# duels between them (`train --imitation-only-updates`), into RUNS/copy. PILOTS is the library that
# seats them: they are not the pool's, and nothing after this part plays with them.
#
# left. That copy gone on from by the goat recipe (experiments/commands/goat.sh) for LEFT updates of
# self-play, and measured.
#
# pulled. The same for PULLED updates, held to the copy's answers at the weight WEIGHT beside PPO's
# loss, the weight lowered to nothing over the first FADE of them (`train --distill-decay`).
#
# Each is measured at its points against the generic pilot and against the networks BESIDE names. What
# is there already is not made again. Asked to stop (STOP_FILE, a queue's pause), it stops at the end
# of an update and goes on from there when started again.
set -euo pipefail
PARTS=${PARTS:-copy left pulled}
PILOTS=${PILOTS:?PILOTS is the library that seats the goat decks with their own pilots}
GOAT=${GOAT:-$HOME/ygo-training/goat-2026-12-28}
RUNS=${RUNS:-runs/gen-3/goat/from-pilots}
OUT=${OUT:-analysis/gen-3/goat/from-pilots}
SEED=${SEED:-2016}
COPY=${COPY:-1000}
LEFT=${LEFT:-1000}
LEFT_POINTS=${LEFT_POINTS:-200 500 1000}
PULLED=${PULLED:-2000}
PULLED_POINTS=${PULLED_POINTS:-200 500 1000 1500 2000}
FADE=${FADE:-1000}
WEIGHT=${WEIGHT:-1}
NETWORK=${NETWORK:---entropy-coefficient 0.03 --optimizer muon}
COPY_RATE=${COPY_RATE:-1e-4}
DUELS=${DUELS:-520}
MINIBATCH=${MINIBATCH:-512}
STEP=${STEP:-25}
OF=4
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
STOP_FILE=${STOP_FILE:-}
BESIDE=${BESIDE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
decks=$(find "$GOAT/lists" -maxdepth 1 -name '*.ydk' -printf '%f\n' | sort | sed 's/\.ydk$//' \
  | paste -sd,)
read -ra network <<< "$NETWORK"
copied=$RUNS/copy/checkpoints/$(printf 'model-%05d.pt' $((COPY - 1)))

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

if [[ " $PARTS " == *" copy "* ]] && [ ! -f "$copied" ] && ! asked; then
  mkdir -p "$RUNS/copy/checkpoints" "$OUT/logs"
  latest=$(find "$RUNS/copy/checkpoints" -name 'model-*.pt' -printf '%f\n' | sort | tail -n 1)
  first=()
  made=0
  if [ -n "$latest" ]; then
    first=(--continue)
    made=$((10#$(basename "$latest" .pt | sed 's/^model-//') + 1))
  fi
  stopping=()
  [ -z "$STOP_FILE" ] || stopping=(--stop-file "$STOP_FILE")
  echo "$(date +%H:%M) copying the pilots: $made updates made of $COPY"
  YGO_ENV_LIBRARY=$PILOTS YGO_DUEL_RULES=goat YGO_EXTRA_CARDS=$GOAT/cards YGO_EXTRA_DECKS=$GOAT/lists \
    "${python[@]}" -m ygo_training train --device "$DEVICE" --run "$RUNS/copy" --learner "$decks" \
    --opponents "$decks" --duels "$DUELS" --imitation-only-updates "$COPY" --imitation-value-weight 0.5 \
    --imitation-value-positions 4 --ppo-epochs 1 --minibatch "$MINIBATCH" --learning-rate "$COPY_RATE" \
    --eval-every 0 --keep-checkpoints 100 --seed "$SEED" --training-seed "$SEED" --init-seed "$SEED" \
    --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots 32 "${network[@]}" "${stopping[@]}" \
    "${first[@]}" --updates $((COPY - made)) > "$OUT/logs/copy-$made.log" 2>&1
fi
if [ ! -f "$copied" ]; then
  echo "$(date +%H:%M) no copy after $COPY updates ($copied)"
  exit 0
fi

# gone_on NAME LAST POINTS [OPTION...]: the copy gone on from by the goat recipe.
gone_on() {
  local name=$1 last=$2 points=$3
  shift 3
  env PARTS="run measure" GOAT="$GOAT" SEED="$SEED" START="$copied" RUN="$RUNS/$name" OUT="$OUT/$name" \
    LAST="$last" POINTS="$points" STEP="$STEP" OF="$OF" NETWORK="$NETWORK $*" DEVICE="$DEVICE" \
    THREADS="$THREADS" WORKERS="$WORKERS" DUELS="$DUELS" MINIBATCH="$MINIBATCH" BESIDE="$BESIDE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/goat.sh"
}

if [[ " $PARTS " == *" left "* ]] && ! asked; then
  gone_on left "$LEFT" "$LEFT_POINTS"
fi
if [[ " $PARTS " == *" pulled "* ]] && ! asked; then
  # The learner's updates are counted on from the copy's, as a ring counts them.
  gone_on pulled "$PULLED" "$PULLED_POINTS" --distill-reference "$copied" --distill-weight "$WEIGHT" \
    --distill-decks "$decks" --distill-decay 0 $((COPY * OF)) $((COPY * OF + FADE))
fi
