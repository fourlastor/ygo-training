#!/usr/bin/env bash
# How fast runs from nothing go on one machine, laid out three ways (docs/gen-3-candidates.md,
# 10 and 27): one run alone with the machine's threads, OF runs side by side through MPS, each
# with THREADS / OF of them, and the same OF runs as one ring (experiments/commands/ring.sh).
# Agreed on 2026-12-11, on the CUDA machine once the distillation of every deck is measured.
# Timing only: what the runs learn is not read.
#
# The recipe, every layout's: self-play from nothing, the network of SEED (`train
# --init-seed`) as `train` makes one, on the 512 decks that take a learner's seat in gen 2
# (DECKS_FILE's "test", or DECKS), any two of them in a duel, 520 duels an update, the
# batches' settings for speed (duels in flight, minibatches of 512, one pass). The lone run
# makes UPDATES updates; each run side by side and in the ring UPDATES / OF, so the ring's
# learner makes as many passes as the lone run. Each run keeps only its latest checkpoint.
# PARTS names what is made, in its order:
#
# alone, side, ring. The layouts, each from where it stands: a launch asked to stop
# (STOP_FILE, a queue's pause) goes on from the runs' latest checkpoints when started again.
#
# report. tools/ring_timing.py over the three, past each run's first WARM updates, into
# OUT/report.txt and OUT/report.json.
#
#   bash experiments/commands/ring-timing.sh
set -euo pipefail
PARTS=${PARTS:-alone side ring report}
RUN=${RUN:-runs/gen-3/ring-timing}
OUT=${OUT:-analysis/gen-3/ring-timing}
LOGS=${LOGS:-$OUT/logs}
DEVICE=${DEVICE:-cuda}
OF=${OF:-4}
UPDATES=${UPDATES:-180}
# The machine's threads for the duels: the lone run's, shared out among the OF runs.
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
DUELS=${DUELS:-520}
IN_FLIGHT=${IN_FLIGHT:-1040}
MINIBATCH=${MINIBATCH:-512}
SEED=${SEED:-2012}
WARM=${WARM:-5}
DECKS_FILE=${DECKS_FILE:-data/deck-clusters/batch-seven-teachers-512.json}
DECKS=${DECKS:-}
# Named as the batches name them; no duel is played against them (every duel is self-play).
OPPONENTS=${OPPONENTS:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
if ! [[ "$OF" =~ ^[0-9]+$ ]] || ((OF < 2)) || ((UPDATES % OF)) || ((THREADS < OF)); then
  echo "OF runs of two at least, UPDATES ($UPDATES) a multiple of OF ($OF), THREADS ($THREADS) no fewer" >&2
  exit 1
fi
[ -n "$DECKS" ] || DECKS=$("${python[@]}" -c \
  'import json, sys; print(",".join(json.load(open(sys.argv[1]))["test"]))' "$DECKS_FILE")
each=$((UPDATES / OF))
shared=$((THREADS / OF))

# slots THREADS: the pool's slots for IN_FLIGHT duels over THREADS threads, an even number,
# as experiments/commands/cluster-champions.sh works them out.
slots() {
  echo $(((((IN_FLIGHT + $1 - 1) / $1 + 1) / 2) * 2))
}
recipe=(
  --device "$DEVICE" --learner "$DECKS" --opponents "$OPPONENTS" --duels "$DUELS"
  --self-play-duels "$DUELS" --eval-every 0 --seed "$SEED" --workers "$WORKERS"
  --ppo-epochs 1 --rollout-estimates kept --duels-in-flight "$IN_FLIGHT"
  --minibatch "$MINIBATCH" --inference-graphs 0 --pool-groups 2
)
stop=()
[ -z "$STOP_FILE" ] || stop=(--stop-file "$STOP_FILE")

# made RUN: how many updates the run has made, 0 where it has no checkpoint.
made() {
  local found
  found=$(ls "$1"/checkpoints/model-*.pt 2> /dev/null | sort | tail -1)
  if [ -z "$found" ]; then
    echo 0
    return
  fi
  local origin
  origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$1/run.json")
  echo $((10#$(basename "$found" .pt | sed 's/^model-//') - origin + 1))
}

# lone RUN SEED THREADS UPDATES: sets `arguments` to one run's arguments, the recipe's and not
# a ring's, to make UPDATES in all from the network of SEED; to none where it has made them.
lone() {
  arguments=()
  local done
  done=$(made "$1")
  ((done < $4)) || return 0
  local first=()
  ((done == 0)) || first=(--continue)
  arguments=("${recipe[@]}" --pool-threads "$3" --pool-slots "$(slots "$3")" --run "$1"
    --training-seed "$2" --init-seed "$SEED" --keep-checkpoints 1000000000 "${stop[@]}"
    "${first[@]}" --updates $(($4 - done)))
}

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

AT_ONCE=$OF
AT_ONCE_STOP=$STOP_FILE
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"

if [[ " $PARTS " == *" alone "* ]] && ! asked; then
  lone "$RUN/alone" "$SEED" "$THREADS" "$UPDATES"
  if ((${#arguments[@]})); then
    mkdir -p "$LOGS"
    echo "$(date +%H:%M) alone begins: tail -f $LOGS/alone.log"
    "${python[@]}" -m ygo_training train "${arguments[@]}" < /dev/null >> "$LOGS/alone.log" 2>&1
  fi
fi

if [[ " $PARTS " == *" side "* ]] && ! asked; then
  for ((place = 0; place < OF; place++)); do
    lone "$RUN/side/r$place" $((SEED + place)) "$shared" "$each"
    ((${#arguments[@]} == 0)) || at_once "side-r$place" "${python[@]}" -m ygo_training train "${arguments[@]}"
  done
  all_done
fi

if [[ " $PARTS " == *" ring "* ]] && ! asked; then
  env OF="$OF" RUN="$RUN/ring" UPDATES="$each" STEP=1000000000 START= SEED="$SEED" \
    TRAIN_SEED="$SEED" STOP_FILE="$STOP_FILE" LOGS="$LOGS/ring" PYTHON="$PYTHON" \
    DEVICE="$DEVICE" bash "$here/ring.sh" "${recipe[@]:2}" \
    --pool-threads "$shared" --pool-slots "$(slots "$shared")"
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  mkdir -p "$OUT"
  "${python[@]}" tools/ring_timing.py "$RUN" --warm "$WARM" --threads "$THREADS" \
    --output "$OUT/report.json" | tee "$OUT/report.txt"
fi
