#!/usr/bin/env bash
# One network for a game's boss decks (experiments/2026-12-06-boss-decks.md). The decks are
# lists outside the repository, in the folder YGO_EXTRA_DECKS names, each with its rule
# beside it (DECK.lua, run for its seat before its duels start); the cards no database of
# ours has are in the folder YGO_EXTRA_CARDS names. A boss sits in seat 1, second, in
# every duel and game, as the game seats it. Run from the repository root. PARTS names what
# is made, in its order:
#
# setup. Into RUNS, the weights of the duels (tools/boss_decks.py weights: each boss deck
# alike in the learner's seat, a deck of the pool in the other, each cluster of CLUSTERS
# alike and each deck of a cluster alike, every deck of the pool) and into OUT the suite
# (tools/boss_decks.py suite: each boss deck against every deck of the pool, GAMES deals
# each).
#
# run. PPO from START at RATE for UPDATES updates of DUELS duels, every one against HELD,
# a checkpoint held as it is in the other seat at its first choice, only the boss's seat
# learned from, with the champions' settings of the batches (cluster-champions.sh); a
# checkpoint every STEP from the first a mean of POINTS reads, and the latest. An
# interrupted run goes on from its last checkpoint.
#
# mean. The mean of the run's last MEAN_KEPT checkpoints at each of POINTS it has reached.
#
# measure. On the suite, against HELD in the other seat, into OUT/NAME.json: START, HELD
# itself (batch-seven) and the mean at each of POINTS, all on the same deals, AT_ONCE of
# them at a time.
#
# report. tools/boss_decks.py report, into OUT/report.json and OUT/report.txt.
#
#   YGO_EXTRA_DECKS=/path/of/the/lists YGO_EXTRA_CARDS=/path/of/the/cards \
#     START=runs/cluster-champions/game-0365-clusters-mean/960.pt \
#     bash experiments/commands/boss-decks.sh
set -euo pipefail
export YGO_EXTRA_DECKS=${YGO_EXTRA_DECKS:?the folder of the boss decks lists and their rules}
export YGO_EXTRA_CARDS=${YGO_EXTRA_CARDS:-}
PARTS=${PARTS:-setup run measure report}
START=${START:?the checkpoint the network begins from}
HELD=${HELD:-runs/expanded-pool/batch-seven-mean/3840.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
RUNS=${RUNS:-runs/boss-decks}
OUT=${OUT:-analysis/boss-decks}
LOGS=${LOGS:-$OUT/logs}
RUN=${RUN:-$RUNS/bosses}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-6}
SLOTS=${SLOTS:-64}
DUELS=${DUELS:-520}
UPDATES=${UPDATES:-960}
POINTS=${POINTS:-480 960}
STEP=${STEP:-60}
MEAN_KEPT=${MEAN_KEPT:-6}
RATE=${RATE:-1e-4}
SEED=${SEED:-2012}
GAMES=${GAMES:-4}
IN_FLIGHT=${IN_FLIGHT:-1040}
FAST_SLOTS=${FAST_SLOTS:-$((((IN_FLIGHT + THREADS - 1) / THREADS + 1) / 2 * 2))}
MINIBATCH=${MINIBATCH:-512}
STOP_FILE=${STOP_FILE:-}
THIRTEEN=${THIRTEEN:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
AT_ONCE=${AT_ONCE:-1}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
AT_ONCE_STOP=$STOP_FILE
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for part in $PARTS; do
  case $part in
    setup | run | mean | measure | report) ;;
    *)
      echo "PARTS names setup, run, mean, measure and report, not $part" >&2
      exit 1
      ;;
  esac
done
for path in "$START" "$HELD" "$CLUSTERS"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
bosses=$(find "$YGO_EXTRA_DECKS" -maxdepth 1 -name '*.ydk' -printf '%f\n' | sed 's/\.ydk$//' | sort | paste -sd,)
if [ -z "$bosses" ]; then
  echo "No deck lists in $YGO_EXTRA_DECKS" >&2
  exit 1
fi
pool=$(python3 -c 'import json, sys; print(",".join(sorted(json.load(open(sys.argv[1]))["clusters"])))' "$CLUSTERS")
# The first version the run makes: its checkpoints are numbered on from its start's.
FIRST=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1] + ".json"))["step"])' "$START")
earliest=$(printf '%s\n' $POINTS | sort -n | head -1)
KEEP_FROM=${KEEP_FROM:-$((FIRST + earliest - (MEAN_KEPT - 1) * STEP - 1))}
mkdir -p "$RUNS" "$OUT" "$LOGS"
cargo build --release

# checkpoint POINT: the checkpoint the run kept after POINT updates.
checkpoint() {
  printf '%s/checkpoints/model-%05d.pt' "$RUN" $((FIRST + $1 - 1))
}

if [[ " $PARTS " == *" setup "* ]]; then
  "${python[@]}" tools/boss_decks.py weights "$CLUSTERS" --bosses "$bosses" \
    --output "$RUNS/weights.json"
  "${python[@]}" tools/boss_decks.py suite "$CLUSTERS" --bosses "$bosses" --games "$GAMES" \
    --output "$OUT/suite.json"
  echo "$(date +%H:%M) set up: $bosses"
fi

if [[ " $PARTS " == *" run "* ]]; then
  arguments=(
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS"
    --run "$RUN" --learner "$bosses,$pool" --opponents "$THIRTEEN" --duels "$DUELS"
    --eval-every 0 --keep-checkpoints "$STEP" --keep-checkpoints-from "$KEEP_FROM"
    --seed "$SEED" --ppo-epochs 1 --pool-slots "$FAST_SLOTS" --rollout-estimates kept
    --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH" --inference-graphs 0 --pool-groups 2
    --self-play-duels "$DUELS" --self-play-weights "$RUNS/weights.json"
    --self-play-held --opponent-checkpoint "$HELD" --learner-seat 1
  )
  [ -z "$STOP_FILE" ] || arguments+=(--stop-file "$STOP_FILE")
  if ! ls "$RUN"/checkpoints/model-*.pt > /dev/null 2>&1; then
    at_once bosses "${python[@]}" -m ygo_training train "${arguments[@]}" --resume "$START" \
      --resume-learning-rate "$RATE" --updates "$UPDATES"
  elif [ ! -f "$(checkpoint "$UPDATES")" ]; then
    latest=$(basename "$(ls "$RUN"/checkpoints/model-*.pt | sort | tail -1)" .pt)
    at_once bosses "${python[@]}" -m ygo_training train "${arguments[@]}" --continue \
      --updates $((FIRST + UPDATES - 1 - 10#${latest#model-}))
  fi
  all_done
  if at_once_asked; then
    echo "$(date +%H:%M) Stopped as asked ($STOP_FILE): started again, the run goes on from where it stands"
    exit 0
  fi
fi

# means: the mean of the run's last MEAN_KEPT checkpoints at each of POINTS it has
# reached, where it is not made.
means() {
  local point mean back kept
  for point in $POINTS; do
    mean=$RUN-mean/$point.pt
    [ ! -f "$mean" ] || continue
    [ -f "$(checkpoint "$point")" ] || continue
    kept=()
    for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
      kept+=("$(checkpoint $((point - back * STEP)))")
    done
    mkdir -p "$(dirname "$mean")"
    "${python[@]}" tools/mean_checkpoint.py "${kept[@]}" --output "$mean"
  done
}

failed() {
  grep -q '"error_type"' "$1"
}
# playing FILE NETWORK: the network on the suite against HELD, into FILE.json.
playing() {
  local file=$1 network=$2
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$HELD" \
    --learner-seat 1 --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" \
    --pool-slots "$SLOTS" --seed "$SEED" --suite "$OUT/suite.json" \
    --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}
played() {
  if [ ! -f "$1.json" ] || failed "$1.json"; then
    at_once "$(basename "$1")" playing "$@"
  fi
}

if [[ " $PARTS " == *" mean "* ]]; then
  means
fi

if [[ " $PARTS " == *" measure "* ]]; then
  means
  played "$OUT/start" "$START"
  played "$OUT/batch-seven" "$HELD"
  for point in $POINTS; do
    if [ -f "$RUN-mean/$point.pt" ]; then
      played "$OUT/$point" "$RUN-mean/$point.pt"
    fi
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/boss_decks.py report "$CLUSTERS" "$OUT" --base start --names $POINTS \
    | tee "$OUT/report.txt"
fi
