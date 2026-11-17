#!/usr/bin/env bash
# Champions of a cluster's decks (experiments/2026-11-17-champions-of-clusters.md): whether one
# network trained with every deck of a cluster in the learner's seat plays them better
# against the pool, and keeps for a deck what a champion of that deck alone gains. Run
# from the repository root on the CUDA machine. PARTS names what is made, in its order:
#
# run. For each cluster of WHICH (tools/deck_clusters.py's numbers in CLUSTERS), PPO
# from START at RATE for UPDATES updates of DUELS duels, every one against itself, a deck
# of the cluster in the learner's seat, each alike, and a deck of the pool in the other,
# each cluster alike and each deck of a cluster alike, never a deck held out
# (tools/deck_clusters.py cluster-weights), at the champions' settings, a checkpoint
# every STEP; the clusters at once through MPS, each with THREADS of the processor's
# threads. A run stopped (the card's memory, which the runs share) goes on from its
# last checkpoint, TRIES times at most.
#
# measure. Into OUT/cluster-CLUSTER/DECK, each deck of the cluster
# (tools/deck_clusters.py measured: its test deck, DRAWN more drawn at random, its
# decks held out) against every deck of the pool, the other seat played by START at
# its first choice, the same deals for every network: by START and by the champion's
# mean of its last MEAN_KEPT checkpoints at each of POINTS; on the test deck also by its
# own champion (SINGLE, the champions against the clusters' `clusters` arm at 960), on
# that design's suite (GAMES against each deck met, HELD_GAMES against each held out),
# the others at DRAWN_GAMES against each deck. MEASURE_AT_ONCE at a time, each with
# MEASURE_THREADS threads.
#
# report. tools/deck_clusters.py champions-report, into OUT/report.txt, BEFORE's games
# of the test decks played again beside it.
#
#   bash experiments/commands/champions-of-clusters.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-2}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-6}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-10}
SLOTS=${SLOTS:-16}
DUELS=${DUELS:-520}
PARTS=${PARTS:-run measure report}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
FIRST=${FIRST:-82800}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
WHICH=${WHICH:-1 2}
RUNS=${RUNS:-runs/champions-of-clusters}
OUT=${OUT:-analysis/champions-of-clusters}
LOGS=${LOGS:-$OUT/logs}
SINGLE=${SINGLE:-runs/cluster-champions}
BEFORE=${BEFORE:-analysis/cluster-champions}
UPDATES=${UPDATES:-1920}
POINTS=${POINTS:-960 1920}
STEP=${STEP:-60}
MEAN_KEPT=${MEAN_KEPT:-6}
RATE=${RATE:-1e-4}
SEED=${SEED:-2012}
IN_FLIGHT=${IN_FLIGHT:-1040}
# The pool's slots hold every duel in flight: THREADS of them a thread.
FAST_SLOTS=${FAST_SLOTS:-$(((IN_FLIGHT + THREADS - 1) / THREADS))}
MINIBATCH=${MINIBATCH:-512}
DRAWN=${DRAWN:-7}
GAMES=${GAMES:-16}
HELD_GAMES=${HELD_GAMES:-64}
DRAWN_GAMES=${DRAWN_GAMES:-4}
TRIES=${TRIES:-5}
THIRTEEN=${THIRTEEN:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for path in "$START" "$CLUSTERS"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
for part in $PARTS; do
  case $part in
    run | measure | report) ;;
    *)
      echo "PARTS names run, measure and report, not $part" >&2
      exit 1
      ;;
  esac
done
for point in $POINTS; do
  if (((FIRST + point) % STEP)); then
    echo "POINTS name checkpoints the runs keep, not $point" >&2
    exit 1
  fi
done
decks=$(python3 -c 'import json, sys; print(",".join(sorted(json.load(open(sys.argv[1]))["clusters"])))' "$CLUSTERS")
cargo build --release
mkdir -p "$RUNS" "$OUT"

# checkpoint RUN POINT: the checkpoint the run kept after POINT updates.
checkpoint() {
  printf '%s/%s/checkpoints/model-%05d.pt' "$RUNS" "$1" $((FIRST + $2 - 1))
}

# champion CLUSTER: the champion of the cluster, gone on from its last checkpoint where
# it stops.
champion() {
  local run=cluster-$1 try latest arguments
  arguments=(
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS"
    --run "$RUNS/$run" --learner "$decks" --opponents "$THIRTEEN" --duels "$DUELS"
    --eval-every 0 --keep-checkpoints "$STEP" --seed "$SEED" --ppo-epochs 1
    --pool-slots "$FAST_SLOTS" --rollout-estimates kept
    --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH" --inference-graphs 0 --pool-groups 2
    --self-play-duels "$DUELS" --self-play-weights "$RUNS/$run.weights.json"
  )
  for ((try = 1; try <= TRIES; try++)); do
    if ! ls "$RUNS/$run"/checkpoints/model-*.pt > /dev/null 2>&1; then
      "${python[@]}" -m ygo_training train "${arguments[@]}" --resume "$START" \
        --resume-learning-rate "$RATE" --updates "$UPDATES" && return 0
    elif [ ! -f "$(checkpoint "$run" "$UPDATES")" ]; then
      latest=$(basename "$(ls "$RUNS/$run"/checkpoints/model-*.pt | sort | tail -1)" .pt)
      "${python[@]}" -m ygo_training train "${arguments[@]}" --continue \
        --updates $((FIRST + UPDATES - 1 - 10#${latest#model-})) && return 0
    else
      return 0
    fi
    echo "$(date +%H:%M) $run stopped, try $try of $TRIES: on from its last checkpoint" >&2
  done
  return 1
}

if [[ " $PARTS " == *" run "* ]]; then
  for cluster in $WHICH; do
    weights=$RUNS/cluster-$cluster.weights.json
    [ -f "$weights" ] || "${python[@]}" tools/deck_clusters.py cluster-weights "$CLUSTERS" \
      "$cluster" --output "$weights"
    at_once "cluster-$cluster" champion "$cluster"
  done
  all_done
fi

failed() {
  grep -q '"error_type"' "$1"
}
# played FILE SUITE CHECKPOINT: the checkpoint on the suite against START, with how
# each game ended, into FILE.json, at once with others where AT_ONCE says.
played() {
  if [ ! -f "$1.json" ] || failed "$1.json"; then
    at_once "$(basename "$(dirname "$1")")-$(basename "$1")" playing "$@"
  fi
}
playing() {
  local file=$1 suite=$2 network=$3
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}
# named CLUSTER PART: the decks of the cluster's measure of a part (test, drawn, held).
named() {
  "${python[@]}" tools/deck_clusters.py measured "$CLUSTERS" "$1" --count "$DRAWN" \
    --seed "$SEED" | python3 -c 'import json, sys; print(" ".join(json.load(sys.stdin)[sys.argv[1]]))' "$2"
}

if [[ " $PARTS " == *" measure "* ]]; then
  AT_ONCE=$MEASURE_AT_ONCE
  for cluster in $WHICH; do
    tests=$(named "$cluster" test)
    for deck in $tests; do
      if [ ! -f "$SINGLE/$deck-clusters-mean/960.pt" ]; then
        echo "Missing $SINGLE/$deck-clusters-mean/960.pt, $deck's own champion" >&2
        exit 1
      fi
    done
    for point in $POINTS; do
      mean=$RUNS/cluster-$cluster-mean/$point.pt
      if [ ! -f "$mean" ]; then
        kept=()
        for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
          kept+=("$(checkpoint "cluster-$cluster" $((point - back * STEP)))")
        done
        mkdir -p "$(dirname "$mean")"
        "${python[@]}" tools/mean_checkpoint.py "${kept[@]}" --output "$mean"
      fi
    done
  done
  for cluster in $WHICH; do
    tests=$(named "$cluster" test)
    drawn=$(named "$cluster" drawn)
    held=$(named "$cluster" held)
    for deck in $tests; do
      folder=$OUT/cluster-$cluster/$deck
      mkdir -p "$folder"
      [ -f "$folder/suite.json" ] || "${python[@]}" tools/deck_clusters.py suite "$CLUSTERS" \
        "$deck" --games "$GAMES" --held-games "$HELD_GAMES" --output "$folder/suite.json"
      played "$folder/start" "$folder/suite.json" "$START"
      played "$folder/single" "$folder/suite.json" "$SINGLE/$deck-clusters-mean/960.pt"
      for point in $POINTS; do
        played "$folder/cluster-$point" "$folder/suite.json" "$RUNS/cluster-$cluster-mean/$point.pt"
      done
    done
    for deck in $drawn $held; do
      folder=$OUT/cluster-$cluster/$deck
      mkdir -p "$folder"
      [ -f "$folder/suite.json" ] || "${python[@]}" tools/deck_clusters.py suite "$CLUSTERS" \
        "$deck" --games "$DRAWN_GAMES" --held-games "$DRAWN_GAMES" --output "$folder/suite.json"
      played "$folder/start" "$folder/suite.json" "$START"
      for point in $POINTS; do
        played "$folder/cluster-$point" "$folder/suite.json" "$RUNS/cluster-$cluster-mean/$point.pt"
      done
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/deck_clusters.py champions-report "$CLUSTERS" "$OUT" --which $WHICH \
    --points $POINTS --runs "$RUNS" --before "$BEFORE" | tee "$OUT/report.txt"
fi
