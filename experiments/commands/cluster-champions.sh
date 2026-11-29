#!/usr/bin/env bash
# Champions against the pool's clusters (experiments/2026-11-16-champions-against-clusters.md): a
# first test of whether a deck's champion, trained against the decks of the pool with
# each cluster of them alike, plays its deck better than the pool's network, whether
# what it learns holds against decks of its clusters it never met, and whether drawing
# its opponents by cluster pays over drawing them each deck alike. Run from the
# repository root on the CUDA machine. PARTS names what is made, in its order:
#
# run. For each test deck of CLUSTERS (tools/deck_clusters.py) and each of ARMS, PPO
# from START at RATE for UPDATES updates of DUELS duels, every one against itself, the
# test deck in one seat and a deck of the pool in the other as the arm's weights draw
# them (tools/deck_clusters.py weights: `clusters` each cluster alike, `uniform` each
# deck alike; never a deck held out), with the settings of the batches, a checkpoint
# every STEP from the first a mean of POINTS reads (KEEP_FROM, `train
# --keep-checkpoints-from`; 0 keeps one every STEP from the start) and the latest; AT_ONCE
# of them at a time through MPS. An interrupted run goes on from its last checkpoint.
# A champion of other widths than the pool's network's (WIDTHS, the train flags that name
# them, its START made as tools/widen_checkpoint.py makes one) is built at them; a
# measure reads each network at its own widths.
#
# measure. Into OUT/DECK, the deck against every deck of the pool, the other seat
# played by START at its first choice (tools/deck_clusters.py suite: GAMES against
# each deck met, HELD_GAMES against each held out), by START itself and by each arm's
# mean of its last MEAN_KEPT checkpoints at each of POINTS, all on the same deals.
#
# report. tools/deck_clusters.py report, into OUT/report.txt.
#
# mean. Only each arm's mean of its last MEAN_KEPT checkpoints at each of POINTS, for
# the runs that have reached it, as measure makes them; nothing is measured.
#
# With HELD=1, START sits in the other seat of every run's duels at its first choice and
# only the test deck's seat is learned from (`train --self-play-held --opponent-checkpoint
# START`): the champions' recipe from the fifth round of champions, agreed on 2026-11-27
# (experiments/2026-11-26-champion-other-seat.md, arm (c)). TRAIN_ARGS are given to every
# run's training besides.
# With PROFILE_RUN naming a run (DECK-ARM), that run alone is given PROFILE_ARGS besides
# (as `--profile-updates 4`: experiments/commands/card-profile.sh).
#
# With STOP_FILE naming a file, a run stops once the update it is making is made, its
# checkpoint written (`train --stop-file`), and no run begins, while the file is there;
# the script then ends after its runs, measuring nothing. Started again with the file
# gone, the runs go on from where they stood.
#
# With FROM naming a folder of runs, each run begins where the run of its name there
# stood after FROM_POINT updates, from that checkpoint and its optimizer's state, instead
# of at START (which, with HELD=1, still sits in the other seat): a fork of runs made
# before, its checkpoints counted on from theirs, so that POINTS and UPDATES count from
# START as theirs do. TRAIN_SEED seeds the runs' training (SEED by default), SEED the
# measures' deals.
#
#   AT_ONCE=3 bash experiments/commands/cluster-champions.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-3}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-6}
# A measure's duels in flight a thread: 64 play some 1.46 times the games of 16, six
# measures at once, and ended no game otherwise (experiments/commands/measure-speed.sh,
# 2026-11-19; docs/commands.md, `evaluate-suite`).
SLOTS=${SLOTS:-64}
DUELS=${DUELS:-520}
PARTS=${PARTS:-run measure report}
STOP_FILE=${STOP_FILE:-}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
HELD=${HELD:-}
FIRST=${FIRST:-82800}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
RUNS=${RUNS:-runs/cluster-champions}
OUT=${OUT:-analysis/cluster-champions}
LOGS=${LOGS:-$OUT/logs}
ARMS=${ARMS:-clusters uniform}
UPDATES=${UPDATES:-960}
POINTS=${POINTS:-480 960}
STEP=${STEP:-60}
MEAN_KEPT=${MEAN_KEPT:-6}
# The first checkpoint a mean of POINTS reads, the earliest point's MEAN_KEPT back from it:
# those every STEP before it are not kept (2026-11-24).
earliest=$(printf '%s\n' $POINTS | sort -n | head -1)
KEEP_FROM=${KEEP_FROM:-$((FIRST + earliest - (MEAN_KEPT - 1) * STEP - 1))}
RATE=${RATE:-1e-4}
WIDTHS=${WIDTHS:-}
SEED=${SEED:-2012}
TRAIN_SEED=${TRAIN_SEED:-$SEED}
FROM=${FROM:-}
FROM_POINT=${FROM_POINT:-0}
IN_FLIGHT=${IN_FLIGHT:-1040}
# The pool's slots hold every duel in flight: THREADS of them a thread, in an even
# number for its two groups (16 threads would give 65 a thread, which they cannot
# share; 4 and 6 give 260 and 174 as before).
FAST_SLOTS=${FAST_SLOTS:-$((((IN_FLIGHT + THREADS - 1) / THREADS + 1) / 2 * 2))}
MINIBATCH=${MINIBATCH:-512}
GAMES=${GAMES:-16}
HELD_GAMES=${HELD_GAMES:-64}
THIRTEEN=${THIRTEEN:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
AT_ONCE_STOP=$STOP_FILE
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
    run | measure | report | mean) ;;
    *)
      echo "PARTS names run, measure, report and mean, not $part" >&2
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
mapfile -t tests < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["test"]))' "$CLUSTERS")
decks=$(python3 -c 'import json, sys; print(",".join(sorted(json.load(open(sys.argv[1]))["clusters"])))' "$CLUSTERS")
cargo build --release
mkdir -p "$RUNS" "$OUT"

# checkpoint RUN POINT: the checkpoint the run kept after POINT updates.
checkpoint() {
  printf '%s/%s/checkpoints/model-%05d.pt' "$RUNS" "$1" $((FIRST + $2 - 1))
}

if [[ " $PARTS " == *" run "* ]]; then
  for deck in "${tests[@]}"; do
    for arm in $ARMS; do
      run=$deck-$arm
      weights=$RUNS/$run.weights.json
      [ -f "$weights" ] || "${python[@]}" tools/deck_clusters.py weights "$CLUSTERS" "$deck" "$arm" \
        --output "$weights"
      arguments=(
        --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS"
        --run "$RUNS/$run" --learner "$decks" --opponents "$THIRTEEN" --duels "$DUELS"
        --eval-every 0 --keep-checkpoints "$STEP" --keep-checkpoints-from "$KEEP_FROM"
        --seed "$TRAIN_SEED" --ppo-epochs 1 --pool-slots "$FAST_SLOTS" --rollout-estimates kept
        --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH" --inference-graphs 0 --pool-groups 2
        --self-play-duels "$DUELS" --self-play-weights "$weights"
      )
      [ -z "$STOP_FILE" ] || arguments+=(--stop-file "$STOP_FILE")
      [ -z "$HELD" ] || arguments+=(--self-play-held --opponent-checkpoint "$START")
      # shellcheck disable=SC2206
      arguments+=(${TRAIN_ARGS:-})
      # shellcheck disable=SC2206
      [ "$run" != "${PROFILE_RUN:-}" ] || arguments+=($PROFILE_ARGS)
      # shellcheck disable=SC2206
      [ -z "$WIDTHS" ] || arguments+=($WIDTHS)
      if ! ls "$RUNS/$run"/checkpoints/model-*.pt > /dev/null 2>&1; then
        begin=$START
        if [ -n "$FROM" ]; then
          begin=$(RUNS=$FROM checkpoint "$run" "$FROM_POINT")
          if [ ! -f "$begin" ]; then
            echo "Missing $begin" >&2
            exit 1
          fi
        fi
        at_once "$run" "${python[@]}" -m ygo_training train "${arguments[@]}" --resume "$begin" \
          --resume-learning-rate "$RATE" --updates $((UPDATES - FROM_POINT))
      elif [ ! -f "$(checkpoint "$run" "$UPDATES")" ]; then
        latest=$(basename "$(ls "$RUNS/$run"/checkpoints/model-*.pt | sort | tail -1)" .pt)
        at_once "$run" "${python[@]}" -m ygo_training train "${arguments[@]}" --continue \
          --updates $((FIRST + UPDATES - 1 - 10#${latest#model-}))
      fi
    done
  done
  all_done
  if at_once_asked; then
    echo "$(date +%H:%M) Stopped as asked ($STOP_FILE): started again, the runs go on from where they stand"
    exit 0
  fi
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
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

# means: each arm's mean of its last MEAN_KEPT checkpoints at each of POINTS, where
# the run has reached the point and the mean is not made.
means() {
  local deck arm point mean back kept
  for deck in "${tests[@]}"; do
    for arm in $ARMS; do
      for point in $POINTS; do
        mean=$RUNS/$deck-$arm-mean/$point.pt
        [ ! -f "$mean" ] || continue
        [ -f "$(checkpoint "$deck-$arm" "$point")" ] || continue
        kept=()
        for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
          kept+=("$(checkpoint "$deck-$arm" $((point - back * STEP)))")
        done
        mkdir -p "$(dirname "$mean")"
        "${python[@]}" tools/mean_checkpoint.py "${kept[@]}" --output "$mean"
      done
    done
  done
}

if [[ " $PARTS " == *" mean "* ]]; then
  means
fi

if [[ " $PARTS " == *" measure "* ]]; then
  means
  for deck in "${tests[@]}"; do
    suite=$OUT/$deck/suite.json
    mkdir -p "$OUT/$deck"
    [ -f "$suite" ] || "${python[@]}" tools/deck_clusters.py suite "$CLUSTERS" "$deck" \
      --games "$GAMES" --held-games "$HELD_GAMES" --output "$suite"
    played "$OUT/$deck/start" "$suite" "$START"
    for arm in $ARMS; do
      for point in $POINTS; do
        played "$OUT/$deck/$arm-$point" "$suite" "$RUNS/$deck-$arm-mean/$point.pt"
      done
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  "${python[@]}" tools/deck_clusters.py report "$CLUSTERS" "$OUT" --points $POINTS \
    | tee "$OUT/report.txt"
fi
