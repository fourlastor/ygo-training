#!/usr/bin/env bash
# Champions distilled on-policy into the pool's network
# (experiments/2026-11-17-champions-distilled.md): whether champions of decks of two
# clusters, distilled into batch seven's network on its own duels, keep most of what they
# gained while the rest of the pool holds. Run from the repository root on the CUDA
# machine once experiments/commands/champions-of-clusters.sh has measured the champions
# (BEFORE). The teachers, by TEACHERS: `single`, the champion of each test deck of the
# taught clusters (SINGLE, the champions against the clusters' `clusters` arm at 960; a
# cluster may have several), teaching that deck alone, as the design takes them since the
# champions of the clusters did not
# read that they gain; `clusters`, the champion of each taught cluster (CHAMPIONS, at
# 1,920), teaching the cluster's decks, where they read that they gain. PARTS names what
# is made, in its order:
#
# merge. MERGED, START with the champions' changes from it summed
# (tools/merge_checkpoints.py), measured on the taught clusters' decks on BEFORE's suites.
# The student starts from it where it keeps three quarters of the champions' gains
# (tools/deck_clusters.py merge-keeps), from START otherwise.
#
# run. The student, at RATE for UPDATES updates of DUELS duels, every one against itself:
# in the learner's seat, by LEARNER, the taught decks alone (`taught`) or every deck of the
# pool not held out with the taught decks at SHARE times another's share (`all`), the
# other seat by cluster (tools/deck_clusters.py distill-weights); at each decision of a
# seat playing one of a champion's decks, the divergence from that champion's answers
# (tools/deck_clusters.py distill-teachers), at every other the divergence from START's,
# at DISTILL_WEIGHT times a transaction's weight; PPO's policy loss at POLICY_LOSS_WEIGHT,
# none for distillation alone. It keeps the checkpoints the measure's means read and its
# latest (`train --keep-checkpoints-at`), no others. Stopped (the card's memory), it goes
# on from its last checkpoint, TRIES times at most. A student of other widths than
# START's (WIDTHS, the train flags that name them, its start in RUNS/student.start, as
# tools/widen_checkpoint.py makes one) is built at them; the teachers and START are each
# read at their own. TRAIN_ARGS are further train flags, as `--frozen-play first`
# (experiments/2026-12-01-teacher-driven-distillation.md). Distillation alone, as the design
# runs it first, is the default; the run of PPO fixed on 2026-11-17 is LEARNER=all
# POLICY_LOSS_WEIGHT=1 UPDATES=480 POINTS="240 480" STEP=20 MEAN_KEPT=6. With FROM naming the
# RUNS of a distillation before, the student begins where that one's stood after FROM_POINT
# updates, from that checkpoint and its optimizer's state, instead of at its start: a
# continuation, its checkpoints counted on from theirs, so that UPDATES and POINTS count from
# the distillation's start as theirs do (experiments/2026-12-03-self-play-tail.md). Every
# decision of a deck without a champion is still held to START.
#
# measure. Into OUT, the other seat played by START at its first choice, the same deals
# for every network: the student's mean of its last MEAN_KEPT checkpoints, STEP updates
# apart, at each of POINTS on the taught clusters' decks (BEFORE's suites, beside
# BEFORE's start and champion); and on a deck of each other cluster (tools/deck_clusters.py
# others, DRAWN_GAMES against each deck of the pool) by START, the student and the merge.
# MEASURE_AT_ONCE at a time, each with MEASURE_THREADS threads, its duels taken forward
# by MEASURE_GROUPS groups (`evaluate-suite --pool-groups`; one, as ever, unless named).
# A quarter of the games (experiments/2026-12-02-student-measure-budget.md): MEASURE_GAMES
# against each deck met on the taught decks, the first of BEFORE's deals
# (tools/deck_clusters.py cut-suite: OUT/cluster-CLUSTER/DECK/suite-MEASURE_GAMES.json), and
# no case of the decks held out (DRAWN_HELD_GAMES=0) on the rest's; REST_PER_CLUSTER decks
# of each cluster in the rest (none at 0). HELD_LEARNERS=1 measures beside them each deck
# held out in the learner's seat, START and the student DRAWN_GAMES against each deck met
# (OUT/held/DECK): decks no network was trained on.
#
# report. tools/deck_clusters.py distilled-report, into OUT/report.txt.
#
#   bash experiments/commands/champions-distilled.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-6}
# Two groups play a measure's games, but where two answers of a decision score the same
# to their last digits, 1.24 times as fast six at once (2026-12-02; docs/commands.md).
MEASURE_GROUPS=${MEASURE_GROUPS:-1}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-16}
# A measure's duels in flight a thread: 64 play some 1.46 times the games of 16, six
# measures at once, and ended no game otherwise (experiments/commands/measure-speed.sh,
# 2026-11-19; docs/commands.md, `evaluate-suite`).
SLOTS=${SLOTS:-64}
DUELS=${DUELS:-520}
PARTS=${PARTS:-merge run measure report}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
FIRST=${FIRST:-82800}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
TAUGHT=${TAUGHT:-1 2}
TEACHERS=${TEACHERS:-single}
SINGLE=${SINGLE:-runs/cluster-champions}
CHAMPIONS=${CHAMPIONS:-runs/champions-of-clusters}
BEFORE=${BEFORE:-analysis/champions-of-clusters}
RUNS=${RUNS:-runs/champions-distilled}
OUT=${OUT:-analysis/champions-distilled}
LOGS=${LOGS:-$OUT/logs}
UPDATES=${UPDATES:-8}
POINTS=${POINTS:-4 8}
STEP=${STEP:-1}
MEAN_KEPT=${MEAN_KEPT:-1}
LEARNER=${LEARNER:-taught}
POLICY_LOSS_WEIGHT=${POLICY_LOSS_WEIGHT:-0}
FROM=${FROM:-}
FROM_POINT=${FROM_POINT:-0}
RATE=${RATE:-1e-4}
SEED=${SEED:-2012}
SHARE=${SHARE:-4}
DISTILL_WEIGHT=${DISTILL_WEIGHT:-1}
IN_FLIGHT=${IN_FLIGHT:-1040}
# The pool's slots hold every duel in flight: THREADS of them a thread, in an even
# number for its two groups.
FAST_SLOTS=${FAST_SLOTS:-$((((IN_FLIGHT + THREADS - 1) / THREADS + 1) / 2 * 2))}
MINIBATCH=${MINIBATCH:-512}
DRAWN_GAMES=${DRAWN_GAMES:-4}
DRAWN_HELD_GAMES=${DRAWN_HELD_GAMES:-$DRAWN_GAMES}
MEASURE_GAMES=${MEASURE_GAMES:-}
REST_PER_CLUSTER=${REST_PER_CLUSTER:-1}
HELD_LEARNERS=${HELD_LEARNERS:-0}
# The decks of the rest of the pool: one of each other cluster drawn at random, unless named;
# AMONG=all draws one of every cluster, its test deck aside, where every cluster is taught.
REST=${REST:-}
AMONG=${AMONG:-untaught}
# The champions of the clusters teach only where their own measure read that they gain.
REQUIRE_GAIN=${REQUIRE_GAIN:-1}
TRIES=${TRIES:-5}
WIDTHS=${WIDTHS:-}
TRAIN_ARGS=${TRAIN_ARGS:-}
THIRTEEN=${THIRTEEN:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
AT_ONCE=$MEASURE_AT_ONCE
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

# test_of CLUSTER: the cluster's test decks.
test_of() {
  python3 -c 'import json, sys; f = json.load(open(sys.argv[1])); print(" ".join(d for d in f["test"] if f["clusters"][d] == int(sys.argv[2])))' "$CLUSTERS" "$1"
}
champions=()
case $TEACHERS in
  single)
    for cluster in $TAUGHT; do
      for deck in $(test_of "$cluster"); do
        champions+=("$SINGLE/$deck-clusters-mean/960.pt")
        # The first reading takes a deck's own champion's gain from the champions'
        # measure, where it played the deck's suite.
        if [ ! -f "$BEFORE/cluster-$cluster/$deck/single.json" ]; then
          echo "Missing $BEFORE/cluster-$cluster/$deck/single.json, $deck's own champion measured" >&2
          exit 1
        fi
      done
    done
    ;;
  clusters)
    for cluster in $TAUGHT; do
      champions+=("$CHAMPIONS/cluster-$cluster-mean/1920.pt")
    done
    ;;
  *)
    echo "TEACHERS is single or clusters, not $TEACHERS" >&2
    exit 1
    ;;
esac
for path in "$START" "$CLUSTERS" "${champions[@]}"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
for cluster in $TAUGHT; do
  if [ ! -d "$BEFORE/cluster-$cluster" ]; then
    echo "Missing $BEFORE/cluster-$cluster, the champions' measure" >&2
    exit 1
  fi
done
for point in $POINTS; do
  if ((point - (MEAN_KEPT - 1) * STEP <= FROM_POINT)); then
    echo "The mean at $point reads checkpoints from before the student begins" >&2
    exit 1
  fi
done
# The champions of the clusters are the teachers where they gain (the design): the first
# reading of their measure (BEFORE/report.json) at its last point.
if [ "$TEACHERS" = clusters ] && [ "$REQUIRE_GAIN" = 1 ] \
  && [[ " $PARTS " == *" merge "* || " $PARTS " == *" run "* ]]; then
  gained=$(python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))["points"]; print(r[max(r, key=int)]["reading 1"])' "$BEFORE/report.json")
  if [ "$gained" != gains ]; then
    echo "The champions of the clusters read \"$gained\", not \"gains\": the design takes single-deck champions as teachers instead" >&2
    exit 1
  fi
fi
# Every deck of the pool, and those not held out: the duels the run distils.
decks=$(python3 -c 'import json, sys; print(",".join(sorted(json.load(open(sys.argv[1]))["clusters"])))' "$CLUSTERS")
met=$(python3 -c 'import json, sys; f = json.load(open(sys.argv[1])); print(",".join(sorted(d for d in f["clusters"] if d not in set(f["held"]))))' "$CLUSTERS")
cargo build --release
mkdir -p "$RUNS" "$OUT"
merged=$RUNS/merge.pt

# checkpoint POINT: the checkpoint the student kept after POINT updates.
checkpoint() {
  printf '%s/student/checkpoints/model-%05d.pt' "$RUNS" $((FIRST + $1 - 1))
}
failed() {
  grep -q '"error_type"' "$1"
}
# played FILE SUITE CHECKPOINT: the checkpoint on the suite against START, with how
# each game ended, into FILE.json, at once with others where MEASURE_AT_ONCE says.
played() {
  if [ ! -f "$1.json" ] || failed "$1.json"; then
    at_once "$(basename "$(dirname "$1")")-$(basename "$1")" playing "$@"
  fi
}
playing() {
  local file=$1 suite=$2 network=$3
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --pool-groups "$MEASURE_GROUPS" --seed "$SEED" --suite "$suite" \
    --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}
# taught NAME CHECKPOINT: the checkpoint on each taught cluster's measured decks, on the
# champions' measure's suites, or MEASURE_GAMES of their first deals where named, into
# OUT/cluster-CLUSTER/DECK/NAME.json.
taught() {
  local name=$1 network=$2 cluster folder suite
  for cluster in $TAUGHT; do
    for folder in "$BEFORE/cluster-$cluster"/*/; do
      [ -f "$folder/suite.json" ] || continue
      suite=$folder/suite.json
      if [ -n "$MEASURE_GAMES" ]; then
        suite=$OUT/cluster-$cluster/$(basename "$folder")/suite-$MEASURE_GAMES.json
        mkdir -p "$(dirname "$suite")"
        [ -f "$suite" ] || "${python[@]}" tools/deck_clusters.py cut-suite "$folder/suite.json" \
          --games "$MEASURE_GAMES" --output "$suite"
      fi
      played "$OUT/cluster-$cluster/$(basename "$folder")/$name" "$suite" "$network"
    done
  done
}

if [[ " $PARTS " == *" merge "* ]]; then
  [ -f "$merged" ] || "${python[@]}" tools/merge_checkpoints.py "$START" "${champions[@]}" \
    --output "$merged"
  taught merge "$merged"
  all_done
  # shellcheck disable=SC2086
  chosen=$("${python[@]}" tools/deck_clusters.py merge-keeps "$CLUSTERS" "$OUT" \
    --before "$BEFORE" --taught $TAUGHT --teachers "$TEACHERS")
  if [ "$chosen" = merge ]; then
    echo "$merged" > "$RUNS/student.start"
  else
    echo "$START" > "$RUNS/student.start"
  fi
  echo "$(date +%H:%M) the student starts from $(cat "$RUNS/student.start")"
fi

# student: the run, gone on from its last checkpoint where it stops.
student() {
  local try latest from arguments
  from=$START
  [ ! -f "$RUNS/student.start" ] || from=$(cat "$RUNS/student.start")
  arguments=(
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS"
    --run "$RUNS/student" --learner "$decks" --opponents "$THIRTEEN" --duels "$DUELS"
    --eval-every 0 --seed "$SEED" --ppo-epochs 1
    --pool-slots "$FAST_SLOTS" --rollout-estimates kept
    --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH" --inference-graphs 0 --pool-groups 2
    --self-play-duels "$DUELS" --self-play-weights "$RUNS/student.weights.json"
    --distill-reference "$START" --distill-weight "$DISTILL_WEIGHT" --distill-decks "$met"
    --distill-teachers "$RUNS/teachers.json" --policy-loss-weight "$POLICY_LOSS_WEIGHT"
  )
  # shellcheck disable=SC2206
  [ -z "$WIDTHS" ] || arguments+=($WIDTHS)
  # shellcheck disable=SC2206
  [ -z "$TRAIN_ARGS" ] || arguments+=($TRAIN_ARGS)
  local begun=0
  if [ -n "$FROM" ]; then
    from=$(RUNS=$FROM checkpoint "$FROM_POINT")
    begun=$FROM_POINT
    if [ ! -f "$from" ]; then
      echo "Missing $from, the student to go on from" >&2
      return 1
    fi
  fi
  # The checkpoints the means read, by the run's own updates.
  local point back
  arguments+=(--keep-checkpoints-at)
  for point in $POINTS; do
    for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
      arguments+=($((point - back * STEP - begun)))
    done
  done
  for ((try = 1; try <= TRIES; try++)); do
    if ! ls "$RUNS/student"/checkpoints/model-*.pt > /dev/null 2>&1; then
      "${python[@]}" -m ygo_training train "${arguments[@]}" --resume "$from" \
        --resume-learning-rate "$RATE" --updates $((UPDATES - begun)) && return 0
    elif [ ! -f "$(checkpoint "$UPDATES")" ]; then
      latest=$(basename "$(ls "$RUNS/student"/checkpoints/model-*.pt | sort | tail -1)" .pt)
      "${python[@]}" -m ygo_training train "${arguments[@]}" --continue \
        --updates $((FIRST + UPDATES - 1 - 10#${latest#model-})) && return 0
    else
      return 0
    fi
    echo "$(date +%H:%M) the student stopped, try $try of $TRIES: on from its last checkpoint" >&2
  done
  return 1
}

if [[ " $PARTS " == *" run "* ]]; then
  # shellcheck disable=SC2086
  [ -f "$RUNS/student.weights.json" ] || "${python[@]}" tools/deck_clusters.py distill-weights \
    "$CLUSTERS" --taught $TAUGHT --share "$SHARE" --teachers "$TEACHERS" --learner "$LEARNER" \
    --output "$RUNS/student.weights.json"
  # shellcheck disable=SC2086
  [ -f "$RUNS/teachers.json" ] || "${python[@]}" tools/deck_clusters.py distill-teachers \
    "$CLUSTERS" --taught $TAUGHT --teachers "$TEACHERS" --checkpoints "${champions[@]}" \
    --output "$RUNS/teachers.json"
  mkdir -p "$LOGS"
  student 2>&1 | tee -a "$LOGS/student.log"
fi

if [[ " $PARTS " == *" measure "* ]]; then
  for point in $POINTS; do
    mean=$RUNS/student-mean/$point.pt
    if [ ! -f "$mean" ]; then
      kept=()
      for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
        kept+=("$(checkpoint $((point - back * STEP)))")
      done
      mkdir -p "$(dirname "$mean")"
      "${python[@]}" tools/mean_checkpoint.py "${kept[@]}" --output "$mean"
    fi
  done
  for point in $POINTS; do
    taught "student-$point" "$RUNS/student-mean/$point.pt"
  done
  rest=$REST
  # shellcheck disable=SC2086
  [ -n "$rest" ] || [ "$REST_PER_CLUSTER" = 0 ] || rest=$("${python[@]}" tools/deck_clusters.py \
    others "$CLUSTERS" --taught $TAUGHT --seed "$SEED" --among "$AMONG" \
    --per-cluster "$REST_PER_CLUSTER")
  # beside FOLDER DECK: START and the student at each of POINTS (and the merge, where
  # made) on DECK's suite of DRAWN_GAMES against each deck met, in FOLDER.
  beside() {
    local folder=$1 deck=$2 held_games=$3
    mkdir -p "$folder"
    [ -f "$folder/suite.json" ] || "${python[@]}" tools/deck_clusters.py suite "$CLUSTERS" \
      "$deck" --games "$DRAWN_GAMES" --held-games "$held_games" --output "$folder/suite.json"
    played "$folder/start" "$folder/suite.json" "$START"
    for point in $POINTS; do
      played "$folder/student-$point" "$folder/suite.json" "$RUNS/student-mean/$point.pt"
    done
    [ ! -f "$merged" ] || played "$folder/merge" "$folder/suite.json" "$merged"
  }
  for deck in $rest; do
    beside "$OUT/others/$deck" "$deck" "$DRAWN_HELD_GAMES"
  done
  if [ "$HELD_LEARNERS" = 1 ]; then
    for deck in $(python3 -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["held"]))' "$CLUSTERS"); do
      beside "$OUT/held/$deck" "$deck" 0
    done
  fi
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/deck_clusters.py distilled-report "$CLUSTERS" "$OUT" --before "$BEFORE" \
    --taught $TAUGHT --teachers "$TEACHERS" --points $POINTS --runs "$RUNS" | tee "$OUT/report.txt"
fi
