#!/usr/bin/env bash
# A network from nothing on the tournament lists of 2010-11
# (experiments/2026-12-11-from-nothing-tournament-lists.md; docs/gen-3-candidates.md, 27):
# 7M, built from the network of SEED (`train --init-seed`), trained by self-play alone on the
# lists staged in LISTS (tools/tournament_lists.py stage), any two of them in a duel, the
# latest network in both seats, PPO at RATE, 520 duels an update, the batches' settings for
# speed (duels in flight, minibatches of 512, one pass). Read at POINTS, in updates of the
# learner, on the pool's own lists of the archetypes those lists play, which it never plays
# in training. Run from the repository root, a part a job of the queue. PARTS names what is
# made, in its order:
#
# run. The learner to LAST updates, from where it stands: as one ring of OF runs
# (experiments/commands/ring.sh), the learner's checkpoint after every 500 updates kept, or,
# with OF=1, one run alone. Asked to stop (STOP_FILE, a queue's pause), it stops at the end of
# an update and goes on from there when started again; with HOURS, so too once HOURS have
# passed, so that a queue's job is a part of the run whatever its pace.
#
# measure. Each point of POINTS the learner has made, its checkpoint at that update at its
# first choice in the network's seat, on the readings' suites (SUITES, made by
# tools/tournament_lists.py suites where they are not there): every ordered pairing of the 17
# decks read on, GAMES games each, against batch seven's network, gen 2's student (STUDENT), each
# deck's own pilot, and each champion of gen 2 (CHAMPIONS/DECK-clusters-mean/960.pt) in the
# pairings where the other seat plays its deck; beside them, against batch seven on the
# tournament lists, and against the learner at the point before on the pairings. An opponent
# not there yet (the student before it is measured) is left for a later measure, as is a
# file whose case failed. Into OUT/POINT/OPPONENT.json, AT_ONCE measures at a time.
#
# report. tools/from_nothing_report.py over what is measured, the marks fixed before the
# run, into OUT/report.txt and OUT/report.json; with OTHER, the other seed's OUT, the two
# runs at the points both made.
#
#   SEED=2012 LAST=8000 bash experiments/commands/from-nothing.sh
set -euo pipefail
PARTS=${PARTS:-run measure report}
SEED=${SEED:-2012}
RUN=${RUN:-runs/gen-3/from-nothing/seed-$SEED}
OUT=${OUT:-analysis/gen-3/from-nothing/seed-$SEED}
LOGS=${LOGS:-$OUT/logs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
SUITES=${SUITES:-analysis/gen-3/from-nothing/suites}
DEVICE=${DEVICE:-cuda}
OF=${OF:-4}
# 80 million duels, gen 1's cost (2026-12-10), at the nearest learner's update a ring of four
# makes.
FULL=153848
LAST=${LAST:-$FULL}
POINTS=${POINTS:-500 1000 2000 4000 8000 16000 32000 64000 128000 $FULL}
# The learner's checkpoints kept, every so many of its runs' updates: every 500 of its own.
STEP=${STEP:-$((500 / OF))}
RATE=${RATE:-1e-4}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
DUELS=${DUELS:-520}
IN_FLIGHT=${IN_FLIGHT:-1040}
MINIBATCH=${MINIBATCH:-512}
# Named as the batches name them; no duel is played against them (every duel is self-play).
OPPONENTS=${OPPONENTS:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
STOP_FILE=${STOP_FILE:-}
HOURS=${HOURS:-}
# The measures: their deals (the same for every point and both seeds), their games and who
# plays the other seat.
SUITE_SEED=${SUITE_SEED:-2012}
GAMES=${GAMES:-16}
EACH=${EACH:-8}
READ_ON=${READ_ON:-}
BATCH_SEVEN=${BATCH_SEVEN:-runs/expanded-pool/batch-seven-mean/3840.pt}
STUDENT=${STUDENT:-runs/gen2-students-512/37m/student-mean/8192.pt}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
AT_ONCE=${AT_ONCE:-4}
# A measure's threads and its duels on each: a case of 224 games in one round.
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-28}
OTHER=${OTHER:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
if ! [[ "$OF" =~ ^[1-9][0-9]*$ ]] || ((LAST % OF)) || ((STEP < 1)); then
  echo "OF ($OF) runs make the learner, LAST ($LAST) a multiple of it, STEP ($STEP) one at least" >&2
  exit 1
fi
for point in $POINTS; do
  if ((point % OF)); then
    echo "A point is an update the learner makes, a multiple of OF ($OF), not $point" >&2
    exit 1
  fi
done
if ! ls "$LISTS"/tl-*.ydk > /dev/null 2>&1; then
  echo "No list is staged in $LISTS (tools/tournament_lists.py stage)" >&2
  exit 1
fi
export YGO_EXTRA_DECKS=$LISTS
decks=$(cd "$LISTS" && ls tl-*.ydk | sed 's/\.ydk$//' | paste -sd, -)
learner=$RUN
((OF == 1)) || learner=$RUN/r$((OF - 1))

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# made: how many updates the learner has made, 0 where it has no checkpoint.
made() {
  local found origin
  found=$(ls "$learner"/checkpoints/model-*.pt 2> /dev/null | sort | tail -1)
  if [ -z "$found" ]; then
    echo 0
    return
  fi
  origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$learner/run.json")
  echo $(((10#$(basename "$found" .pt | sed 's/^model-//') - origin + 1) * OF))
}

# checkpoint POINT: the learner's checkpoint after POINT updates.
checkpoint() {
  local origin
  origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$learner/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + $1 / OF - 1))
}

# slots THREADS: the pool's slots for IN_FLIGHT duels over THREADS threads, an even number,
# as experiments/commands/cluster-champions.sh works them out.
slots() {
  echo $(((((IN_FLIGHT + $1 - 1) / $1 + 1) / 2) * 2))
}

recipe=(
  --learner "$decks" --opponents "$OPPONENTS" --duels "$DUELS" --self-play-duels "$DUELS"
  --self-play-pairs all --eval-every 0 --seed "$SEED" --workers "$WORKERS" --ppo-epochs 1
  --rollout-estimates kept --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH"
  --inference-graphs 0 --pool-groups 2 --learning-rate "$RATE"
)

if [[ " $PARTS " == *" run "* ]] && ! asked; then
  # The run's own stop file: there once HOURS have passed, or once STOP_FILE is.
  stopping=$STOP_FILE
  watchers=()
  if [ -n "$HOURS" ]; then
    stopping=$(mktemp -d)/stop
    deadline=$(($(date +%s) + $(awk -v h="$HOURS" 'BEGIN { printf "%d", h * 3600 }')))
    (
      while [ ! -e "$stopping" ]; do
        if asked || (($(date +%s) >= deadline)); then
          touch "$stopping"
        fi
        sleep 10
      done
    ) &
    watchers+=($!)
    trap 'kill "${watchers[@]}" 2> /dev/null; rm -rf "$(dirname "$stopping")"' EXIT
  fi
  if ((OF > 1)); then
    env OF="$OF" RUN="$RUN" UPDATES=$((LAST / OF)) STEP="$STEP" START= SEED="$SEED" \
      TRAIN_SEED="$SEED" STOP_FILE="$stopping" LOGS="$LOGS/ring" PYTHON="$PYTHON" \
      DEVICE="$DEVICE" bash "$here/ring.sh" "${recipe[@]}" \
      --pool-threads $((THREADS / OF)) --pool-slots "$(slots $((THREADS / OF)))"
  else
    done=$(made)
    if ((done < LAST)); then
      first=()
      ((done == 0)) || first=(--continue)
      stop=()
      [ -z "$stopping" ] || stop=(--stop-file "$stopping")
      mkdir -p "$LOGS"
      echo "$(date +%H:%M) The run $RUN: $done updates made, $((LAST - done)) to make"
      "${python[@]}" -m ygo_training train --device "$DEVICE" "${recipe[@]}" \
        --pool-threads "$THREADS" --pool-slots "$(slots "$THREADS")" --run "$RUN" \
        --training-seed "$SEED" --init-seed "$SEED" --keep-checkpoints "$STEP" "${stop[@]}" \
        "${first[@]}" --updates $((LAST - done)) < /dev/null >> "$LOGS/run.log" 2>&1
    fi
  fi
  if ((${#watchers[@]})); then
    kill "${watchers[@]}" 2> /dev/null || true
    wait "${watchers[@]}" 2> /dev/null || true
    rm -rf "$(dirname "$stopping")"
    trap - EXIT
  fi
  echo "$(date +%H:%M) The learner stands at $(made) updates"
fi

failed() {
  grep -q '"error_type"' "$1"
}

# have FILE: whether a checkpoint a measure needs is there; told where it is not.
have() {
  [ -f "$1" ] && return 0
  echo "$(date +%H:%M) $1 is not there: measured once it is"
  return 1
}

declare -A queued
# played FILE SUITE SEED OPTION...: the options' checkpoint on the suite, its deals from
# SEED, into FILE.json, AT_ONCE at a time.
played() {
  if { [ ! -f "$1.json" ] || failed "$1.json"; } && [ -z "${queued[$1]:-}" ]; then
    queued[$1]=1
    at_once "$(basename "$(dirname "$1")")-$(basename "$1")" playing "$@"
  fi
}
playing() {
  local file=$1 suite=$2 seed=$3
  shift 3
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$@" --device "$DEVICE" --workers "$WORKERS" \
    --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" --seed "$seed" --suite "$suite" \
    --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  if [ ! -f "$SUITES/pairings.json" ]; then
    read_on=()
    [ -z "$READ_ON" ] || read_on=(--read-on "$READ_ON")
    "${python[@]}" tools/tournament_lists.py suites "$LISTS" "$SUITES" --games "$GAMES" \
      --each "$EACH" --seed "$SUITE_SEED" "${read_on[@]}"
  fi
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  reached=$(made)
  before=
  for point in $POINTS; do
    ((point <= reached)) || break
    network=$(checkpoint "$point")
    at=$OUT/$point
    if have "$BATCH_SEVEN"; then
      played "$at/batch-seven" "$SUITES/pairings.json" "$SUITE_SEED" "$network" \
        --opponent-checkpoint "$BATCH_SEVEN"
    fi
    played "$at/pilots" "$SUITES/pilots.json" "$SUITE_SEED" "$network"
    if have "$STUDENT"; then
      played "$at/student" "$SUITES/pairings.json" "$SUITE_SEED" "$network" \
        --opponent-checkpoint "$STUDENT"
    fi
    for suite in "$SUITES"/champion-*.json; do
      deck=$(basename "$suite" .json)
      deck=${deck#champion-}
      champion=$CHAMPIONS/$deck-clusters-mean/960.pt
      if have "$champion"; then
        offset=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["seed_offset"])' \
          "$suite")
        played "$at/champion-$deck" "$suite" $((SUITE_SEED + offset)) "$network" \
          --opponent-checkpoint "$champion"
      fi
    done
    if have "$BATCH_SEVEN"; then
      played "$at/lists" "$SUITES/lists.json" "$SUITE_SEED" "$network" \
        --opponent-checkpoint "$BATCH_SEVEN"
    fi
    if [ -n "$before" ]; then
      played "$at/before" "$SUITES/pairings.json" "$SUITE_SEED" "$network" \
        --opponent-checkpoint "$(checkpoint "$before")"
    fi
    before=$point
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  other=()
  [ -z "$OTHER" ] || other=(--other "$OTHER")
  mkdir -p "$OUT"
  "${python[@]}" tools/from_nothing_report.py "$OUT" --points $POINTS --duels "$DUELS" \
    "${other[@]}" --output "$OUT/report.json" | tee "$OUT/report.txt"
fi
