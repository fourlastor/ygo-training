#!/usr/bin/env bash
# A network from nothing on the tournament lists of 2010-11
# (experiments/2026-12-11-from-nothing-tournament-lists.md; docs/gen-3-candidates.md, 27):
# 7M, or the network NETWORK's options of `train` make (its widths, how it reads a card's
# identity: the arms of experiments/2026-12-12-width-and-card-rows.md, which
# experiments/commands/from-nothing-arms.sh launches), built from the network of SEED
# (`train --init-seed`), trained by self-play on the lists
# staged in LISTS (tools/tournament_lists.py stage), any two of them in a duel, the latest
# network in both seats, PPO at RATE, 520 duels an update, the batches' settings for speed
# (duels in flight, minibatches of 512, one pass). In PAST_DUELS of each update's duels one of
# its past selves sits in the other seat, drawing its answers: the learner's checkpoint kept
# every PAST_EVERY of its updates from PAST_EVERY on, drawn as it still loses to it, a tenth
# of the updates alike (ygo_training/past_selves.py); only the learner's own seat is learned
# there. Read at POINTS, in updates of the learner, on the pool's own lists of the archetypes
# those lists play, which it never plays in training. Run from the repository root, a part a
# job of the queue. PARTS names what is made, in its order:
#
# run. The learner to LAST updates, from where it stands: as one ring of OF runs
# (experiments/commands/ring.sh), the learner's checkpoint after every 500 updates kept, or,
# with OF=1, one run alone. Asked to stop (STOP_FILE, a queue's pause), it stops at the end of
# an update and goes on from there when started again; with HOURS, so too once HOURS have
# passed, so that a queue's job is a part of the run whatever its pace. With NEW_PINS=1, a run
# that goes on does so across a move of the pins (ring.sh). With START, a ring with no
# checkpoint begins from that checkpoint rather than from nothing, each of its runs (ring.sh's
# START), its updates and points counted from there. With WEIGHTS, a file of ordered pairings of
# the lists with their weights (`train --self-play-weights`), the duels are those pairings by
# their weights rather than any two of the lists: a champion's, its deck in one seat of each
# (experiments/commands/champion-from-nothing.sh). With LEARNERS, decks named apart by commas,
# it learns those in place of the lists, any two of them in a duel
# (experiments/commands/early-pilots.sh). With HELD, a checkpoint, that network sits in the other
# seat of every duel at its first choice, in place of the learner's own and its past selves', and
# only the learner's own seat is learned from (`train --self-play-held`), as gen 2's champions.
# With DECK_CHAMPIONS beside it, a file of champions and the decks each plays, they sit in its
# place where the other seat is dealt a deck of theirs (`train --deck-champions`), CHAMPIONS_MET of
# them an update (`train --champions-met`; 0, all).
#
# measure. Each point of POINTS the learner has made, its checkpoint at that update at its
# first choice in the network's seat, on the readings' suites (SUITES, made by
# tools/tournament_lists.py suites where they are not there): every ordered pairing of the 17
# decks read on, GAMES games each, against batch seven's network, gen 2's student (STUDENT), each
# deck's own pilot, and each champion of gen 2 (CHAMPIONS/DECK-clusters-mean/960.pt) in the
# pairings where the other seat plays its deck; beside them, against batch seven on the
# tournament lists, against batch seven and the student on the lists left out of LISTS only as
# unofficial (UNSEEN, where it holds any), and against the learner at the point before on the
# pairings. An opponent
# not there yet (the student before it is measured) is left for a later measure, as is a
# file whose case failed. Into OUT/POINT/OPPONENT.json, AT_ONCE measures at a time. Then each
# mark met on those deals and not yet confirmed (tools/from_nothing_report.py --to-confirm)
# is measured again at its point on the second deals, of CONFIRM_SEED, the same for both
# seeds (OUT/POINT/confirm); where they do not meet it, the next point that meets it is, in
# its turn. Then at the points of the confirmed marks and at SAMPLED, the network drawing its
# answers at SAMPLED_AT against the four marked opponents on the fixed deals, batch seven, the
# student and the champions drawing theirs at it too, the pilots as they are
# (OUT/POINT/sampled). With READINGS, those readings alone at each point, by their files' names
# (batch-seven, pilots, student, champions, lists, unseen, unseen-student, before), and neither
# the confirmations nor the drawn answers.
#
# exploit. Exploiters of the network, as of each generation before it
# (tools/from_nothing_exploiters.py). Their pairings: EXPLOIT_COUNT ordered pairings of the
# decks read on, never a deck against itself, drawn by EXPLOIT_SEED among those where batch
# seven, playing both decks, wins from a quarter to three quarters of the games with the
# victim's deck (its own games of the readings' pairings, EXPLOITS/balance.json; the draw
# EXPLOITS/pairings.txt, made once). Their victims: the anchors (ANCHORS: batch seven, and gen
# 2's student once it is there), once for both seeds, in EXPLOITS/anchors; and the learner's
# checkpoint at the points of its confirmed marks and at EXPLOIT_AT, those made, in
# OUT/exploit/POINT. For each victim and pairing an exploiter: it starts as batch seven,
# whatever it exploits, and plays every duel of EXPLOIT_UPDATES updates of DUELS against the
# victim held at its first choice, in its pairing alone, at RATE, its own seat alone learned
# from (`train --self-play-held`, as experiments/commands/pairing-exploiters.sh made them),
# EXPLOITERS at a time with EXPLOIT_THREADS threads each, under EXPLOIT_RUNS; then measured,
# with batch seven beside it as its start, against its victim on EXPLOIT_GAMES deals of its
# pairing (half from each seat), AT_ONCE at a time. A part goes on from where the last one
# stood.
#
# report. tools/from_nothing_report.py over what is measured, the marks fixed before the
# run, into OUT/report.txt and OUT/report.json; with OTHER, the other seed's OUT, the two
# runs at the points both made. Then the exploiters' report, where their pairings are
# drawn, into OUT/exploit/report.txt and report.json.
#
#   SEED=2012 LAST=8000 bash experiments/commands/from-nothing.sh
set -euo pipefail
PARTS=${PARTS:-run measure exploit report}
SEED=${SEED:-2012}
RUN=${RUN:-runs/gen-3/from-nothing/seed-$SEED}
OUT=${OUT:-analysis/gen-3/from-nothing/seed-$SEED}
LOGS=${LOGS:-$OUT/logs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
LEARNERS=${LEARNERS:-}
SUITES=${SUITES:-analysis/gen-3/from-nothing/suites}
# The lists left out of LISTS only as unofficial, naming no card (tools/tournament_lists.py
# stage-unseen): neither the network nor gen 1 and gen 2 trained on them, and both know their
# cards as well (experiments/2026-12-11-from-nothing-tournament-lists.md, agreed on
# 2026-12-13). Read beside the others without a mark; empty, or a folder with no list staged,
# reads none.
UNSEEN=${UNSEEN-$HOME/ygo-training/tournament-lists-2011-unseen}
DEVICE=${DEVICE:-cuda}
# Options of `train` that make another network than 7M, given to every run of the learner.
NETWORK=${NETWORK:-}
# Options of `evaluate-suite` for the learner's seat in each of its measures: the levers its
# runs train with (`--chain-pass`). With any, it is not measured against its point before,
# which would sit without them (experiments/commands/from-nothing-lever.sh).
PLAY=${PLAY:-}
read -ra play <<< "$PLAY"
READINGS=${READINGS:-}
OF=${OF:-4}
# 80 million duels, gen 1's cost (2026-12-10), at the nearest learner's update a ring of four
# makes.
FULL=153848
LAST=${LAST:-$FULL}
POINTS=${POINTS:-500 1000 2000 4000 8000 16000 32000 64000 128000 $FULL}
# The learner's checkpoints kept, every so many of its runs' updates: every 500 of its own.
STEP=${STEP:-$((500 / OF))}
RATE=${RATE:-1e-4}
START=${START:-}
WEIGHTS=${WEIGHTS:-}
HELD=${HELD:-}
DECK_CHAMPIONS=${DECK_CHAMPIONS:-}
CHAMPIONS_MET=${CHAMPIONS_MET:-0}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
# The threads that build a pass's minibatches (`train --minibatch-builders`).
BUILDERS=${BUILDERS:-3}
# Options of `train` that change how fast it goes and nothing it learns (`--pool-yields`).
MACHINE=${MACHINE:-}
DUELS=${DUELS:-520}
IN_FLIGHT=${IN_FLIGHT:-1040}
MINIBATCH=${MINIBATCH:-512}
# The past selves: in so many of an update's duels, kept every so many of the learner's
# updates, the first at as many.
PAST_DUELS=${PAST_DUELS:-104}
PAST_EVERY=${PAST_EVERY:-2000}
# Exploiters in the past selves' place: the file that names them (`train --exploiters`), and in so
# many of an update's duels (experiments/commands/exploited-champion.sh).
EXPLOITERS_FILE=${EXPLOITERS_FILE:-}
EXPLOITER_DUELS=${EXPLOITER_DUELS:-$PAST_DUELS}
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
# The second deals, on which a mark met is confirmed: 5,000 from the first, so that no game
# of theirs is dealt as one of the first (a game's seed is its suite's, its case's place ten
# million times, its opponent's ten thousand times, and its own place).
CONFIRM_SEED=${CONFIRM_SEED:-$((SUITE_SEED + 5000))}
# The milestones beside the confirmed marks, in updates of the learner: 32,000, 64,000 and
# 128,000, those before LAST, and LAST. The network's drawn answers are read at them, at the
# temperature it and the networks against it draw at.
milestones=$(for point in 32000 64000 128000; do ((point >= LAST)) || printf '%s ' "$point"; done)$LAST
SAMPLED=${SAMPLED:-$milestones}
SAMPLED_AT=${SAMPLED_AT:-1}
# The exploiters: their measures and their pairings for both seeds, their runs, the anchors
# made here (none on the machine of the other seed), and the points they are made at beside
# the confirmed marks', in updates of the learner.
EXPLOITS=${EXPLOITS:-analysis/gen-3/from-nothing/exploit}
EXPLOIT_RUNS=${EXPLOIT_RUNS:-runs/gen-3/from-nothing/exploit}
ANCHORS=${ANCHORS-batch-seven student}
EXPLOIT_AT=${EXPLOIT_AT:-$milestones}
EXPLOIT_COUNT=${EXPLOIT_COUNT:-6}
EXPLOIT_SEED=${EXPLOIT_SEED:-2012}
EXPLOIT_UPDATES=${EXPLOIT_UPDATES:-60}
EXPLOIT_GAMES=${EXPLOIT_GAMES:-4096}
EXPLOITERS=${EXPLOITERS:-6}
EXPLOIT_THREADS=${EXPLOIT_THREADS:-4}
EXPLOIT_SLOTS=${EXPLOIT_SLOTS:-16}
BATCH_SEVEN=${BATCH_SEVEN:-runs/expanded-pool/batch-seven-mean/3840.pt}
STUDENT=${STUDENT:-runs/gen2-students-512/37m/student-mean/8192.pt}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
AT_ONCE=${AT_ONCE:-4}
# A measure's threads and its duels on each, the games of all its cases together
# (`evaluate-suite --together`): the lists' 613 cases of sixteen games, one after another, left
# the card two thirds idle and took 25 minutes; together, some four.
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-64}
OTHER=${OTHER:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
if ! [[ "$OF" =~ ^[1-9][0-9]*$ ]] || ((LAST % OF)) || ((STEP < 1)); then
  echo "OF ($OF) runs make the learner, LAST ($LAST) a multiple of it, STEP ($STEP) one at least" >&2
  exit 1
fi
for point in $SAMPLED $EXPLOIT_AT; do
  if [[ " $POINTS " != *" $point "* ]]; then
    echo "SAMPLED's and EXPLOIT_AT's $point is not a point of POINTS: no measure there to read it beside" >&2
    exit 1
  fi
done
if ((EXPLOIT_GAMES < 2 || EXPLOIT_GAMES % 2)); then
  echo "EXPLOIT_GAMES is even, half of a pairing's deals from each seat" >&2
  exit 1
fi
for point in $POINTS; do
  if ((point % OF)); then
    echo "A point is an update the learner makes, a multiple of OF ($OF), not $point" >&2
    exit 1
  fi
done
if [ -z "$LEARNERS" ] && ! ls "$LISTS"/tl-*.ydk > /dev/null 2>&1; then
  echo "No list is staged in $LISTS (tools/tournament_lists.py stage)" >&2
  exit 1
fi
export YGO_EXTRA_DECKS=$LISTS
decks=$LEARNERS
[ -n "$decks" ] || decks=$(cd "$LISTS" && ls tl-*.ydk | sed 's/\.ydk$//' | paste -sd, -)
unseen=
if [ -n "$UNSEEN" ] && ls "$UNSEEN"/tl-*.ydk > /dev/null 2>&1; then
  unseen=$UNSEEN
fi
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

pairs=(--self-play-pairs all)
if [ -n "$WEIGHTS" ]; then
  if [ ! -f "$WEIGHTS" ]; then
    echo "Missing $WEIGHTS, the weights of the duels' pairings" >&2
    exit 1
  fi
  pairs=(--self-play-weights "$WEIGHTS")
fi
others=(
  --past-selves "$learner" --past-self-duels "$PAST_DUELS" --past-self-every "$PAST_EVERY"
  --past-self-first "$PAST_EVERY"
)
if [ -n "$EXPLOITERS_FILE" ]; then
  if [ ! -f "$EXPLOITERS_FILE" ]; then
    echo "Missing $EXPLOITERS_FILE, the exploiters the learner meets" >&2
    exit 1
  fi
  others=(--exploiters "$EXPLOITERS_FILE" --exploiter-duels "$EXPLOITER_DUELS")
fi
if [ -n "$HELD" ]; then
  if [ ! -f "$HELD" ]; then
    echo "Missing $HELD, the network held in the other seat" >&2
    exit 1
  fi
  others=(--self-play-held --opponent-checkpoint "$HELD")
fi
if [ -n "$DECK_CHAMPIONS" ]; then
  if [ -z "$HELD" ] || [ ! -f "$DECK_CHAMPIONS" ]; then
    echo "DECK_CHAMPIONS, a file ($DECK_CHAMPIONS), sit in the place of HELD, which plays the other decks" >&2
    exit 1
  fi
  others+=(--deck-champions "$DECK_CHAMPIONS")
  if ((CHAMPIONS_MET)); then others+=(--champions-met "$CHAMPIONS_MET"); fi
fi
recipe=(
  --learner "$decks" --opponents "$OPPONENTS" --duels "$DUELS" --self-play-duels "$DUELS"
  "${pairs[@]}" --eval-every 0 --seed "$SEED" --workers "$WORKERS" --ppo-epochs 1
  --rollout-estimates kept --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH"
  --inference-graphs 0 --pool-groups 2 --minibatch-builders "$BUILDERS" --learning-rate "$RATE" "${others[@]}"
)
read -ra network <<< "$NETWORK"
read -ra machine <<< "$MACHINE"
recipe+=("${network[@]}" "${machine[@]}")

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
    env OF="$OF" RUN="$RUN" UPDATES=$((LAST / OF)) STEP="$STEP" START="$START" RATE="$RATE" \
      SEED="$SEED" \
      TRAIN_SEED="$SEED" STOP_FILE="$stopping" LOGS="$LOGS/ring" PYTHON="$PYTHON" \
      DEVICE="$DEVICE" bash "$here/ring.sh" "${recipe[@]}" \
      --pool-threads $((THREADS / OF)) --pool-slots "$(slots $((THREADS / OF)))"
  else
    done=$(made)
    if ((done < LAST)); then
      first=()
      ((done == 0)) || first=(--continue)
      ((done == 0)) || [ -z "${NEW_PINS:-}" ] || first+=(--new-pins)
      ((done > 0)) || [ -z "$START" ] || first=(--resume "$START" --resume-learning-rate "$RATE")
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
    local name=${1#"$OUT"/}
    name=${name#"$EXPLOITS"/}
    at_once "${name//\//-}" playing "$@"
  fi
}
playing() {
  local file=$1 suite=$2 seed=$3
  shift 3
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$@" --together --device "$DEVICE" --workers "$WORKERS" \
    --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" --seed "$seed" --suite "$suite" \
    --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

# reported OPTION...: tools/from_nothing_report.py over what is measured.
reported() {
  # shellcheck disable=SC2086
  "${python[@]}" tools/from_nothing_report.py "$OUT" --points $POINTS --duels "$DUELS" "$@"
}

# against POINT KIND OPPONENT: the learner's checkpoint after POINT updates against a marked
# OPPONENT (pilots, batch-seven, student or champions), at its first choice on the fixed deals
# (KIND empty) into OUT/POINT, on the second deals (KIND confirm) into OUT/POINT/confirm, or
# drawing its answers on the fixed deals, as the networks against it draw theirs (KIND
# sampled), into OUT/POINT/sampled.
against() {
  local point=$1 kind=$2 opponent=$3 network at seed held suite deck champion offset
  local own=("${play[@]}") theirs=()
  network=$(checkpoint "$point")
  at=$OUT/$point
  seed=$SUITE_SEED
  case $kind in
    "") ;;
    confirm)
      at=$at/confirm
      seed=$CONFIRM_SEED
      ;;
    sampled)
      at=$at/sampled
      own+=(--temperature "$SAMPLED_AT")
      theirs=(--opponent-temperature "$SAMPLED_AT")
      ;;
    *)
      echo "A measure is on the fixed deals, confirm or sampled, not $kind" >&2
      return 1
      ;;
  esac
  case $opponent in
    pilots)
      played "$at/pilots" "$SUITES/pilots.json" "$seed" "$network" "${own[@]}"
      ;;
    batch-seven | student)
      held=$BATCH_SEVEN
      [ "$opponent" = batch-seven ] || held=$STUDENT
      if have "$held"; then
        played "$at/$opponent" "$SUITES/pairings.json" "$seed" "$network" \
          --opponent-checkpoint "$held" "${own[@]}" "${theirs[@]}"
      fi
      ;;
    champions)
      for suite in "$SUITES"/champion-*.json; do
        deck=$(basename "$suite" .json)
        deck=${deck#champion-}
        champion=$CHAMPIONS/$deck-clusters-mean/960.pt
        if have "$champion"; then
          offset=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["seed_offset"])' \
            "$suite")
          played "$at/champion-$deck" "$suite" $((seed + offset)) "$network" \
            --opponent-checkpoint "$champion" "${own[@]}" "${theirs[@]}"
        fi
      done
      ;;
    *)
      echo "A marked opponent is pilots, batch-seven, student or champions, not $opponent" >&2
      return 1
      ;;
  esac
}

# wanted NAME: whether the reading NAME is one of those to make.
wanted() {
  [ -z "$READINGS" ] || [[ " $READINGS " == *" $1 "* ]]
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  if [ ! -f "$SUITES/pairings.json" ]; then
    read_on=()
    [ -z "$READ_ON" ] || read_on=(--read-on "$READ_ON")
    "${python[@]}" tools/tournament_lists.py suites "$LISTS" "$SUITES" --games "$GAMES" \
      --each "$EACH" --seed "$SUITE_SEED" "${read_on[@]}"
  fi
  if [ -n "$unseen" ] && [ ! -f "$SUITES/unseen.json" ]; then
    "${python[@]}" tools/tournament_lists.py unseen-suite "$unseen" "$SUITES"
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
    for opponent in batch-seven pilots student champions; do
      ! wanted "$opponent" || against "$point" "" "$opponent"
    done
    if wanted lists && have "$BATCH_SEVEN"; then
      played "$at/lists" "$SUITES/lists.json" "$SUITE_SEED" "$network" \
        --opponent-checkpoint "$BATCH_SEVEN" "${play[@]}"
    fi
    if [ -n "$unseen" ]; then
      # Its lists named for its own measures alone, each begun as it is named here: the run
      # and every other measure see the decks they always saw.
      export YGO_EXTRA_DECKS=$LISTS:$unseen
      for opponent in batch-seven student; do
        held=$BATCH_SEVEN
        name=unseen
        if [ "$opponent" = student ]; then
          held=$STUDENT
          name=unseen-student
        fi
        if wanted "$name" && have "$held"; then
          played "$at/$name" "$SUITES/unseen.json" "$SUITE_SEED" "$network" \
            --opponent-checkpoint "$held" "${play[@]}"
        fi
      done
      export YGO_EXTRA_DECKS=$LISTS
    fi
    if [ -n "$before" ] && ((${#play[@]} == 0)) && wanted before; then
      played "$at/before" "$SUITES/pairings.json" "$SUITE_SEED" "$network" \
        --opponent-checkpoint "$(checkpoint "$before")"
    fi
    before=$point
  done
  all_done
  # The marks met and not confirmed, each on the second deals at its point; where those do
  # not meet it, the next point that meets it in its turn, until none is left or none is new
  # (a measure that failed is not played again in the same part).
  waited=
  while [ -z "$READINGS" ] && ! asked; do
    waiting=$(reported --to-confirm)
    if [ -z "$waiting" ] || [ "$waiting" = "$waited" ]; then
      break
    fi
    waited=$waiting
    mapfile -t marks <<< "$waiting"
    for mark in "${marks[@]}"; do
      against "${mark% *}" confirm "${mark#* }"
    done
    all_done
  done
  # The drawn answers, at the points of the confirmed marks and at SAMPLED, those made.
  # shellcheck disable=SC2086
  for point in $([ -n "$READINGS" ] || { reported --marked; printf '%s\n' $SAMPLED; } | sort -nu); do
    ((point <= reached)) || continue
    for opponent in batch-seven pilots student champions; do
      against "$point" sampled "$opponent"
    done
  done
  all_done
fi

# exploited RUN: an exploiter's checkpoint after EXPLOIT_UPDATES updates, its run's
# model-(FIRST + EXPLOIT_UPDATES - 1), FIRST batch seven's step.
exploited() {
  printf '%s/checkpoints/model-%05d.pt' "$1" $((FIRST + EXPLOIT_UPDATES - 1))
}

# exploiter RUN HELD PLAYED PLAYING: from batch seven, or from where it stands, the
# exploiter of PLAYING's deck against HELD playing PLAYED's deck.
exploiter() {
  local run=$1 held=$2 played=$3 playing=$4 latest weights
  mkdir -p "$(dirname "$run")"
  weights=$run.weights.json
  [ -f "$weights" ] || printf '{"%s>%s": 1.0}\n' "$playing" "$played" > "$weights"
  local arguments=(
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$EXPLOIT_THREADS"
    --pool-slots "$EXPLOIT_SLOTS" --run "$run" --learner "$playing,$played"
    --opponents "$OPPONENTS" --duels "$DUELS" --eval-every 0
    --keep-checkpoints "$EXPLOIT_UPDATES" --seed "$EXPLOIT_SEED"
    --training-seed "$EXPLOIT_SEED" --ppo-epochs 1 --self-play-duels "$DUELS"
    --self-play-weights "$weights" --self-play-held --opponent-checkpoint "$held"
  )
  if ! ls "$run"/checkpoints/model-*.pt > /dev/null 2>&1; then
    "${python[@]}" -m ygo_training train "${arguments[@]}" --resume "$BATCH_SEVEN" \
      --resume-learning-rate "$RATE" --updates "$EXPLOIT_UPDATES"
  elif [ ! -f "$(exploited "$run")" ]; then
    latest=$(basename "$(ls "$run"/checkpoints/model-*.pt | sort | tail -1)" .pt)
    "${python[@]}" -m ygo_training train "${arguments[@]}" --continue \
      --updates $((FIRST + EXPLOIT_UPDATES - 1 - 10#${latest#model-}))
  fi
}

if [[ " $PARTS " == *" exploit "* ]] && ! asked; then
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  measures=$AT_ONCE
  if ! have "$BATCH_SEVEN"; then
    exit 1
  fi
  FIRST=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1] + ".json"))["step"])' \
    "$BATCH_SEVEN")
  reached=$(made)
  mkdir -p "$EXPLOITS/suites"
  # Batch seven against itself on the readings' pairings, then the pairings drawn on it.
  played "$EXPLOITS/balance" "$SUITES/pairings.json" "$SUITE_SEED" "$BATCH_SEVEN" \
    --opponent-checkpoint "$BATCH_SEVEN"
  all_done
  if [ ! -f "$EXPLOITS/pairings.txt" ]; then
    "${python[@]}" tools/from_nothing_exploiters.py draw "$EXPLOITS/balance.json" \
      --count "$EXPLOIT_COUNT" --seed "$EXPLOIT_SEED" > "$EXPLOITS/pairings.txt.part"
    mv "$EXPLOITS/pairings.txt.part" "$EXPLOITS/pairings.txt"
  fi
  mapfile -t pairings < "$EXPLOITS/pairings.txt"
  # The victims: the anchors there, then the learner at the points of its confirmed marks and
  # at EXPLOIT_AT, those made.
  names=()
  networks=()
  folders=()
  runs=()
  for anchor in $ANCHORS; do
    case $anchor in
      batch-seven) network=$BATCH_SEVEN ;;
      student) network=$STUDENT ;;
      *)
        echo "An anchor is batch-seven or student, not $anchor" >&2
        exit 1
        ;;
    esac
    have "$network" || continue
    names+=("$anchor")
    networks+=("$network")
    folders+=("$EXPLOITS/anchors/$anchor")
    runs+=("$EXPLOIT_RUNS/anchors/$anchor")
  done
  # shellcheck disable=SC2086
  for point in $({ reported --marked; printf '%s\n' $EXPLOIT_AT; } | sort -nu); do
    ((point <= reached)) || continue
    names+=("$point")
    networks+=("$(checkpoint "$point")")
    folders+=("$OUT/exploit/$point")
    runs+=("$EXPLOIT_RUNS/seed-$SEED/$point")
  done
  # Their exploiters, EXPLOITERS at a time.
  AT_ONCE=$EXPLOITERS
  for index in "${!names[@]}"; do
    for pairing in "${pairings[@]}"; do
      name=${pairing#*:}-vs-${pairing%%:*}
      run=${runs[$index]}/$name
      if [ ! -f "$(exploited "$run")" ]; then
        at_once "exploit-${names[$index]}-$name" exploiter "$run" "${networks[$index]}" \
          "${pairing%%:*}" "${pairing#*:}"
      fi
    done
  done
  all_done
  # Then each, and batch seven as its start, against its victim on its pairing's deals.
  AT_ONCE=$measures
  for index in "${!names[@]}"; do
    for pairing in "${pairings[@]}"; do
      name=${pairing#*:}-vs-${pairing%%:*}
      suite=$EXPLOITS/suites/$name.json
      [ -f "$suite" ] || printf '{"name": "%s", "primary": "%s", "cases": [{"name": "%s", "learner": "%s", "opponent": "%s", "opponent_policy": "checkpoint", "games": %d}]}\n' \
        "$name" "$name" "$name" "${pairing#*:}" "${pairing%%:*}" "$EXPLOIT_GAMES" > "$suite"
      at=${folders[$index]}/$name
      played "$at/start" "$suite" "$EXPLOIT_SEED" "$BATCH_SEVEN" \
        --opponent-checkpoint "${networks[$index]}"
      played "$at/exploiter" "$suite" "$EXPLOIT_SEED" "$(exploited "${runs[$index]}/$name")" \
        --opponent-checkpoint "${networks[$index]}"
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  other=()
  [ -z "$OTHER" ] || other=(--other "$OTHER")
  mkdir -p "$OUT"
  reported "${other[@]}" --output "$OUT/report.json" | tee "$OUT/report.txt"
  if [ -f "$EXPLOITS/pairings.txt" ]; then
    victims=()
    for anchor in batch-seven student; do
      victims+=(--victim "$anchor" "$EXPLOITS/anchors/$anchor")
    done
    for point in $POINTS; do
      [ ! -d "$OUT/exploit/$point" ] || victims+=(--victim "$point" "$OUT/exploit/$point")
    done
    mapfile -t pairings < "$EXPLOITS/pairings.txt"
    mkdir -p "$OUT/exploit"
    "${python[@]}" tools/from_nothing_exploiters.py report --start "$BATCH_SEVEN" \
      --pairings "${pairings[@]}" "${victims[@]}" --output "$OUT/exploit/report.json" |
      tee "$OUT/exploit/report.txt"
  fi
fi
