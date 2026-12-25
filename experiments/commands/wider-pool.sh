#!/usr/bin/env bash
# The network of the tournament lists goes on with a wider pool: the lists it knows and the new
# decks of 2026-12-25 (experiments/2026-12-25-wider-pool.md; tools/wider_pool.py). Run from the
# repository root, a part a job of the queue. PARTS names what is made, in its order:
#
# run. For each arm of ARMS, from TAKEN's network after TAKEN_LAST updates to LAST more of the
# learner: experiments/commands/from-nothing.sh, a ring of OF runs, on the lists of LISTS and the
# new ones of NEW that are learned (RUNS/split.json: LEFT_OUT themes are left out whole, and one
# list of each other). The arms differ in how the duels are shared:
#   every-list  any two of the lists, each alike
#   every-kind  every kind of the first pool and every new theme alike, and the lists of one alike
#               (PAIRINGS ordered pairings drawn so, RUNS/every-kind.json)
# A checkpoint every 500 updates of the learner. One that has made its updates goes on from there
# to a larger LAST. With VIEW=full the arm, ARM-full, is a network shown all a player can tell:
# it begins from TAKEN's made to read it (tools/widen_checkpoint.py --seat-view full,
# RUNS/start-full), which answers as TAKEN's does.
#
# measure. TAKEN's network (taken/0), each arm's at POINTS, those made, and, with BESIDE=1, a
# network of the first pool alone before and after as long, the recipe's (RECIPE) at 16,000 and at
# 20,000 updates (recipe/16000, recipe/20000), at its first choice with OTHER, gen 1's network, in the other seat: on the first pool's lists, the new ones learned,
# those held out of a theme that is learned, those of the themes left out whole, and the 71
# hand-made decks, and once more on those learned with their pilots in the other seat,
# PAIRS pairs of lists of each, both ways round, on the same deals for all
# (OUT/suites); into OUT/NETWORK/POINT/GROUP.json, AT_ONCE at a time. With MEAN_OF over 1, beside
# each arm at LAST the mean of its last MEAN_OF checkpoints, one every 500 updates
# (tools/mean_checkpoint.py), as ARM-mean/LAST.
#
# search. Asked for by name only: each arm's network at LAST searched (tools/network_search.py, by
# its screen) in SEARCH_GAMES games among the first pool's lists and as many among the new ones
# learned, the same deals for every network, OTHER in the other seat: what its own plays leave a
# game, into OUT/ARM/LAST/search-GROUP.txt and beside it. With SEARCH_START, the network the arms
# begin from before them, into OUT/taken/0.
#
# report. tools/wider_pool.py report over what is measured, by the readings fixed before the runs,
# into OUT/report.txt and OUT/report.json.
#
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from
# there when started again.
#
#   ARMS=every-list bash experiments/commands/wider-pool.sh
set -euo pipefail
PARTS=${PARTS:-run measure report}
ARMS=${ARMS:-every-list every-kind}
SEED=${SEED:-2016}
RUNS=${RUNS:-runs/gen-3/wider-pool}
OUT=${OUT:-analysis/gen-3/wider-pool}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
NEW=${NEW:-$HOME/ygo-training/new-decks-2026-12-25}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
THEMES=${THEMES:-data/deck-clusters/new-decks-2026-12-25.json}
LEFT_OUT=${LEFT_OUT:-13}
PAIRINGS=${PAIRINGS:-60000}
PAIRS=${PAIRS:-1000}
VIEW=${VIEW:-kept}
NETWORK=${NETWORK:---card-rows cards --member-values levels --effect-index kinds --seat-view $VIEW --entropy-coefficient 0.03}
OF=${OF:-4}
LAST=${LAST:-4000}
POINTS=${POINTS:-500 1000 2000 4000}
MEAN_OF=${MEAN_OF:-1}
TAKEN=${TAKEN:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016}
TAKEN_LAST=${TAKEN_LAST:-16000}
# A network of the first pool alone, before and after as many updates as the arms make.
BESIDE=${BESIDE:-1}
RECIPE=${RECIPE:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints}
OTHER=${OTHER:-runs/expanded-pool/batch-seven-mean/3840.pt}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
SUITE_SEED=${SUITE_SEED:-2012}
AT_ONCE=${AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SEARCH_GAMES=${SEARCH_GAMES:-512}
SEARCH_START=${SEARCH_START:-1}
# A trial's: what makes a search a small one, as "--most 3".
SEARCH_TRIAL=${SEARCH_TRIAL:-}
SLOTS=${SLOTS:-28}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
for part in $PARTS; do
  case $part in
    run | measure | search | report) ;;
    *)
      echo "A part is run, measure, search or report, not $part" >&2
      exit 1
      ;;
  esac
done
for arm in $ARMS; do
  case $arm in
    every-list | every-kind) ;;
    *)
      echo "An arm is every-list or every-kind, not $arm" >&2
      exit 1
      ;;
  esac
done
case $VIEW in
  kept) seen= ;;
  full) seen=-full ;;
  *)
    echo "A network's seat is shown what it keeps (kept) or all of it (full), not $VIEW" >&2
    exit 1
    ;;
esac
for folder in "$LISTS" "$NEW"; do
  if ! ls "$folder"/*.ydk > /dev/null 2>&1; then
    echo "No list is staged in $folder" >&2
    exit 1
  fi
done

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# checkpoint RUN POINT: a ring's learner's checkpoint after POINT updates, counted from where the
# run began; from nothing where the run's own record is not there.
checkpoint() {
  local learner=$1/r$((OF - 1)) origin=0
  if [ -f "$learner/run.json" ]; then
    origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
      "$learner/run.json")
  fi
  printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + $2 / OF - 1))
}

start=$(checkpoint "$TAKEN" "$TAKEN_LAST")
for file in "$start" "$OTHER"; do
  if [ ! -f "$file" ]; then
    echo "Missing $file" >&2
    exit 1
  fi
done
mkdir -p "$RUNS" "$OUT"
split=$RUNS/split.json
if [ ! -f "$split" ]; then
  "${python[@]}" tools/wider_pool.py split "$THEMES" "$NEW" "$LISTS" "$split.part" \
    --left-out "$LEFT_OUT"
  mv "$split.part" "$split"
fi

if [[ " $PARTS " == *" run "* ]]; then
  begin=$start
  if [ "$VIEW" = full ]; then
    begin=$RUNS/start-full/$(basename "$start")
    if [ ! -f "$begin" ]; then
      mkdir -p "$RUNS/start-full.part"
      "${python[@]}" tools/widen_checkpoint.py "$start" --seat-view full \
        --output "$RUNS/start-full.part/$(basename "$start")"
      mv "$RUNS/start-full.part" "$RUNS/start-full"
    fi
  fi
  learners=$("${python[@]}" -c 'import json, sys
kinds, split = (json.load(open(path)) for path in sys.argv[1:])
print(",".join([*sorted(kinds["clusters"]), *split["learned"]]))' "$KINDS" "$split")
  for arm in $ARMS; do
    asked && break
    weights=
    if [ "$arm" = every-kind ]; then
      weights=$RUNS/every-kind.json
      if [ ! -f "$weights" ]; then
        "${python[@]}" tools/wider_pool.py pairings "$KINDS" "$THEMES" "$split" "$weights.part" \
          --count "$PAIRINGS"
        mv "$weights.part" "$weights"
      fi
    fi
    echo "$(date +%H:%M) $arm$seen, seed $SEED, on from $begin"
    env PARTS=run SEED="$SEED" LAST="$LAST" POINTS="$LAST" START="$begin" WEIGHTS="$weights" \
      LEARNERS="$learners" NETWORK="$NETWORK" RUN="$RUNS/$arm$seen" OUT="$OUT/$arm$seen" \
      LOGS="$OUT/logs/$arm$seen" LISTS="$LISTS:$NEW" UNSEEN= OF="$OF" THREADS="$THREADS" \
      WORKERS="$WORKERS" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" \
      bash "$here/from-nothing.sh"
  done
fi

playing() {
  mkdir -p "$(dirname "$1")"
  "${python[@]}" -m ygo_training evaluate-suite "$3" --opponent-checkpoint "$OTHER" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --seed "$SUITE_SEED" --suite "$2" --output "$1.json.part" > /dev/null
  "${python[@]}" tools/wider_pool.py whole "$1.json.part"
  mv "$1.json.part" "$1.json"
  echo "$(date +%H:%M) $1"
}

# measured NETWORK/POINT CHECKPOINT: the network on every group, AT_ONCE at a time.
measured() {
  local suite file
  for suite in "$OUT"/suites/*.json; do
    file=$OUT/$1/$(basename "$suite" .json)
    if [ ! -f "$file.json" ]; then
      at_once "${1//\//-}-$(basename "$suite" .json)" playing "$file" "$suite" "$2"
    fi
  done
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  export YGO_EXTRA_DECKS=$LISTS:$NEW
  AT_ONCE_STOP=$STOP_FILE
  LOGS=$OUT/logs/measure
  mkdir -p "$LOGS"
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  if [ ! -d "$OUT/suites" ]; then
    "${python[@]}" tools/wider_pool.py suites "$KINDS" "$THEMES" "$split" "$OUT/suites.part" \
      --pairs "$PAIRS"
    mv "$OUT/suites.part" "$OUT/suites"
  fi
  measured taken/0 "$start"
  for arm in $ARMS; do
    for point in $POINTS; do
      network=$(checkpoint "$RUNS/$arm$seen" "$point")
      if [ -f "$network" ]; then
        measured "$arm$seen/$point" "$network"
      else
        echo "Not made yet: $network"
      fi
    done
    if [ "$MEAN_OF" -gt 1 ] && [ -f "$(checkpoint "$RUNS/$arm$seen" "$LAST")" ]; then
      mean=$RUNS/$arm$seen-mean/$LAST.pt
      if [ ! -f "$mean" ]; then
        last=()
        for ((back = MEAN_OF - 1; back >= 0; back--)); do
          last+=("$(checkpoint "$RUNS/$arm$seen" $((LAST - 500 * back)))")
        done
        mkdir -p "$(dirname "$mean")"
        "${python[@]}" tools/mean_checkpoint.py "${last[@]}" --output "$mean"
      fi
      measured "$arm$seen-mean/$LAST" "$mean"
    fi
  done
  if [ "$BESIDE" = 1 ]; then
    for point in 16000 20000; do
      network=$(printf '%s/model-%05d.pt' "$RECIPE" $((point / 4 - 1)))
      if [ -f "$network" ]; then
        measured "recipe/$point" "$network"
      else
        echo "Not here: $network"
      fi
    done
  fi
  all_done
fi

# searched NETWORK/POINT CHECKPOINT: the network searched among the lists of each of the two groups.
searched() {
  local group among at
  for group in tournament learned; do
    asked && return
    among=$LISTS
    [ "$group" = tournament ] || among=$learned
    at=$OUT/$1/search-$group
    if [ ! -f "$at.json" ]; then
      echo "$(date +%H:%M) searching $1, $group"
      mkdir -p "$(dirname "$at")"
      # shellcheck disable=SC2086 # a trial's options, one word each
      if ! YGO_EXTRA_DECKS=$among "${python[@]}" tools/network_search.py play "$at.json.part" \
        --checkpoint "$2" --opponent "$OTHER" --lists "$among" --games "$SEARCH_GAMES" \
        --seed "$SUITE_SEED" --screen --threads "$THREADS" --device "$DEVICE" \
        --records "$at.records.jsonl" $SEARCH_TRIAL > "$at.log" 2>&1 < /dev/null; then
        echo "The search of $at.json failed:" >&2
        tail -n 20 "$at.log" >&2
        exit 1
      fi
      mv "$at.json.part" "$at.json"
    fi
    "${python[@]}" tools/network_search.py report "$at.json" > "$at.txt"
    echo "$(date +%H:%M) $at.txt"
  done
}

if [[ " $PARTS " == *" search "* ]] && ! asked; then
  learned=$OUT/learned
  if [ ! -d "$learned" ]; then
    mkdir -p "$learned.part"
    "${python[@]}" -c 'import json, shutil, sys
for name in json.load(open(sys.argv[1]))["learned"]:
    shutil.copy(f"{sys.argv[2]}/{name}.ydk", sys.argv[3])' "$split" "$NEW" "$learned.part"
    mv "$learned.part" "$learned"
  fi
  [ "$SEARCH_START" != 1 ] || searched taken/0 "$start"
  for arm in $ARMS; do
    network=$(checkpoint "$RUNS/$arm$seen" "$LAST")
    if [ -f "$network" ]; then
      searched "$arm$seen/$LAST" "$network"
    else
      echo "Not made yet: $network"
    fi
  done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/wider_pool.py report "$OUT" --apart recipe=recipe/16000 | tee "$OUT/report.txt"
fi
