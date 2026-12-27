#!/usr/bin/env bash
# Whether a network taught by champions keeps their better play, or their wins alone
# (experiments/2026-12-25-what-a-student-keeps.md). Run from the repository root, a part a job of
# the queue. PARTS names what is made, in its order:
#
# run. The student: the network of every list (TAKEN after TAKEN_LAST updates) gone on from for LAST
# updates of its learner by experiments/commands/from-nothing.sh, a ring of OF runs, taught and
# nothing else (`train --policy-loss-weight 0`, no entropy bonus). In every duel one of the lists of
# TAUGHT, all alike, against the others as its champion met them (tools/taught_by_champions.py
# duels). At each decision of a seat with a list of TAUGHT it is held to that list's champion
# (CHAMPIONS/LIST/CHAMPION after CHAMPION_LAST updates), at every other to the network it began from.
#
# measure. The student at POINTS on each champion's own suite, the recipe's network at 32,000 updates
# (THIRD) in the other seat, AT_ONCE at a time, into OUT/LIST/student/POINT/recipe-32000.json.
#
# search. What the search finds in the student at SEARCHED with each list, on the champions' own
# deals (tools/network_search.py, a game a list), into OUT/LIST/student/SEARCHED/search.json.
#
# ask. At every decision of the first network's search with each list, what the student and the
# champion would play (tools/every_answer.py mistakes), into OUT/LIST/taken/asked.json.
#
# report. tools/taught_by_champions.py report, into OUT/report.txt and OUT/report.json.
#
# The measures and the searches of the first network and of the champions are those made before
# (CHAMPIONS_OUT/LIST/{taken,CHAMPION}/16000), copied into OUT. A search's duels play again only with
# the library they were played with: where the one those were made with is no longer the checkout's,
# SEARCH_LIBRARY names it, and the student is searched and asked with it too. Asked to stop
# (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from there when started
# again.
#
#   bash experiments/commands/taught-by-champions.sh
set -euo pipefail
PARTS=${PARTS:-run measure search ask report}
TAUGHT=${TAUGHT:-tl-25772 tl-00151}
CHAMPIONS=${CHAMPIONS:-runs/gen-3/champion-from-nothing}
CHAMPIONS_OUT=${CHAMPIONS_OUT:-analysis/gen-3/champion-from-nothing}
CHAMPION=${CHAMPION:-nothing-2016}
CHAMPION_LAST=${CHAMPION_LAST:-16000}
RUNS=${RUNS:-runs/gen-3/taught-by-champions}
OUT=${OUT:-analysis/gen-3/taught-by-champions}
LOGS=${LOGS:-$OUT/logs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
TAKEN=${TAKEN:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016}
TAKEN_LAST=${TAKEN_LAST:-16000}
THIRD=${THIRD:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
NETWORK=${NETWORK:---card-rows cards --member-values levels --effect-index kinds --seat-view kept}
SEED=${SEED:-2016}
OF=${OF:-4}
LAST=${LAST:-512}
POINTS=${POINTS:-32 128 512}
# The runs' checkpoints kept: every 16 updates of the learner, so that its past selves, every 2,000
# from the network it goes on from, would be among them (a ring refuses to begin otherwise).
STEP=${STEP:-$((16 / OF))}
SEARCHED=${SEARCHED:-$LAST}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
SUITE_SEED=${SUITE_SEED:-2012}
AT_ONCE=${AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-28}
# A trial's: what makes a search a small one, as "--games 2 --most 3".
SEARCH_TRIAL=${SEARCH_TRIAL:-}
SEARCH_LIBRARY=${SEARCH_LIBRARY:-}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
searching=("${python[@]}")
if [ -n "$SEARCH_LIBRARY" ]; then
  if [ ! -f "$SEARCH_LIBRARY" ]; then
    echo "Missing $SEARCH_LIBRARY" >&2
    exit 1
  fi
  searching=(env YGO_ENV_LIBRARY="$(realpath "$SEARCH_LIBRARY")" "${python[@]}")
fi
here=$(dirname "${BASH_SOURCE[0]}")
for part in $PARTS; do
  case $part in
    run | measure | search | ask | report) ;;
    *)
      echo "A part is run, measure, search, ask or report, not $part" >&2
      exit 1
      ;;
  esac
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
# TAKEN's and the champions' are rings of four, whatever OF is here.
four() {
  OF=4 checkpoint "$@"
}

start=$(four "$TAKEN" "$TAKEN_LAST")
declare -A champions=()
for list in $TAUGHT; do
  champions[$list]=$(four "$CHAMPIONS/$list/$CHAMPION" "$CHAMPION_LAST")
  for file in "$LISTS/$list.ydk" "${champions[$list]}" "$CHAMPIONS/$list/weights.json"; do
    if [ ! -f "$file" ]; then
      echo "Missing $file" >&2
      exit 1
    fi
  done
done
for file in "$start" "$THIRD"; do
  if [ ! -f "$file" ]; then
    echo "Missing $file" >&2
    exit 1
  fi
done

if [[ " $PARTS " == *" run "* ]] && ! asked; then
  if [ ! -f "$RUNS/teachers.json" ]; then
    teachers=() weights=()
    for list in $TAUGHT; do
      teachers+=("$list=${champions[$list]}")
      weights+=("$CHAMPIONS/$list/weights.json")
    done
    "${python[@]}" tools/taught_by_champions.py duels "${teachers[@]}" --weights "${weights[@]}" \
      --into "$RUNS"
  fi
  every=$(find "$LISTS" -maxdepth 1 -name '*.ydk' -printf '%f\n' | sort | sed 's/\.ydk$//' \
    | paste -sd,)
  echo "$(date +%H:%M) taught by the champions of $TAUGHT, begun from $start"
  env PARTS=run SEED="$SEED" LAST="$LAST" POINTS="$LAST" START="$start" STEP="$STEP" \
    WEIGHTS="$RUNS/weights.json" RUN="$RUNS/student" OUT="$OUT/student" LOGS="$OUT/logs" \
    NETWORK="$NETWORK --entropy-coefficient 0 --policy-loss-weight 0 --distill-reference $start \
--distill-weight 1 --distill-decks $every --distill-teachers $RUNS/teachers.json" \
    LISTS="$LISTS" UNSEEN= OF="$OF" THREADS="$THREADS" WORKERS="$WORKERS" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing.sh"
fi

export YGO_EXTRA_DECKS=$LISTS
for list in $TAUGHT; do
  for name in taken "$CHAMPION"; do
    into=$OUT/$list/taken
    [ "$name" = taken ] || into=$OUT/$list/champion
    mkdir -p "$into"
    # The search's records are what its positions are played again from.
    for file in search.json search.records.jsonl recipe-32000.json; do
      if [ -f "$CHAMPIONS_OUT/$list/$name/16000/$file" ] && [ ! -f "$into/$file" ]; then
        cp "$CHAMPIONS_OUT/$list/$name/16000/$file" "$into/$file"
      fi
    done
  done
  [ -f "$OUT/$list/suite.json" ] || cp "$CHAMPIONS_OUT/$list/suite.json" "$OUT/$list/suite.json"
done

playing() {
  mkdir -p "$(dirname "$1")"
  "${python[@]}" -m ygo_training evaluate-suite "$3" --opponent-checkpoint "$THIRD" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --seed "$SUITE_SEED" --suite "$2" --output "$1.json.part" > /dev/null
  if grep -q '"error_type"' "$1.json.part"; then
    echo "A case of $1 failed: $1.json.part" >&2
    return 1
  fi
  mv "$1.json.part" "$1.json"
  echo "$(date +%H:%M) $1"
}
if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  for list in $TAUGHT; do
    for point in $POINTS; do
      network=$(checkpoint "$RUNS/student" "$point")
      file=$OUT/$list/student/$point/recipe-32000
      if [ ! -f "$network" ]; then
        echo "$point updates are not made yet"
      elif [ ! -f "$file.json" ]; then
        at_once "$list-$point" playing "$file" "$OUT/$list/suite.json" "$network"
      fi
    done
  done
  all_done
fi

student=$(checkpoint "$RUNS/student" "$SEARCHED")
if [[ " $PARTS " == *" search "* ]]; then
  for list in $TAUGHT; do
    at=$OUT/$list/student/$SEARCHED/search
    if asked || [ -f "$at.json" ]; then
      continue
    fi
    mkdir -p "$(dirname "$at")"
    echo "$(date +%H:%M) searching $list, played by the student at $SEARCHED"
    # shellcheck disable=SC2086 # a trial's options, one word each
    if ! "${searching[@]}" tools/network_search.py play "$at.json.part" --checkpoint "$student" \
      --opponent "$THIRD" --suite "$OUT/$list/suite.json" --seed "$SUITE_SEED" --screen \
      --threads "$THREADS" --device "$DEVICE" --records "$at.records.jsonl" \
      $SEARCH_TRIAL > "$at.log" 2>&1 < /dev/null; then
      echo "The search of $at.json failed:" >&2
      tail -n 20 "$at.log" >&2
      exit 1
    fi
    mv "$at.json.part" "$at.json"
    "${python[@]}" tools/network_search.py report "$at.json" > "$at.txt"
    echo "$(date +%H:%M) $at.txt"
  done
fi

if [[ " $PARTS " == *" ask "* ]] && ! asked; then
  for list in $TAUGHT; do
    at=$OUT/$list/taken
    [ ! -f "$at/asked.json" ] || continue
    "${searching[@]}" tools/every_answer.py mistakes "$at/search.json" "student=$student" \
      "champion=${champions[$list]}" --start "$start" --to "$at/asked.json.part" \
      --device "$DEVICE" > "$at/asked.log" 2>&1 < /dev/null \
      || { tail -n 20 "$at/asked.log" >&2 && exit 1; }
    mv "$at/asked.json.part" "$at/asked.json"
    echo "$(date +%H:%M) $at/asked.json"
  done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/taught_by_champions.py report "$OUT" --point "$SEARCHED" \
    --output "$OUT/report.json" | tee "$OUT/report.txt"
fi
