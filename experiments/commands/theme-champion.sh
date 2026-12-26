#!/usr/bin/env bash
# One champion for a whole theme of the tournament lists
# (experiments/2026-12-24-theme-champion.md; docs/gen-3-candidates.md, 31): by the recipe of the
# network that learns every list (TAKEN, the arm `taken` of experiments/commands/from-nothing-arms.sh)
# and begun from it, with every list of the theme in its seat. Run from the repository root, a part
# a job of the queue. PARTS names what is made, in its order, for each theme of THEMES, NAME=LIST,
# the lists of LIST's kind (KINDS, from tools/deck_clusters.py kinds):
#
# run. For each seed of SEEDS a champion of the theme, to LAST updates of its learner:
# experiments/commands/from-nothing.sh, a ring of OF runs. In one seat of every duel a list of the
# theme, each alike, and in the other one of LISTS, each kind by the square root of its lists and
# the lists of a kind alike (RUNS/THEME/weights.json). With BEGIN=taken it begins from TAKEN's
# network after TAKEN_LAST updates (RUNS/THEME/continued-SEED, its points counted from there), or
# from the checkpoint START_AT where one is named, TAKEN's made to read more; with BEGIN=nothing
# from nothing (nothing-SEED). A checkpoint every 500 updates of the learner. One that
# has made its updates goes on from there to a larger LAST.
#
# measure. Each network at its first choice playing the theme's lists of the suite
# (tools/theme_champion_report.py suite: COUNT of them, LIST the last, and those of UNSEEN that no
# network trained on, where there are enough), GAMES games against each of LISTS, on the same deals
# for all (SUITE_SEED), into OUT/THEME/NETWORK/POINT/recipe-32000.json, AT_ONCE at a time, the
# recipe's network at 32,000 updates (THIRD) in the other seat: the champions at POINTS, those made;
# TAKEN's at TAKEN_LAST (taken); and the champions of LIST alone continued from it as long as
# ONE_LIST (one-list-SEED), those of ONE_LIST_SEEDS that are there, in CHAMPIONS or brought from
# another machine (BROUGHT, LIST-continued-SEED-ONE_LIST.pt). Beside them how each champion's
# duels went as it was trained (training.json).
#
# search. What the search finds with LIST in the champions at each point of SEARCHED, and in TAKEN's
# network: tools/network_search.py by the screen agreed on 2026-12-14, a game a list, THIRD in the
# other seat, the deals of the champions of one list
# (experiments/commands/champion-from-nothing.sh), into search.json and search.txt. A search made
# there cannot stand for one made here: with other pilots placing the cards its duels do not play
# again.
#
# again. The champions' searches made once more on other deals, those of the seed AGAIN, into
# search-AGAIN.json and its txt: only where PARTS names it.
#
# ask. At every decision of TAKEN's search with LIST, what the champions would play at the points of
# ASKED_AT and those of LIST alone (tools/every_answer.py mistakes), into
# OUT/THEME/taken/TAKEN_LAST/asked.json.
#
# report. tools/theme_champion_report.py over what is measured of every theme in OUT, the readings
# fixed before the runs, into OUT/report.txt and OUT/report.json; beside them the searches of the
# champions of one list (CHAMPIONS_OUT).
#
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from
# there when started again.
#
#   THEMES=blackwings=tl-00156 bash experiments/commands/theme-champion.sh
set -euo pipefail
PARTS=${PARTS:-run measure search ask report}
THEMES=${THEMES:?THEMES names the themes, each NAME=LIST}
SEEDS=${SEEDS:-2016}
BEGIN=${BEGIN:-taken}
RUNS=${RUNS:-runs/gen-3/theme-champion}
OUT=${OUT:-analysis/gen-3/theme-champion}
LOGS=${LOGS:-$OUT/logs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
UNSEEN=${UNSEEN-$HOME/ygo-training/tournament-lists-2011-unseen}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
NETWORK=${NETWORK:---card-rows cards --member-values levels --effect-index kinds --seat-view kept --entropy-coefficient 0.03}
OF=${OF:-4}
LAST=${LAST:-4000}
POINTS=${POINTS:-500 1000 2000 4000}
TAKEN=${TAKEN:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016}
TAKEN_LAST=${TAKEN_LAST:-16000}
START_AT=${START_AT:-}
THIRD=${THIRD:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
# The champions of one list alone, and where they are searched.
CHAMPIONS=${CHAMPIONS:-runs/gen-3/champion-from-nothing}
CHAMPIONS_OUT=${CHAMPIONS_OUT:-analysis/gen-3/champion-from-nothing}
ONE_LIST=${ONE_LIST:-1000}
ONE_LIST_SEEDS=${ONE_LIST_SEEDS:-2016 2020}
BROUGHT=${BROUGHT:-$HOME/ygo-training/inbox/theme-champion}
SEARCHED=${SEARCHED:-$LAST}
ASKED_AT=${ASKED_AT:-1000 $LAST}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
# A search's, where a run is given more than the machine has (`train --pool-yields`).
SEARCH_THREADS=${SEARCH_THREADS:-$THREADS}
WORKERS=${WORKERS:-24}
SUITE_SEED=${SUITE_SEED:-2012}
AGAIN=${AGAIN:-7012}
COUNT=${COUNT:-24}
GAMES=${GAMES:-2}
AT_ONCE=${AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-64}
# A trial's: what makes a search a small one, as "--games 2 --most 3".
SEARCH_TRIAL=${SEARCH_TRIAL:-}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
for part in $PARTS; do
  case $part in
    run | measure | search | again | ask | report) ;;
    *)
      echo "A part is run, measure, search, again, ask or report, not $part" >&2
      exit 1
      ;;
  esac
done
case $BEGIN in
  taken) way=continued ;;
  nothing) way=nothing ;;
  *)
    echo "A champion begins from taken or from nothing (BEGIN), not $BEGIN" >&2
    exit 1
    ;;
esac
for theme in $THEMES; do
  if [[ "$theme" != ?*=?* || "${theme%%=*}" == */* || ! -f "$LISTS/${theme#*=}.ydk" ]]; then
    echo "A theme is NAME=LIST, LIST staged in $LISTS (tools/tournament_lists.py stage), not $theme" >&2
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

# champion NAME LIST SEED: a theme's champion, from where it stands to its last update.
champion() {
  local start= run=$RUNS/$1/$way-$3 weights=$RUNS/$1/weights.json at=$OUT/$1/$way-$3
  if [ "$BEGIN" = taken ]; then
    start=${START_AT:-$(checkpoint "$TAKEN" "$TAKEN_LAST")}
    if [ ! -f "$start" ]; then
      echo "Missing $start, which the champions begin from" >&2
      exit 1
    fi
  fi
  mkdir -p "$RUNS/$1"
  if [ ! -f "$weights" ]; then
    "${python[@]}" tools/deck_clusters.py cluster-weights "$KINDS" "$2" --arm roots \
      --output "$weights.part"
    mv "$weights.part" "$weights"
  fi
  echo "$(date +%H:%M) $1, the lists of $2's kind, begun from $BEGIN, seed $3"
  env PARTS=run SEED="$3" LAST="$LAST" POINTS="$LAST" START="$start" WEIGHTS="$weights" \
    NETWORK="$NETWORK" RUN="$run" OUT="$at" LOGS="$at/logs" LISTS="$LISTS" UNSEEN= OF="$OF" \
    THREADS="$THREADS" WORKERS="$WORKERS" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" \
    PYTHON="$PYTHON" bash "$here/from-nothing.sh"
}

if [[ " $PARTS " == *" run "* ]]; then
  for theme in $THEMES; do
    for seed in $SEEDS; do
      asked || champion "${theme%%=*}" "${theme#*=}" "$seed"
    done
  done
fi

failed() {
  grep -q '"error_type"' "$1"
}

declare -A missing=()
# there FILE: whether a network a measure needs is there; kept to be told at the end where not.
there() {
  [ -f "$1" ] && return 0
  missing[$1]=1
  return 1
}

# made FILE COMMAND...: FILE, written by the command to the file it is given last.
made() {
  local file=$1
  shift
  mkdir -p "$(dirname "$file")"
  [ -f "$file" ] || { "$@" "$file.part" && mv "$file.part" "$file"; }
}

# measured NAME NETWORK POINT CHECKPOINT: the network on the theme's suite, AT_ONCE at a time.
measured() {
  local file=$OUT/$1/$2/$3/recipe-32000
  if [ ! -f "$file.json" ] || failed "$file.json"; then
    at_once "$1-$2-$3" playing "$file" "$OUT/$1/suite.json" "$4"
  fi
}
playing() {
  mkdir -p "$(dirname "$1")"
  "${python[@]}" -m ygo_training evaluate-suite "$3" --opponent-checkpoint "$THIRD" --together \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --seed "$SUITE_SEED" --suite "$2" --output "$1.json.part" > /dev/null
  if failed "$1.json.part"; then
    echo "A case of $1 failed: $1.json.part" >&2
    return 1
  fi
  mv "$1.json.part" "$1.json"
  echo "$(date +%H:%M) $1"
}

# alone LIST SEED: the champion of LIST alone, continued to ONE_LIST updates, made here or brought.
alone() {
  local network
  network=$(checkpoint "$CHAMPIONS/$1/continued-$2" "$ONE_LIST")
  [ -f "$network" ] || network=$BROUGHT/$1-continued-$2-$ONE_LIST.pt
  echo "$network"
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  taken=$(checkpoint "$TAKEN" "$TAKEN_LAST")
  for theme in $THEMES; do
    name=${theme%%=*} list=${theme#*=}
    new=()
    [ -z "$UNSEEN" ] || new=(--unseen "$UNSEEN")
    # The suite and, beside it, lists.json, which the report reads: both or neither.
    [ -f "$OUT/$name/lists.json" ] || rm -f "$OUT/$name/suite.json"
    made "$OUT/$name/suite.json" "${python[@]}" tools/theme_champion_report.py suite "$list" \
      --kinds "$KINDS" --lists "$LISTS" "${new[@]}" --count "$COUNT" --games "$GAMES" --output
    export YGO_EXTRA_DECKS=$LISTS${UNSEEN:+:$UNSEEN}
    there "$THIRD" || continue
    ! there "$taken" || measured "$name" taken "$TAKEN_LAST" "$taken"
    for seed in $SEEDS; do
      for point in $POINTS; do
        network=$(checkpoint "$RUNS/$name/$way-$seed" "$point")
        if [ -f "$network" ]; then
          measured "$name" "$way-$seed" "$point" "$network"
        else
          echo "$name, $way, seed $seed: $point updates are not made yet"
        fi
      done
      if [ -f "$RUNS/$name/$way-$seed/r$((OF - 1))/metrics.jsonl" ]; then
        mkdir -p "$OUT/$name/$way-$seed"
        "${python[@]}" tools/champion_from_nothing_report.py training \
          "$RUNS/$name/$way-$seed" --output "$OUT/$name/$way-$seed/training.json"
      fi
    done
    for seed in $ONE_LIST_SEEDS; do
      network=$(alone "$list" "$seed")
      if [ -f "$network" ]; then
        measured "$name" "one-list-$seed" "$ONE_LIST" "$network"
      else
        echo "$name: no champion of $list alone, seed $seed, is here"
      fi
    done
  done
  all_done
fi

# searching NAME NETWORK POINT CHECKPOINT [SEED]: the network searched with the theme's LIST, on the
# deals of SEED where one is given, into search-SEED.json.
searching() {
  local at=$OUT/$1/$2/$3/search${5:+-$5}
  if ! there "$4" || ! there "$THIRD"; then
    return 0
  fi
  mkdir -p "$(dirname "$at")"
  if [ ! -f "$at.json" ]; then
    echo "$(date +%H:%M) searching $1, played by $2 at $3${5:+, on the deals of $5}"
    # shellcheck disable=SC2086 # a trial's options, one word each
    if ! "${python[@]}" tools/network_search.py play "$at.json.part" --checkpoint "$4" \
      --opponent "$THIRD" --suite "$OUT/$1/searched.json" --seed "${5:-$SUITE_SEED}" --screen \
      --threads "$SEARCH_THREADS" --device "$DEVICE" --records "$at.records.jsonl" \
      $SEARCH_TRIAL > "$at.log" 2>&1; then
      echo "The search of $at.json failed:" >&2
      tail -n 20 "$at.log" >&2
      return 1
    fi
    mv "$at.json.part" "$at.json"
  fi
  "${python[@]}" tools/network_search.py report "$at.json" > "$at.txt"
  echo "$(date +%H:%M) $at.txt"
}

for part in search again ask; do
  [[ " $PARTS " == *" $part "* ]] || continue
  export YGO_EXTRA_DECKS=$LISTS
  taken=$(checkpoint "$TAKEN" "$TAKEN_LAST")
  for theme in $THEMES; do
    name=${theme%%=*} list=${theme#*=}
    found=$OUT/$name/taken/$TAKEN_LAST/search.json
    if [ "$part" = search ]; then
      # The champions' own suite of the list, whose deals the search plays.
      made "$OUT/$name/searched.json" "${python[@]}" tools/deck_clusters.py suite "$KINDS" "$list" \
        --games 16 --held-games 0 --output
      for seed in $SEEDS; do
        for point in $SEARCHED; do
          asked || searching "$name" "$way-$seed" "$point" \
            "$(checkpoint "$RUNS/$name/$way-$seed" "$point")" < /dev/null
        done
      done
      asked || searching "$name" taken "$TAKEN_LAST" "$taken" < /dev/null
      continue
    fi
    if [ "$part" = again ]; then
      for seed in $SEEDS; do
        for point in $SEARCHED; do
          asked || searching "$name" "$way-$seed" "$point" \
            "$(checkpoint "$RUNS/$name/$way-$seed" "$point")" "$AGAIN" < /dev/null
        done
      done
      continue
    fi
    if [ ! -f "$found" ] || asked; then
      asked || echo "$name: the network of every list is not searched with $list yet"
      continue
    fi
    networks=()
    for seed in $SEEDS; do
      for point in $ASKED_AT; do
        network=$(checkpoint "$RUNS/$name/$way-$seed" "$point")
        [ ! -f "$network" ] || networks+=("$way-$seed-$point=$network")
      done
    done
    for seed in $ONE_LIST_SEEDS; do
      network=$(alone "$list" "$seed")
      [ ! -f "$network" ] || networks+=("one-list-$seed=$network")
    done
    at=$OUT/$name/taken/$TAKEN_LAST
    mkdir -p "$at"
    if ((${#networks[@]} == 0)) || ! there "$taken"; then
      continue
    fi
    if [ -f "$at/asked.json" ] \
      && [ "$(printf '%s\n' "${networks[@]}")" = "$(cat "$at/asked.txt")" ]; then
      continue
    fi
    "${python[@]}" tools/every_answer.py mistakes "$found" "${networks[@]}" --start "$taken" \
      --to "$at/asked.json.part" --device "$DEVICE" > "$at/asked.log" 2>&1 \
      || { tail -n 20 "$at/asked.log" >&2 && exit 1; }
    mv "$at/asked.json.part" "$at/asked.json"
    printf '%s\n' "${networks[@]}" > "$at/asked.txt"
    echo "$(date +%H:%M) $at/asked.json"
  done
done

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/theme_champion_report.py report "$OUT" --champions "$CHAMPIONS_OUT" \
    --output "$OUT/report.json" | tee "$OUT/report.txt"
fi

if ((${#missing[@]})); then
  echo "Not made, as these are not there:" >&2
  printf '  %s\n' "${!missing[@]}" >&2
  exit 1
fi
