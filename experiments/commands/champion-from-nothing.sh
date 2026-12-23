#!/usr/bin/env bash
# Champions from nothing on the tournament lists of 2010-11
# (experiments/2026-12-22-champion-from-nothing.md; docs/gen-3-candidates.md, 31): one deck
# alone, by the recipe of the network that learns every list, read beside that network (TAKEN,
# the arm `taken` of experiments/commands/from-nothing-arms.sh). Run from the repository root, a
# part a job of the queue. PARTS names what is made, in its order, for each deck of DECKS, a list
# of LISTS (the folder tools/tournament_lists.py stages):
#
# run. For each seed of SEEDS a champion from nothing (RUNS/DECK/nothing-SEED), to LAST updates of
# its learner: experiments/commands/from-nothing.sh, a ring of OF runs, with the changes gen 3
# takes (NETWORK, TAKEN's own options) and one change more, who meets whom. The deck is in one seat
# of every duel and one of the lists in the other: each kind of deck by the square root of its
# lists, the lists of a kind alike (KINDS, from tools/deck_clusters.py kinds;
# RUNS/DECK/weights.json). A checkpoint every 500 updates of the learner. One that has made its
# updates goes on from there to a larger LAST.
#
# full. For each seed the champion from nothing again with one change, what its network is shown:
# all a player can tell of the duel in place of what its seat keeps of the other player's cards
# (FULL, NETWORK's options with `--seat-view full`; RUNS/DECK/full-SEED), to LAST updates. No pilot
# sits beside such a seat, which draws its cards' zones
# (experiments/2026-12-23-champion-with-the-full-view.md).
#
# continued. For each seed the same champion begun from TAKEN's network after TAKEN_LAST updates
# (RUNS/DECK/continued-SEED), for CONTINUED_LAST more, its points counted from there.
#
# measure. The deck against each of the lists, GAMES games each, every network at its first choice
# on the same deals (SUITE_SEED), into OUT/DECK/NETWORK/POINT/OPPONENT.json, AT_ONCE at a time. In
# the other seat batch seven, gen 2's student and the recipe's network at 32,000 updates (THIRD);
# THIRD alone at the points that are not in WHOLE (a continued champion's, in CONTINUED_WHOLE):
#   - the champions made, of the seeds of SEEDS, at POINTS (from nothing, those of the full view
#     too) and CONTINUED_POINTS;
#   - TAKEN's network at POINTS and TAKEN_POINTS;
#   - five other networks of every list at LAST and TAKEN_LAST (EVERY), for how far apart two such
#     networks lie with one deck;
#   - THIRD itself, against the two others (recipe/FURTHER, its updates): the network of every list
#     further on than TAKEN's;
# then the other seat, THIRD playing the deck and the network read playing the lists (other-seat):
# the champions at their end, TAKEN's network at LAST and TAKEN_LAST; and TAKEN's at TAKEN_LAST in
# both seats, drawing its answers as in training (itself-drawn). Beside them, how each champion's
# duels went as it was trained (training.json). A point a champion has not made is left for a
# later measure. A network made on another machine is read from BROUGHT, NAME-POINT.pt; where one
# is in neither place the part measures all else and then fails, naming it.
#
# search. What the search finds in a champion (the record's reading 8, told without a mark): the
# champions from nothing of SEEDS at each point of SEARCHED (LAST alone where it is not given), those
# of the full view where they are made too, and TAKEN's network at each of SEARCHED_TAKEN, one after
# the other, each searched with the deck (tools/network_search.py, by the screen agreed on
# 2026-12-14) on the measure's own deals, a game a list, THIRD in the other seat, into
# OUT/DECK/NETWORK/POINT/search.json and search.txt. After the measure, which its games at the
# first choice are held to. A champion not made yet is left for a later search.
#
# ask. Whose mistakes those are: at every decision of each of these searches, what the others would
# play (tools/every_answer.py mistakes), into asked.json beside it, AT_ONCE searches at a time: every
# champion made of the deck, from nothing at each point of ASKED_AT it has come to (nothing-SEED at
# the first of them, nothing-SEED-POINT further on) and continued at its end, TAKEN's network at
# TAKEN_LAST and the five other networks of every list there. Asked again where there are more of
# them to ask. A champion of the full view is asked at no other's decisions nor the others at its: a
# decision is shown as one seat is shown it.
#
# report. tools/champion_from_nothing_report.py over what is measured, the readings fixed before
# the runs and those told beside them, into OUT/report.txt and OUT/report.json; and where a champion
# of the full view is searched and the one from nothing of its seed too, tools/full_view_report.py,
# the one beside the other, into OUT/DECK/full-SEED/POINT/beside.txt and beside.json.
#
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from
# there when started again.
#
#   DECKS=tl-00151 bash experiments/commands/champion-from-nothing.sh
set -euo pipefail
PARTS=${PARTS:-run continued measure search ask report}
DECKS=${DECKS:?DECKS names the decks, each a list of LISTS}
SEEDS=${SEEDS:-2016 2020}
RUNS=${RUNS:-runs/gen-3/champion-from-nothing}
OUT=${OUT:-analysis/gen-3/champion-from-nothing}
# What the measures write; a champion's own are in its folder of OUT.
LOGS=${LOGS:-$OUT/logs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
# The decks the readings call the common one and the rare one.
COMMON=${COMMON:-tl-00151}
RARE=${RARE:-tl-25772}
NETWORK=${NETWORK:---card-rows cards --member-values levels --effect-index kinds --seat-view kept --entropy-coefficient 0.03}
FULL=${FULL:-${NETWORK/--seat-view kept/--seat-view full}}
OF=${OF:-4}
LAST=${LAST:-4000}
CONTINUED_LAST=${CONTINUED_LAST:-1000}
TAKEN=${TAKEN:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016}
TAKEN_LAST=${TAKEN_LAST:-16000}
POINTS=${POINTS:-500 1000 1500 2000 3000 4000}
CONTINUED_POINTS=${CONTINUED_POINTS:-500 1000}
TAKEN_POINTS=${TAKEN_POINTS:-8000 16000}
WHOLE=${WHOLE:-1500 4000 16000}
CONTINUED_WHOLE=${CONTINUED_WHOLE:-1000}
SEARCHED=${SEARCHED:-$LAST}
SEARCHED_TAKEN=${SEARCHED_TAKEN:-16000 4000}
ASKED_AT=${ASKED_AT:-4000 8000 16000}
# The other networks of every list, by name: seed B, and the arms that changed one thing each.
FROM_NOTHING=${FROM_NOTHING:-runs/gen-3/from-nothing}
declare -A every=(
  [seed-b]=$FROM_NOTHING/seed-2016
  [both-dials]=$FROM_NOTHING/dials/both/seed-2016
  [entropy]=$FROM_NOTHING/dials/entropy/seed-2016
  [rows]=$FROM_NOTHING/arms-entropy-0.03/rows/seed-2016
  [attention]=$FROM_NOTHING/arms-entropy-0.03/attention/seed-2016
)
EVERY=${EVERY-seed-b both-dials entropy rows attention}
FURTHER=${FURTHER-32000}
BROUGHT=${BROUGHT:-$HOME/ygo-training/inbox/champion-from-nothing}
BATCH_SEVEN=${BATCH_SEVEN:-runs/expanded-pool/batch-seven-mean/3840.pt}
STUDENT=${STUDENT:-runs/gen2-students-512/37m/student-mean/8192.pt}
THIRD=${THIRD:-$FROM_NOTHING/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
SUITE_SEED=${SUITE_SEED:-2012}
GAMES=${GAMES:-16}
AT_ONCE=${AT_ONCE:-4}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-28}
# A trial's: what makes a search a small one, as "--games 2 --most 3".
SEARCH_TRIAL=${SEARCH_TRIAL:-}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
for part in $PARTS; do
  case $part in
    run | full | continued | measure | search | ask | report) ;;
    *)
      echo "A part is run, full, continued, measure, search, ask or report, not $part" >&2
      exit 1
      ;;
  esac
done
if [[ " $PARTS " == *" full "* && "$FULL" != *"--seat-view full"* ]]; then
  echo "FULL is the network of the full view, not $FULL" >&2
  exit 1
fi
for deck in $DECKS; do
  if [ ! -f "$LISTS/$deck.ydk" ]; then
    echo "$deck is not a list staged in $LISTS (tools/tournament_lists.py stage)" >&2
    exit 1
  fi
done
# Every list is of a kind, and no other: one left out would be met by no champion.
"${python[@]}" -c 'import json, pathlib, sys
kinds = set(json.load(open(sys.argv[1]))["clusters"])
lists = {path.stem for path in pathlib.Path(sys.argv[2]).glob("tl-*.ydk")}
if kinds != lists:
    sys.exit(f"{sys.argv[1]} is not of the lists of {sys.argv[2]}: {len(kinds ^ lists)} are in one alone")' \
  "$KINDS" "$LISTS"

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

# champion DECK WAY SEED: a champion, from nothing, of the full view or continued, from where it
# stands to its last update.
champion() {
  local deck=$1 way=$2 seed=$3 last=$LAST start= network=$NETWORK
  local run=$RUNS/$deck/$way-$seed weights=$RUNS/$deck/weights.json
  if [ "$way" = continued ]; then
    last=$CONTINUED_LAST
    start=$(checkpoint "$TAKEN" "$TAKEN_LAST")
    if [ ! -f "$start" ]; then
      echo "Missing $start, which the continued champions begin from" >&2
      exit 1
    fi
  fi
  [ "$way" != full ] || network=$FULL
  mkdir -p "$RUNS/$deck"
  if [ ! -f "$weights" ]; then
    "${python[@]}" tools/deck_clusters.py weights "$KINDS" "$deck" roots --output "$weights.part"
    mv "$weights.part" "$weights"
  fi
  echo "$(date +%H:%M) $deck, $way, seed $seed"
  env PARTS=run SEED="$seed" LAST="$last" POINTS="$last" START="$start" WEIGHTS="$weights" \
    NETWORK="$network" RUN="$run" OUT="$OUT/$deck/$way-$seed" LOGS="$OUT/$deck/$way-$seed/logs" \
    LISTS="$LISTS" UNSEEN= OF="$OF" THREADS="$THREADS" WORKERS="$WORKERS" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing.sh"
}

for part in run full continued; do
  [[ " $PARTS " == *" $part "* ]] || continue
  way=$part
  [ "$part" != run ] || way=nothing
  for deck in $DECKS; do
    for seed in $SEEDS; do
      asked || champion "$deck" "$way" "$seed"
    done
  done
done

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

# played FILE SUITE NETWORK OPTION...: the network on the suite into FILE.json, AT_ONCE at a time.
played() {
  if [ ! -f "$1.json" ] || failed "$1.json"; then
    local name=${1#"$OUT"/}
    at_once "${name//\//-}" playing "$@"
  fi
}
playing() {
  local file=$1 suite=$2 network=$3
  shift 3
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" "$@" --device "$DEVICE" \
    --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" --pool-slots "$SLOTS" \
    --seed "$SUITE_SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

declare -A held=([batch-seven]=$BATCH_SEVEN [student]=$STUDENT [recipe-32000]=$THIRD)
# read_at DECK NAME POINT NETWORK WHOLE: the network playing the deck against each list, with the
# three others in the other seat at the points of WHOLE and THIRD alone at any other.
read_at() {
  local deck=$1 name=$2 point=$3 network=$4 opponents=recipe-32000 opponent
  [[ " $5 " != *" $point "* ]] || opponents="batch-seven student recipe-32000"
  there "$network" || return 0
  for opponent in $opponents; do
    if there "${held[$opponent]}"; then
      played "$OUT/$deck/$name/$point/$opponent" "$OUT/$deck/suite.json" "$network" \
        --opponent-checkpoint "${held[$opponent]}"
    fi
  done
}
# other_seat DECK NAME POINT NETWORK: THIRD playing the deck, the network playing each list.
other_seat() {
  if there "$4" && there "$THIRD"; then
    played "$OUT/$1/$2/$3/other-seat" "$OUT/$1/suite.json" "$THIRD" --opponent-checkpoint "$4"
  fi
}

# suite_of DECK: the deck's measure, against each of the lists, made where it is not there.
suite_of() {
  local suite=$OUT/$1/suite.json
  mkdir -p "$OUT/$1"
  if [ ! -f "$suite" ]; then
    "${python[@]}" tools/deck_clusters.py suite "$KINDS" "$1" --games "$GAMES" \
      --held-games 0 --output "$suite.part"
    mv "$suite.part" "$suite"
  fi
}
# every_list NAME POINT: another network of every list, made here or brought.
every_list() {
  local network
  network=$(checkpoint "${every[$1]}" "$2")
  [ -f "$network" ] || network=$BROUGHT/$1-$2.pt
  echo "$network"
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  export YGO_EXTRA_DECKS=$LISTS
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  for deck in $DECKS; do
    suite=$OUT/$deck/suite.json
    suite_of "$deck"
    for seed in $SEEDS; do
      for way in nothing full continued; do
        # A champion of the full view is another experiment's, told of only where it is begun.
        [ "$way" != full ] || [ -d "$RUNS/$deck/full-$seed" ] || continue
        points=$POINTS
        whole=$WHOLE
        last=$LAST
        if [ "$way" = continued ]; then
          points=$CONTINUED_POINTS
          whole=$CONTINUED_WHOLE
          last=$CONTINUED_LAST
        fi
        for point in $points; do
          network=$(checkpoint "$RUNS/$deck/$way-$seed" "$point")
          if [ -f "$network" ]; then
            read_at "$deck" "$way-$seed" "$point" "$network" "$whole"
            ((point != last)) || other_seat "$deck" "$way-$seed" "$point" "$network"
          else
            echo "$deck, $way, seed $seed: $point updates are not made yet"
          fi
        done
        run=$RUNS/$deck/$way-$seed
        if [ -f "$run/r$((OF - 1))/metrics.jsonl" ]; then
          mkdir -p "$OUT/$deck/$way-$seed"
          "${python[@]}" tools/champion_from_nothing_report.py training "$run" \
            --output "$OUT/$deck/$way-$seed/training.json"
        fi
      done
    done
    for point in $POINTS $TAKEN_POINTS; do
      network=$(checkpoint "$TAKEN" "$point")
      read_at "$deck" taken "$point" "$network" "$WHOLE"
      if ((point == LAST || point == TAKEN_LAST)); then
        other_seat "$deck" taken "$point" "$network"
      fi
    done
    network=$(checkpoint "$TAKEN" "$TAKEN_LAST")
    if there "$network"; then
      played "$OUT/$deck/taken/$TAKEN_LAST/itself-drawn" "$suite" "$network" \
        --opponent-checkpoint "$network" --temperature 1 --opponent-temperature 1
    fi
    for name in $EVERY; do
      for point in $LAST $TAKEN_LAST; do
        read_at "$deck" "$name" "$point" "$(every_list "$name" "$point")" "$WHOLE"
      done
    done
    for opponent in batch-seven student; do
      if [ -n "$FURTHER" ] && there "$THIRD" && there "${held[$opponent]}"; then
        played "$OUT/$deck/recipe/$FURTHER/$opponent" "$suite" "$THIRD" \
          --opponent-checkpoint "${held[$opponent]}"
      fi
    done
  done
  all_done
fi

# searches DECK: each network searched with the deck, a line a network: NAME POINT CHECKPOINT.
searches() {
  local seed point network
  for seed in $SEEDS; do
    for point in $SEARCHED; do
      echo "nothing-$seed $point $(checkpoint "$RUNS/$1/nothing-$seed" "$point")"
      network=$(checkpoint "$RUNS/$1/full-$seed" "$point")
      [ ! -f "$network" ] || echo "full-$seed $point $network"
    done
  done
  for point in $SEARCHED_TAKEN; do
    echo "taken $point $(checkpoint "$TAKEN" "$point")"
  done
}
# searched DECK NAME POINT NETWORK: the network searched with the deck, THIRD in the other seat.
searched() {
  local at=$OUT/$1/$2/$3/search measured=$OUT/$1/$2/$3/recipe-32000.json beside=()
  if [[ "$2" = nothing-* && ! -f "$4" ]]; then
    echo "$1, $2: $3 updates are not made yet"
    return 0
  fi
  if ! there "$4" || ! there "$THIRD"; then
    return 0
  fi
  mkdir -p "$(dirname "$at")"
  if [ ! -f "$at.json" ]; then
    echo "$(date +%H:%M) searching $1, played by $2 at $3"
    # shellcheck disable=SC2086 # a trial's options, one word each
    if ! "${python[@]}" tools/network_search.py play "$at.json.part" --checkpoint "$4" \
      --opponent "$THIRD" --suite "$OUT/$1/suite.json" --seed "$SUITE_SEED" --screen \
      --threads "$THREADS" --device "$DEVICE" --records "$at.records.jsonl" \
      $SEARCH_TRIAL > "$at.log" 2>&1; then
      echo "The search of $at.json failed:" >&2
      tail -n 20 "$at.log" >&2
      return 1
    fi
    mv "$at.json.part" "$at.json"
  fi
  [ ! -f "$measured" ] || beside=(--measured "$measured")
  "${python[@]}" tools/network_search.py report "$at.json" "${beside[@]}" > "$at.txt"
  echo "$(date +%H:%M) $at.txt"
}
# whose DECK NAME POINT NETWORK: at the decisions of the network's search, the others' answers.
whose() {
  local at=$OUT/$1/$2/$3 networks=() seed point name network
  [ -f "$at/search.json" ] || return 0
  for seed in $SEEDS; do
    for point in $ASKED_AT; do
      network=$(checkpoint "$RUNS/$1/nothing-$seed" "$point")
      name=nothing-$seed
      [ "$point" = "${ASKED_AT%% *}" ] || name+=-$point
      [ ! -f "$network" ] || networks+=("$name=$network")
    done
  done
  for seed in $SEEDS; do
    network=$(checkpoint "$RUNS/$1/continued-$seed" "$CONTINUED_LAST")
    [ ! -f "$network" ] || networks+=("continued-$seed=$network")
  done
  network=$(checkpoint "$TAKEN" "$TAKEN_LAST")
  ! there "$network" || networks+=("taken=$network")
  for name in $EVERY; do
    network=$(every_list "$name" "$TAKEN_LAST")
    ! there "$network" || networks+=("$name=$network")
  done
  # The network searched is the start, asked whether each position is its search's.
  local others=() one
  for one in "${networks[@]}"; do
    [ "${one#*=}" = "$4" ] || others+=("$one")
  done
  if [ -f "$at/asked.json" ] && [ "$at/asked.json" -nt "$at/search.json" ] \
    && [ "$(printf '%s\n' "${others[@]}")" = "$(cat "$at/asked.txt")" ]; then
    return 0
  fi
  at_once "$1-$2-$3-asked" asking "$at" "$4" "${others[@]}"
}
# asking FOLDER NETWORK OTHER...: the others asked at the decisions of the network's search there.
asking() {
  local at=$1 start=$2
  shift 2
  # Said to fail by itself: one at a time, nothing else stops it (at_once).
  "${python[@]}" tools/every_answer.py mistakes "$at/search.json" "$@" --start "$start" \
    --to "$at/asked.json.part" --device "$DEVICE" || return 1
  mv "$at/asked.json.part" "$at/asked.json"
  printf '%s\n' "$@" > "$at/asked.txt"
  echo "$(date +%H:%M) $at/asked.json"
}
for part in search ask; do
  [[ " $PARTS " == *" $part "* ]] || continue
  export YGO_EXTRA_DECKS=$LISTS
  if [ "$part" = ask ]; then
    AT_ONCE_STOP=$STOP_FILE
    # shellcheck source=experiments/commands/at-once.sh
    source "$here/at-once.sh"
  fi
  for deck in $DECKS; do
    suite_of "$deck"
    while read -r name point network; do
      asked && break
      if [ "$part" = search ]; then
        searched "$deck" "$name" "$point" "$network" < /dev/null
      elif [[ "$name" != full-* ]]; then
        whose "$deck" "$name" "$point" "$network" < /dev/null
      fi
    done < <(searches "$deck")
  done
  [ "$part" = search ] || all_done
done

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/champion_from_nothing_report.py report "$OUT" --kinds "$KINDS" \
    --common "$COMMON" --rare "$RARE" --output "$OUT/report.json" | tee "$OUT/report.txt"
  # A champion of the full view beside the one from nothing of its seed, where both are searched.
  for deck in $DECKS; do
    for found in "$OUT/$deck"/full-*/*/search.json; do
      at=${found%/search.json}
      point=${at##*/}
      seed=${at%/*}
      seed=${seed##*/full-}
      if [ -f "$found" ] && [ -f "$OUT/$deck/nothing-$seed/$point/search.json" ]; then
        "${python[@]}" tools/full_view_report.py "$OUT/$deck" --seed "$seed" --at "$point" \
          --output "$at/beside.json" | tee "$at/beside.txt"
      fi
    done
  done
fi

if ((${#missing[@]})); then
  echo "Not measured, as these are not there:" >&2
  printf '  %s\n' "${!missing[@]}" | sort >&2
  exit 1
fi
