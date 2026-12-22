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
# RUNS/DECK/weights.json). A checkpoint every 500 updates of the learner.
#
# continued. For each seed the same champion begun from TAKEN's network after TAKEN_LAST updates
# (RUNS/DECK/continued-SEED), for CONTINUED_LAST more, its points counted from there.
#
# measure. The deck against each of the lists, GAMES games each, every network at its first choice
# on the same deals (SUITE_SEED), into OUT/DECK/NETWORK/POINT/OPPONENT.json, AT_ONCE at a time. In
# the other seat batch seven, gen 2's student and the recipe's network at 32,000 updates (THIRD);
# THIRD alone at the points that are not in WHOLE (a continued champion's, in CONTINUED_WHOLE):
#   - the champions made, of the seeds of SEEDS, at POINTS (from nothing) and CONTINUED_POINTS;
#   - TAKEN's network at POINTS and TAKEN_POINTS;
#   - five other networks of every list at LAST and TAKEN_LAST (EVERY), for how far apart two such
#     networks lie with one deck;
# then the other seat, THIRD playing the deck and the network read playing the lists (other-seat):
# the champions at their end, TAKEN's network at LAST and TAKEN_LAST; and TAKEN's at TAKEN_LAST in
# both seats, drawing its answers as in training (itself-drawn). Beside them, how each champion's
# duels went as it was trained (training.json). A point a champion has not made is left for a
# later measure. A network made on another machine is read from BROUGHT, NAME-POINT.pt; where one
# is in neither place the part measures all else and then fails, naming it.
#
# report. tools/champion_from_nothing_report.py over what is measured, the readings fixed before
# the runs, into OUT/report.txt and OUT/report.json.
#
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from
# there when started again.
#
#   DECKS=tl-00151 bash experiments/commands/champion-from-nothing.sh
set -euo pipefail
PARTS=${PARTS:-run continued measure report}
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
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
for part in $PARTS; do
  case $part in
    run | continued | measure | report) ;;
    *)
      echo "A part is run, continued, measure or report, not $part" >&2
      exit 1
      ;;
  esac
done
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

# champion DECK WAY SEED: a champion, from nothing or continued, from where it stands to its last
# update.
champion() {
  local deck=$1 way=$2 seed=$3 last=$LAST start=
  local run=$RUNS/$deck/$way-$seed weights=$RUNS/$deck/weights.json
  if [ "$way" = continued ]; then
    last=$CONTINUED_LAST
    start=$(checkpoint "$TAKEN" "$TAKEN_LAST")
    if [ ! -f "$start" ]; then
      echo "Missing $start, which the continued champions begin from" >&2
      exit 1
    fi
  fi
  mkdir -p "$RUNS/$deck"
  if [ ! -f "$weights" ]; then
    "${python[@]}" tools/deck_clusters.py weights "$KINDS" "$deck" roots --output "$weights.part"
    mv "$weights.part" "$weights"
  fi
  echo "$(date +%H:%M) $deck, $way, seed $seed"
  env PARTS=run SEED="$seed" LAST="$last" POINTS="$last" START="$start" WEIGHTS="$weights" \
    NETWORK="$NETWORK" RUN="$run" OUT="$OUT/$deck/$way-$seed" LOGS="$OUT/$deck/$way-$seed/logs" \
    LISTS="$LISTS" UNSEEN= OF="$OF" THREADS="$THREADS" WORKERS="$WORKERS" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing.sh"
}

for part in run continued; do
  [[ " $PARTS " == *" $part "* ]] || continue
  way=nothing
  [ "$part" = run ] || way=continued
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

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  export YGO_EXTRA_DECKS=$LISTS
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  for deck in $DECKS; do
    suite=$OUT/$deck/suite.json
    mkdir -p "$OUT/$deck"
    if [ ! -f "$suite" ]; then
      "${python[@]}" tools/deck_clusters.py suite "$KINDS" "$deck" --games "$GAMES" \
        --held-games 0 --output "$suite.part"
      mv "$suite.part" "$suite"
    fi
    for seed in $SEEDS; do
      for way in nothing continued; do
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
        network=$(checkpoint "${every[$name]}" "$point")
        [ -f "$network" ] || network=$BROUGHT/$name-$point.pt
        read_at "$deck" "$name" "$point" "$network" "$WHOLE"
      done
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/champion_from_nothing_report.py report "$OUT" --kinds "$KINDS" \
    --common "$COMMON" --rare "$RARE" --output "$OUT/report.json" | tee "$OUT/report.txt"
fi

if ((${#missing[@]})); then
  echo "Not measured, as these are not there:" >&2
  printf '  %s\n' "${!missing[@]}" | sort >&2
  exit 1
fi
