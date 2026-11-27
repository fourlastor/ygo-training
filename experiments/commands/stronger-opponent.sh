#!/usr/bin/env bash
# Champions against a stronger opponent (experiments/2026-11-27-stronger-opponent.md):
# whether a champion trained against a stronger opponent comes out stronger. Two arms of
# champions of DECKS by the champions' recipe from the fifth round (cluster-champions.sh, the
# `clusters` arm, POINTS updates from START, the mean of its last six checkpoints, the other
# seat held at its first choice and the champion's own seat alone learned from), the
# opponents TEACHERS' decks alone, each of their clusters alike (OUT/opponents.json):
#
#   a  START held in the other seat, into RUNS/a;
#   b  STUDENT held there, into RUNS/b.
#
# Run from the repository root on a machine with a card. PARTS names what is made, in its
# order:
#
# run. Arm b's champions AT_ONCE at a time, then arm a's (an interrupted run goes on from
# its last checkpoint), and each one's mean at POINTS: b first, whose held network is the
# wider, so that what the card cannot hold shows at the start.
#
# measure. Each champion of arm a, arm b and BESIDE (arm (c) of
# experiments/2026-11-26-champion-other-seat.md, BESIDE/DECK-clusters-mean/960.pt) on its
# deck against each deck of YARDSTICK, GAMES deals a deck, half from each seat, the same
# deals for every network: played by the deck's own champion
# (CHAMPIONS/DECK-clusters-mean/960.pt, one measure a deck, OUT/suites/DECK.OPPONENT.json),
# by START and by STUDENT (one measure each, OUT/suites/DECK.json); MEASURE_AT_ONCE at a
# time, each with MEASURE_THREADS threads.
#
# report. tools/stronger_opponent_report.py, into OUT/report.txt and OUT/report.json.
#
# With STOP_FILE naming a file, the runs stop once the update they are making is made, and
# nothing more begins, while it is there; started again with it gone, all goes on from
# where it stood.
#
#   bash experiments/commands/stronger-opponent.sh
set -euo pipefail
DECKS=${DECKS:-game-0010 game-0368 game-0387 malefic game-0089 game-0344}
YARDSTICK=${YARDSTICK:-flamvell game-0482 game-0282 game-0182 game-0302 game-0373 game-0001 game-0383 game-0265 game-0267 game-0338 game-0076 game-0224 game-0192 game-0211 game-0291}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
STUDENT=${STUDENT:-runs/many-teachers-128/wide/student-mean/4096.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
TEACHERS=${TEACHERS:-data/deck-clusters/batch-seven-teachers-128.json}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
BESIDE=${BESIDE:-runs/champion-held}
RUNS=${RUNS:-runs/stronger-opponent}
OUT=${OUT:-analysis/stronger-opponent}
LOGS=${LOGS:-$OUT/logs}
PARTS=${PARTS:-run measure report}
POINTS=${POINTS:-960}
GAMES=${GAMES:-1024}
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
WORKERS=${WORKERS:-24}
MEASURE_AT_ONCE=${MEASURE_AT_ONCE:-6}
MEASURE_THREADS=${MEASURE_THREADS:-4}
MEASURE_SLOTS=${MEASURE_SLOTS:-64}
SEED=${SEED:-2012}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"
AT_ONCE_STOP=$STOP_FILE

# held ARM: the network arm ARM holds in the other seat.
held() {
  case $1 in
    a) echo "$START" ;;
    b) echo "$STUDENT" ;;
    *)
      echo "The arms are a and b, not $1" >&2
      return 1
      ;;
  esac
}

# champion WHO DECK: the champion of DECK of arm a, arm b, or beside.
champion() {
  case $1 in
    a | b) echo "$RUNS/$1/$2-clusters-mean/$POINTS.pt" ;;
    beside) echo "$BESIDE/$2-clusters-mean/960.pt" ;;
  esac
}

for path in "$START" "$STUDENT" "$TEACHERS" \
  $(for deck in $YARDSTICK; do echo "$CHAMPIONS/$deck-clusters-mean/960.pt"; done) \
  $(for deck in $DECKS; do echo "$BESIDE/$deck-clusters-mean/960.pt"; done); do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
mkdir -p "$OUT/suites" "$LOGS"
# The opponents: TEACHERS' decks alone, in their clusters; DECKS the champions made.
# shellcheck disable=SC2086
"${python[@]}" - "$CLUSTERS" "$TEACHERS" "$OUT/opponents.json" $DECKS << 'PY'
import json, sys
found = json.load(open(sys.argv[1]))
teachers = json.load(open(sys.argv[2]))["test"]
decks = sys.argv[4:]
bad = [deck for deck in decks if deck not in teachers]
if bad:
    sys.exit(f"not among the teachers' decks: {bad}")
clusters = {deck: found["clusters"][deck] for deck in teachers}
json.dump({**found, "clusters": clusters, "held": [], "test": decks}, open(sys.argv[3], "w"), indent=1)
PY
# The yardstick's deals: a case for each of its decks, its deals by its place in YARDSTICK
# (`seed_index`) whether it is measured alone or with the others.
# shellcheck disable=SC2086
"${python[@]}" - "$OUT/suites" "$GAMES" "$DECKS" $YARDSTICK << 'PY'
import json, sys
from pathlib import Path
out, games, decks, yardstick = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(), sys.argv[4:]
for deck in decks:
    cases = [
        {"name": f"{deck}-vs-{other}", "learner": deck, "opponent": other,
         "opponent_policy": "checkpoint", "games": games, "seed_index": index}
        for index, other in enumerate(yardstick)
    ]
    (out / f"{deck}.json").write_text(json.dumps({"name": deck, "primary": cases[0]["name"], "cases": cases}))
    for case in cases:
        (out / f"{deck}.{case['opponent']}.json").write_text(
            json.dumps({"name": case["name"], "primary": case["name"], "cases": [case]})
        )
PY

if [[ " $PARTS " == *" run "* ]]; then
  for arm in b a; do
    [ -z "$STOP_FILE" ] || [ ! -e "$STOP_FILE" ] || break
    env PYTHON="${PYTHON:-}" DEVICE="$DEVICE" CLUSTERS="$OUT/opponents.json" ARMS=clusters \
      AT_ONCE="$AT_ONCE" THREADS="$THREADS" POINTS="$POINTS" UPDATES="$POINTS" START="$START" \
      SEED="$SEED" RUNS="$RUNS/$arm" OUT="$OUT/$arm" LOGS="$LOGS/$arm" PARTS="run mean" \
      STOP_FILE="$STOP_FILE" HELD= TRAIN_ARGS="--self-play-held --opponent-checkpoint $(held "$arm")" \
      bash "$here/cluster-champions.sh"
  done
fi
if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
  echo "Stopped as asked: $STOP_FILE" >&2
  exit 3
fi

failed() {
  grep -q '"error_type"' "$1"
}
# playing FILE NETWORK HELD SUITE: NETWORK on SUITE's deals against HELD in the other seat.
playing() {
  local file=$1 network=$2 other=$3 suite=$4
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$other" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$MEASURE_SLOTS" --seed "$SEED" --suite "$suite" --output "$file.part" > /dev/null
  if failed "$file.part"; then
    echo "A case of $file failed: $file.part" >&2
    return 1
  fi
  mv "$file.part" "$file"
  echo "$(date +%H:%M) $file"
}
if [[ " $PARTS " == *" measure "* ]]; then
  AT_ONCE=$MEASURE_AT_ONCE
  for who in a b beside; do
    for deck in $DECKS; do
      network=$(champion "$who" "$deck")
      if [ ! -f "$network" ]; then
        echo "Missing $network: PARTS=run makes it" >&2
        exit 1
      fi
      mkdir -p "$OUT/$who/$deck"
      for other in $YARDSTICK; do
        file=$OUT/$who/$deck/champion.$other.json
        [ -f "$file" ] || at_once "$who.$deck.$other" playing "$file" "$network" \
          "$CHAMPIONS/$other-clusters-mean/960.pt" "$OUT/suites/$deck.$other.json"
      done
      file=$OUT/$who/$deck/batch-seven.json
      [ -f "$file" ] || at_once "$who.$deck.batch-seven" playing "$file" "$network" "$START" \
        "$OUT/suites/$deck.json"
      file=$OUT/$who/$deck/student.json
      [ -f "$file" ] || at_once "$who.$deck.student" playing "$file" "$network" "$STUDENT" \
        "$OUT/suites/$deck.json"
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  # shellcheck disable=SC2086
  "${python[@]}" tools/stronger_opponent_report.py "$OUT" --decks $DECKS --yardstick $YARDSTICK \
    --runs "$RUNS" --start "$START" --student "$STUDENT" --champions "$CHAMPIONS" \
    --beside "$BESIDE" --points "$POINTS" | tee "$OUT/report.txt"
fi
