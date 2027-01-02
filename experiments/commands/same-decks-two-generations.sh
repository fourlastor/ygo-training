#!/usr/bin/env bash
# Is gen 3's recipe a step in quality over gen 2's, where both are at home with the same few decks?
# (experiments/2027-01-02-the-same-decks-by-two-generations.md). Run from the repository root, a job of
# the queue. PARTS names what is made, in its order; what is there already is not made again.
#
# many. The two generations' networks of many decks, PREVIEW in one seat and gen 2's STUDENT in the other:
# on the tournament lists, on the lists neither trained on and on gen 2's own pairings, into OUT/many;
# and the student's wasted plays over the 600 deals of gen 3's counts, into OUT/many/waste.
#
# run. Gen 3's recipe from nothing on DECKS alone, any two of them in a duel, itself and its past selves
# in the other seat: LAST updates, then TIDY more with the correction for waste, as the third preview was
# made.
#
# measure. The run at POINTS and at its end (`tidy`) with each of DECKS against each, GAMES a pairing over
# SEEDS: every deck opposite played by gen 2's own champion of it, and then by STUDENT; beside them gen
# 2's champions, each with its deck, against STUDENT on the same deals. Into OUT/decks.
#
# waste. The wasted plays of the run's end and of gen 2's champions, each of DECKS against all of them,
# STUDENT opposite, the same deals for both, into OUT/decks/waste.
#
# search. With each of SEARCHED's decks, what the search by the agreed screen finds in the run's end and in
# gen 2's champion on the same deals, STUDENT opposite, into OUT/decks/search. What each plays at the
# other's large mistakes is asked afterwards, of the duels' records: a seat shown all a player can tell
# places its own cards, and its games do not play again in a pilot's seat (tools/every_answer.py).
#
#   PARTS="run measure waste search" bash experiments/commands/same-decks-two-generations.sh
set -euo pipefail
PARTS=${PARTS:-run measure waste search}
DECKS=${DECKS:-blackwing gladiator machina quickdraw-plant six-samurai}
SEARCHED=${SEARCHED:-quickdraw-plant blackwing}
LAST=${LAST:-4000}
TIDY=${TIDY:-1000}
POINTS=${POINTS:-4000 2000 1000 500}
SEED=${SEED:-2016}
PREVIEW=${PREVIEW:-runs/gen-3/tidy-lists-16000/muon+reading+full+tidy-0.03/seed-2016/r3/checkpoints/model-04249.pt}
STUDENT=${STUDENT:-runs/gen2-students-512/37m/student-mean/8192.pt}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
RUNS=${RUNS:-runs/gen-3/two-generations}
OUT=${OUT:-analysis/gen-3/two-generations}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
UNSEEN=${UNSEEN:-$HOME/ygo-training/tournament-lists-2011-unseen}
SUITES=${SUITES:-analysis/gen-3/from-nothing/suites}
WASTE_LISTS=${WASTE_LISTS:-tl-00156 tl-00151 tl-00003 tl-00002 tl-00118 tl-00270 tl-18138 tl-00154 tl-00009 tl-00103}
GAMES=${GAMES:-200}
SEEDS=${SEEDS:-2012 2013}
OF=${OF:-4}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
MEASURE_THREADS=${MEASURE_THREADS:-16}
SEARCH_THREADS=${SEARCH_THREADS:-20}
SEARCH_GAMES=${SEARCH_GAMES:-100}
SEARCH_TRIAL=${SEARCH_TRIAL:-}
WASTE_GAMES=${WASTE_GAMES:-600}
WASTE_AT_ONCE=${WASTE_AT_ONCE:-15}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
at=$OUT/decks
design=muon+reading+full

asked() { [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; }
champion() { printf '%s/%s-clusters-mean/960.pt' "$CHAMPIONS" "$1"; }
# made RUN UPDATES: a run's checkpoint after so many.
made() {
  local learner=$1/seed-$SEED origin
  ((OF == 1)) || learner=$learner/r$((OF - 1))
  [ -f "$learner/run.json" ] || return 0
  origin=$("${python[@]}" -c 'import json, sys
print(json.load(open(sys.argv[1]))["schedule_origin"])' "$learner/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + $2 / OF - 1))
}

needed=("$STUDENT")
[[ " $PARTS " != *" many "* ]] || needed+=("$PREVIEW")
if [[ " $PARTS " == *" measure "* || " $PARTS " == *" waste "* || " $PARTS " == *" search "* ]]; then
  for deck in $DECKS; do needed+=("$(champion "$deck")"); done
fi
for path in "${needed[@]}"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
mkdir -p "$at" "$OUT/many"

# played FILE SUITE SEED CHECKPOINT OPTION...: a suite against STUDENT, unless it is there or a stop is
# asked for.
played() {
  local file=$1 suite=$2 seed=$3 network=$4
  shift 4
  [ ! -f "$file.json" ] || return 0
  ! asked || return 0
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$STUDENT" "$@" \
    --together --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots 64 --seed "$seed" --suite "$suite" --output "$file.json.part" > /dev/null
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file.json"
}

# wasted FOLDER CHECKPOINT GAMES PARTS OPTION...: the count of wasted plays, its parts at once.
wasted() {
  local folder=$1 network=$2 games=$3 parts=$4 part
  shift 4
  mkdir -p "$folder"
  for ((part = 0; part < parts; part++)); do
    [ ! -f "$folder/part-$part.done" ] || continue
    ! asked || break
    (OMP_NUM_THREADS=1 "${python[@]}" tools/wasted_plays.py play "$network" "$@" --games "$games" \
      --seed 2000 --part "$part" --of "$parts" --held --worlds 8 --out "$folder/part-$part.jsonl" \
      > "$folder/part-$part.log" 2>&1 && touch "$folder/part-$part.done") &
  done
}

# counted FOLDER PARTS: waits for the counts under way, and fails where a part of FOLDER did.
counted() {
  wait
  if ! asked && [ "$(find "$1" -name 'part-*.done' | wc -l)" -lt "$2" ]; then
    echo "A part of $1 failed" >&2
    find "$1" -name 'part-*.log' -exec tail -n 2 {} + >&2
    return 1
  fi
  echo "$(date +%H:%M) $1"
}

if [[ " $PARTS " == *" many "* ]]; then
  for seed in $SEEDS; do
    YGO_EXTRA_DECKS=$LISTS played "$OUT/many/lists-$seed" "$SUITES/lists.json" "$seed" "$PREVIEW"
    YGO_EXTRA_DECKS=$LISTS:$UNSEEN played "$OUT/many/unseen-$seed" "$SUITES/unseen.json" "$seed" "$PREVIEW"
    played "$OUT/many/pairings-$seed" "$SUITES/pairings.json" "$seed" "$PREVIEW"
  done
  # shellcheck disable=SC2086
  YGO_EXTRA_DECKS=$LISTS wasted "$OUT/many/waste" "$STUDENT" "$WASTE_GAMES" "$WASTE_AT_ONCE" --decks $WASTE_LISTS
  counted "$OUT/many/waste" "$WASTE_AT_ONCE"
fi

if [[ " $PARTS " == *" run "* ]] && ! asked; then
  learn() {
    env CHANGES="$1" PARTS=run SEED="$SEED" START="$2" LAST="$3" POINTS="$3" RUNS="$RUNS" OUT="$at/runs" \
      LISTS="$LISTS" LEARNERS="${DECKS// /,}" WEIGHTS= HELD= UNSEEN= OF="$OF" WORKERS="$WORKERS" \
      DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing-changes.sh"
  }
  learn "$design" "" "$LAST"
  if ! asked && ((TIDY)); then
    learn "$design+tidy-0.03" "$(made "$RUNS/$design" "$LAST")" "$TIDY"
  fi
fi

end=$(made "$RUNS/$design+tidy-0.03" "$TIDY")
if [[ " $PARTS " == *" measure "* || " $PARTS " == *" search "* ]]; then
  # Every ordered pairing of the decks, those of one deck apart too, and gen 2's champions as opponents.
  "${python[@]}" - "$at" "$GAMES" "$CHAMPIONS" $DECKS <<'PY'
import json, sys
from pathlib import Path

at, games, champions, decks = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]


def write(name: str, learners: list[str]) -> None:
    cases = [
        {
            "name": f"{deck}-vs-{other}",
            "learner": deck,
            "opponent": other,
            "opponent_policy": "checkpoint",
            "games": games,
            "seed_index": decks.index(deck) * len(decks) + place,
        }
        for deck in learners
        for place, other in enumerate(decks)
    ]
    suite = {"name": f"two-generations-{name}", "primary": cases[0]["name"], "cases": cases}
    (at / f"suite-{name}.json").write_text(json.dumps(suite, indent=1))


write("all", decks)
for deck in decks:
    write(deck, [deck])
    # The same deck against all of them in one case, as a search takes it.
    case = {"name": f"{deck}-vs-all", "learner": deck, "opponent": ",".join(decks)}
    case |= {"opponent_policy": "checkpoint", "games": games * len(decks), "seed_index": 0}
    suite = {"name": f"two-generations-search-{deck}", "primary": case["name"], "cases": [case]}
    (at / f"suite-search-{deck}.json").write_text(json.dumps(suite, indent=1))
sit = [{"checkpoint": str(champions / f"{deck}-clusters-mean/960.pt"), "plays": [deck]} for deck in decks]
(at / "champions.json").write_text(json.dumps(sit, indent=1))
PY
fi
if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  for seed in $SEEDS; do
    for point in tidy $POINTS; do
      network=$end
      [ "$point" = tidy ] || network=$(made "$RUNS/$design" "$point")
      [ -f "$network" ] || continue
      played "$at/$point-champions-$seed" "$at/suite-all.json" "$seed" "$network" \
        --opponent-champions "$at/champions.json"
      played "$at/$point-student-$seed" "$at/suite-all.json" "$seed" "$network"
    done
    for deck in $DECKS; do
      played "$at/gen-2-$deck-student-$seed" "$at/suite-$deck.json" "$seed" "$(champion "$deck")"
    done
  done
fi

if [[ " $PARTS " == *" waste "* ]] && ! asked; then
  few=($DECKS)
  parts=$((WASTE_AT_ONCE / ${#few[@]})) each=$((WASTE_GAMES / ${#few[@]}))
  ((parts)) || parts=1
  for of in gen-2 gen-3; do
    for deck in "${few[@]}"; do
      network=$end
      [ "$of" = gen-3 ] || network=$(champion "$deck")
      # shellcheck disable=SC2086
      wasted "$at/waste/$of/$deck" "$network" "$each" "$parts" --decks "$deck" --against $DECKS --other "$STUDENT"
    done
    counted "$at/waste/$of" $((parts * ${#few[@]}))
  done
fi

if [[ " $PARTS " == *" search "* ]] && ! asked; then
  mkdir -p "$at/search"
  for deck in $SEARCHED; do
    for one in "gen-3=$end" "gen-2=$(champion "$deck")"; do
      found=$at/search/$deck-${one%%=*}
      if [ ! -f "$found.json" ] && ! asked; then
        # shellcheck disable=SC2086
        "${python[@]}" tools/network_search.py play "$found.json.part" --checkpoint "${one#*=}" \
          --opponent "$STUDENT" --suite "$at/suite-search-$deck.json" --seed 2012 --screen --per-opponent "$SEARCH_GAMES" \
          --threads "$SEARCH_THREADS" --device "$DEVICE" --records "$found.records.jsonl" $SEARCH_TRIAL \
          > "$found.log" 2>&1 || { tail -n 20 "$found.log" >&2 && exit 1; }
        mv "$found.json.part" "$found.json"
        "${python[@]}" tools/network_search.py report "$found.json" > "$found.txt"
        echo "$(date +%H:%M) $found.txt"
      fi
    done
  done
fi
