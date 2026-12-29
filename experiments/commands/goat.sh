#!/usr/bin/env bash
# A network of the goat format, from nothing (experiments/2026-12-28-goat-from-nothing.md): twelve
# lists of four decks by the format's own rules, cards and wordings. GOAT is the folder
# tools/goat_lists.py filled: lists, and cards. Run from the repository root, a job of the queue.
#
# PARTS names what is made, in its order:
#
# run. The recipe from nothing (experiments/commands/from-nothing.sh) to LAST updates on GOAT's lists,
# into RUN. NETWORK is what is not gen 3's first recipe: Muon. As that recipe's, its network is one a
# forward pass written elsewhere reads (tools/export_checkpoint.py). With a larger LAST it goes on.
#
# measure. After each of POINTS every list against every list, 16 games a pairing: against the generic
# pilot (OUT/POINT/pilots.json) and against the network of the point before (OUT/POINT/before.json);
# and against each network BESIDE names, NAME=CHECKPOINT (OUT/POINT/NAME.json).
#
# search. After each of SEARCHED what the network search finds in GAMES games of the network against
# itself among the lists, by the agreed screen: OUT/POINT/search.json and its txt.
#
# What is there already is not made again. STOP_FILE ends the run once the update going on is made, and
# begins no measure and no search.
set -euo pipefail
PARTS=${PARTS:-run measure search}
GOAT=${GOAT:-$HOME/ygo-training/goat-2026-12-28}
SEED=${SEED:-2016}
LAST=${LAST:-8000}
POINTS=${POINTS:-500 1000 2000 4000 8000}
SEARCHED=${SEARCHED:-8000 1000 2000 4000}
GAMES=${GAMES:-576}
RUN=${RUN:-runs/gen-3/goat/first/seed-$SEED}
OUT=${OUT:-analysis/gen-3/goat/first/seed-$SEED}
SUITES=${SUITES:-analysis/gen-3/goat/suites}
NETWORK=${NETWORK:---entropy-coefficient 0.03 --optimizer muon}
SUITE_SEED=${SUITE_SEED:-2012}
MEASURE_THREADS=${MEASURE_THREADS:-16}
SEARCH_THREADS=${SEARCH_THREADS:-24}
DEVICE=${DEVICE:-cuda}
OF=${OF:-4}
STOP_FILE=${STOP_FILE:-}
BESIDE=${BESIDE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
export YGO_DUEL_RULES=goat YGO_EXTRA_CARDS=$GOAT/cards YGO_EXTRA_DECKS=$GOAT/lists

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# checkpoint POINT: the learner's after POINT updates, counted from the network it was begun from
# (START, for experiments/commands/from-nothing.sh), or from nothing.
checkpoint() {
  local learner=$RUN/r$((OF - 1)) origin=0
  [ ! -f "$learner/run.json" ] || origin=$("${python[@]}" -c \
    'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' "$learner/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + $1 / OF - 1))
}

# measured NAME POINT SUITE [OPTION...]: POINT's network on SUITE, into OUT/POINT/NAME.json.
measured() {
  local at=$OUT/$2/$1 network suite=$3
  network=$(checkpoint "$2")
  shift 3
  [ ! -f "$at.json" ] || return 0
  mkdir -p "$(dirname "$at")"
  if ! "${python[@]}" -m ygo_training evaluate-suite "$network" "$@" --together --device "$DEVICE" \
    --workers 24 --pool-threads "$MEASURE_THREADS" --pool-slots 64 --seed "$SUITE_SEED" \
    --suite "$suite" --output "$at.json.part" > "$at.log" 2>&1; then
    echo "The measure of $at.json failed:" >&2
    tail -n 20 "$at.log" >&2
    return 1
  fi
  mv "$at.json.part" "$at.json"
  echo "$(date +%H:%M) $at.json"
}

if [[ " $PARTS " == *" run "* ]]; then
  env PARTS=run SEED="$SEED" LAST="$LAST" POINTS="$POINTS" SAMPLED="$LAST" EXPLOIT_AT="$LAST" \
    NETWORK="$NETWORK" LISTS="$GOAT/lists" UNSEEN= SUITES="$SUITES" OF="$OF" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" RUN="$RUN" OUT="$OUT" LOGS="$OUT/logs" \
    bash "$here/from-nothing.sh"
fi

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  [ -f "$SUITES/itself.json" ] || "${python[@]}" tools/goat_lists.py suites "$GOAT/lists" "$SUITES"
  before=
  for point in $POINTS; do
    [ -f "$(checkpoint "$point")" ] || break
    ! asked || break
    measured pilots "$point" "$SUITES/pilots.json"
    [ -z "$before" ] ||
      measured before "$point" "$SUITES/itself.json" --opponent-checkpoint "$(checkpoint "$before")"
    before=$point
    for other in $BESIDE; do
      measured "${other%%=*}" "$point" "$SUITES/itself.json" --opponent-checkpoint "${other#*=}"
    done
  done
fi

if [[ " $PARTS " == *" search "* ]]; then
  for point in $SEARCHED; do
    ! asked || break
    network=$(checkpoint "$point")
    at=$OUT/$point/search
    [ -f "$network" ] || continue
    if [ ! -f "$at.json" ]; then
      mkdir -p "$(dirname "$at")"
      echo "$(date +%H:%M) searching $network"
      if ! "${python[@]}" tools/network_search.py play "$at.json.part" --checkpoint "$network" \
        --opponent "$network" --lists "$GOAT/lists" --games "$GAMES" --seed "$SUITE_SEED" --screen \
        --threads "$SEARCH_THREADS" --device "$DEVICE" --records "$at.records.jsonl" \
        > "$at.log" 2>&1; then
        echo "The search of $at.json failed:" >&2
        tail -n 20 "$at.log" >&2
        exit 1
      fi
      mv "$at.json.part" "$at.json"
    fi
    "${python[@]}" tools/network_search.py report "$at.json" > "$at.txt"
    echo "$(date +%H:%M) $at.txt"
  done
fi
