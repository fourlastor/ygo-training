#!/usr/bin/env bash
# Does meeting the same two lists again and again mend a network's large mistakes?
# (experiments/2026-12-27-does-repetition-mend-mistakes.md). Run from the repository root, its
# parts by PARTS, in this order:
#
# mirror. Gen 1's network of Blackwing alone (decks-01, 260 duels an update of its mirror against
# itself), after each of MIRROR_POINTS updates, and its network of thirteen decks as long
# (decks-13), folded for the Blackwing mirror (tools/fold_deck_lists.py): MIRROR_GAMES games of the
# mirror each, searched, decks-13 in the other seat of all. OUT/mirror/NETWORK.json.
#
# run, measure, search. A champion of LIST that meets one list of every kind of five or more
# (tools/narrow_pairings.py), LAST updates from the network of every list, made, measured and
# searched as the plain champion of its theme was (experiments/commands/theme-champion.sh).
#
# met. That champion and the plain one (PLAIN) at LAST searched against the lists it met, MET_GAMES
# games each, on the deals of each of SEEDS_MET: OUT/met/{narrow,plain}/search[-SEED].json.
#
# What is there already is not made again; STOP_FILE ends it at the end of what is going on.
#   PARTS=mirror bash experiments/commands/repetition.sh
set -euo pipefail
PARTS=${PARTS:?PARTS names the parts: mirror, run, measure, search, met}
OUT=${OUT:-analysis/gen-3/repetition}
RUNS=${RUNS:-runs/gen-3/repetition}
NAME=${NAME:-blackwings}
LIST=${LIST:-tl-00156}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
LAST=${LAST:-4000}
OF=${OF:-4}
POINTS=${POINTS:-$LAST 2000 1000}
PLAIN_OUT=${PLAIN_OUT:-analysis/gen-3/theme-champion}
PLAIN=${PLAIN:-runs/gen-3/theme-champion/$NAME/continued-2016/r3/checkpoints/model-04999.pt}
THIRD=${THIRD:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
SEEDS_MET=${SEEDS_MET:-2012 7012}
MET_GAMES=${MET_GAMES:-16}
MIRROR=${MIRROR:-runs/more-decks}
MIRROR_POINTS=${MIRROR_POINTS:-1920 120 720}
MIRROR_GAMES=${MIRROR_GAMES:-400}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
SEARCH_THREADS=${SEARCH_THREADS:-$THREADS}
SEARCH_TRIAL=${SEARCH_TRIAL:-}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
for part in $PARTS; do
  case $part in
    mirror | run | measure | search | met) ;;
    *)
      echo "A part is mirror, run, measure, search or met, not $part" >&2
      exit 1
      ;;
  esac
done

asked() { [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; }
# searched FILE NETWORK OPPONENT SUITE SEED OPTIONS...: the network's play searched, into FILE.json.
searched() {
  local at=$1 network=$2 opponent=$3 suite=$4 seed=$5
  shift 5
  if asked || [ -f "$at.json" ]; then
    return 0
  fi
  for file in "$network" "$opponent" "$suite"; do
    [ -f "$file" ] || { echo "Not there: $file" >&2; return 1; }
  done
  mkdir -p "$(dirname "$at")"
  echo "$(date +%H:%M) searching $at"
  # shellcheck disable=SC2086 # a trial's options, one word each
  if ! "${python[@]}" tools/network_search.py play "$at.json.part" --checkpoint "$network" \
    --opponent "$opponent" --suite "$suite" --seed "$seed" --screen --threads "$SEARCH_THREADS" \
    --device "$DEVICE" --records "$at.records.jsonl" "$@" $SEARCH_TRIAL > "$at.log" 2>&1; then
    echo "The search of $at failed:" >&2
    tail -n 20 "$at.log" >&2
    return 1
  fi
  mv "$at.json.part" "$at.json"
  "${python[@]}" tools/network_search.py report "$at.json" > "$at.txt"
}

if [[ " $PARTS " == *" mirror "* ]]; then
  thirteen=$MIRROR/decks-13/blackwing-mirror/model-05039.pt
  suite=eval_suites/blackwing-against-checkpoint.json
  # Its copy's 240 updates come before those of its PPO.
  alone() { printf '%s/decks-01/blackwing-mirror/model-%05d.pt' "$MIRROR" $((239 + $1)); }
  for point in $MIRROR_POINTS; do
    searched "$OUT/mirror/alone-$point" "$(alone "$point")" "$thirteen" "$suite" 2012 \
      --per-opponent "$MIRROR_GAMES"
    [ -f "$OUT/mirror/thirteen.json" ] || searched "$OUT/mirror/thirteen" "$thirteen" "$thirteen" \
      "$suite" 2012 --per-opponent "$MIRROR_GAMES"
  done
fi

# The lists it meets, as the search reads them.
against=
if [[ " $PARTS " =~ \ (run|measure|search|met)\  ]]; then
  mkdir -p "$RUNS/$NAME" "$OUT/$NAME"
  against=$("${python[@]}" tools/narrow_pairings.py "$KINDS" "$LIST" --lists "$LISTS" \
    --output "$RUNS/$NAME/weights.json.part")
  [ -f "$RUNS/$NAME/weights.json" ] || mv "$RUNS/$NAME/weights.json.part" "$RUNS/$NAME/weights.json"
  # The plain champion's own suites, and their start as it was measured and searched.
  for part in suite.json lists.json searched.json taken; do
    [ -e "$OUT/$NAME/$part" ] || cp -r "$PLAIN_OUT/$NAME/$part" "$OUT/$NAME/$part"
  done
fi
for part in $PARTS; do
  case $part in
    run | measure | search)
      asked || env PARTS="$part" THEMES="$NAME=$LIST" RUNS="$RUNS" OUT="$OUT" LISTS="$LISTS" \
        KINDS="$KINDS" LAST="$LAST" POINTS="$POINTS" OF="$OF" THIRD="$THIRD" ONE_LIST_SEEDS=none \
        DEVICE="$DEVICE" THREADS="$THREADS" SEARCH_THREADS="$SEARCH_THREADS" \
        SEARCH_TRIAL="$SEARCH_TRIAL" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" \
        bash "$here/theme-champion.sh"
      ;;
    met)
      export YGO_EXTRA_DECKS=$LISTS
      learner=$RUNS/$NAME/continued-2016/r$((OF - 1))
      origin=$("${python[@]}" -c \
        'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' "$learner/run.json")
      narrow=$(printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + LAST / OF - 1)))
      for seed in $SEEDS_MET; do
        for which in narrow plain; do
          network=$PLAIN
          [ "$which" = plain ] || network=$narrow
          searched "$OUT/met/$which/search-$seed" "$network" "$THIRD" "$OUT/$NAME/searched.json" \
            "$seed" --per-opponent "$MET_GAMES" --against "$against"
        done
      done
      ;;
  esac
done
