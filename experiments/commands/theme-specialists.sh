#!/usr/bin/env bash
# Specialists of a pairing of themes (experiments/2026-12-26-specialists-of-two-themes.md): one learner
# of a kind's lists against every list of ONE other kind, from the network of every list, beside the
# champion that met them all.
#
# PARTS names what is made, in its order:
#
# train. For each kind K of AGAINST a specialist of LIST's kind: LAST updates from TAKEN's network, any
# list of the kind against any of K, each pair alike, that same network in the other seat at its first
# choice and only the specialist's seat learned from; AT_ONCE_TRAINED at a time. RUNS/NAME-vs-K, the
# checkpoints of POINTS kept.
#
# measure. Each at each of POINTS on the champion's own suite and deals (MEASURED/suite.json: 32 lists of
# the kind, eight of them new, against all 613), the network of THIRD in the other seat: its own pairing
# and every other. OUT/NAME-vs-K/POINT/recipe-32000.json.
#
# search. Each at each of SEARCHED on the games against K's lists of the champion's own search
# (MEASURED/searched.json): OUT/NAME-vs-K/POINT/search.json. With AGAIN, a seed, on its deals too.
#
# report. tools/theme_specialists_report.py: OUT/report.txt.
#
# What is there already is not made again. STOP_FILE ends the runs once the update going on is made.
set -euo pipefail

PARTS=${PARTS:-train measure search report}
NAME=${NAME:-blackwing}
LIST=${LIST:-tl-00156}
AGAINST=${AGAINST:-1 2 4 5 6 7}
SEED=${SEED:-2016}
LAST=${LAST:-480}
POINTS=${POINTS:-$LAST 240 60}
SEARCHED=${SEARCHED:-240 $LAST}
AGAIN=${AGAIN:-}
RUNS=${RUNS:-runs/gen-3/theme-specialists}
OUT=${OUT:-analysis/gen-3/theme-specialists}
LOGS=${LOGS:-$OUT/logs}
MEASURED=${MEASURED:-analysis/gen-3/theme-champion/blackwings}
LONGER=${LONGER:-analysis/gen-3/what-changes-the-play/longer/blackwings/continued-2016}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
TAKEN=${TAKEN:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016/r3/checkpoints/model-03999.pt}
THIRD=${THIRD:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
UNSEEN=${UNSEEN-$HOME/ygo-training/tournament-lists-2011-unseen}
SUITE_SEED=${SUITE_SEED:-2012}
DUELS=${DUELS:-520}
RATE=${RATE:-1e-4}
NETWORK=${NETWORK:---card-rows cards --member-values levels --effect-index kinds --seat-view kept --entropy-coefficient 0.03}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
AT_ONCE_TRAINED=${AT_ONCE_TRAINED:-6}
TRAIN_THREADS=${TRAIN_THREADS:-4}
TRAIN_SLOTS=${TRAIN_SLOTS:-16}
AT_ONCE=${AT_ONCE:-3}
MEASURE_THREADS=${MEASURE_THREADS:-8}
SLOTS=${SLOTS:-64}
SEARCH_THREADS=${SEARCH_THREADS:-24}
SEARCH_TRIAL=${SEARCH_TRIAL:-}
OPPONENTS=${OPPONENTS:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
measures=$AT_ONCE
for part in $PARTS; do
  case $part in
    train | measure | search | report) ;;
    *)
      echo "A part is train, measure, search or report, not $part" >&2
      exit 1
      ;;
  esac
done
for point in $SEARCHED; do
  [[ " $POINTS " == *" $point "* ]] || { echo "SEARCHED's $point is none of POINTS" >&2; exit 1; }
done
[[ " $POINTS " == *" $LAST "* ]] || { echo "POINTS lacks LAST, $LAST" >&2; exit 1; }
for file in "$TAKEN" "$THIRD" "$KINDS" "$MEASURED/suite.json" "$MEASURED/searched.json"; do
  [ -f "$file" ] || { echo "Not there: $file" >&2; exit 1; }
done
read -ra network <<< "$NETWORK"
mkdir -p "$OUT" "$LOGS" "$RUNS"

asked() { [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; }
# at RUN POINT: the checkpoint after so many of the run's own updates.
at() {
  local origin
  origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$1/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$1" $((origin + $2 - 1))
}
made() { [ -f "$1/run.json" ] && [ -f "$(at "$1" "$LAST")" ]; }
# lists_of KIND: its lists, by commas.
lists_of() {
  "${python[@]}" -c 'import json, sys
kinds = json.load(open(sys.argv[1]))["clusters"]
print(",".join(sorted(name for name, kind in kinds.items() if kind == int(sys.argv[2]))))' "$KINDS" "$1"
}

specialist() {
  local run=$1 kind=$2 weights=$1.weights.json learners origin latest stop=()
  if [ ! -f "$weights" ]; then
    "${python[@]}" tools/deck_clusters.py cluster-weights "$KINDS" "$LIST" --against "$kind" \
      --output "$weights.part"
    mv "$weights.part" "$weights"
  fi
  learners=$("${python[@]}" -c 'import json, sys
print(",".join(sorted({deck for pair in json.load(open(sys.argv[1])) for deck in pair.split(">")})))' \
    "$weights")
  [ -z "$STOP_FILE" ] || stop=(--stop-file "$STOP_FILE")
  # shellcheck disable=SC2206 # the points, one word each
  local kept=($POINTS)
  local arguments=(
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$TRAIN_THREADS"
    --pool-slots "$TRAIN_SLOTS" --run "$run" --learner "$learners" --opponents "$OPPONENTS"
    --duels "$DUELS" --eval-every 0 --keep-checkpoints-at "${kept[@]}" --seed "$SEED"
    --training-seed "$SEED" --ppo-epochs 1 --self-play-duels "$DUELS"
    --self-play-weights "$weights" --self-play-held --opponent-checkpoint "$TAKEN"
    "${network[@]}" "${stop[@]}"
  )
  if ! ls "$run"/checkpoints/model-*.pt > /dev/null 2>&1; then
    nice -n 19 "${python[@]}" -m ygo_training train "${arguments[@]}" --resume "$TAKEN" \
      --resume-learning-rate "$RATE" --updates "$LAST"
  else
    origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
      "$run/run.json")
    latest=$(basename "$(ls "$run"/checkpoints/model-*.pt | sort | tail -n 1)" .pt)
    nice -n 19 "${python[@]}" -m ygo_training train "${arguments[@]}" --continue \
      --updates $((origin + LAST - 1 - 10#${latest#model-}))
  fi
}

failed() { grep -q '"error_type"' "$1"; }
# playing OUT NETWORK: the suite of the champions, into OUT.json.
playing() {
  mkdir -p "$(dirname "$1")"
  "${python[@]}" -m ygo_training evaluate-suite "$2" --opponent-checkpoint "$THIRD" --together \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
    --pool-slots "$SLOTS" --seed "$SUITE_SEED" --suite "$MEASURED/suite.json" \
    --output "$1.json.part" > /dev/null
  if failed "$1.json.part"; then
    echo "A case of $1 failed: $1.json.part" >&2
    return 1
  fi
  mv "$1.json.part" "$1.json"
  echo "$(date +%H:%M) $1"
}
# together COUNT: at_once for so many at a time.
together() {
  AT_ONCE=$1
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
}

if [[ " $PARTS " == *" train "* ]] && ! asked; then
  export YGO_EXTRA_DECKS=$LISTS
  together "$AT_ONCE_TRAINED"
  for kind in $AGAINST; do
    run=$RUNS/$NAME-vs-$kind
    made "$run" || at_once "$NAME-vs-$kind" specialist "$run" "$kind"
  done
  all_done
fi

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  export YGO_EXTRA_DECKS=$LISTS${UNSEEN:+:$UNSEEN}
  together "$measures"
  for point in $POINTS; do
    for kind in $AGAINST; do
      file=$OUT/$NAME-vs-$kind/$point/recipe-32000
      if [ ! -f "$file.json" ] || failed "$file.json"; then
        at_once "measure-$kind-$point" playing "$file" "$(at "$RUNS/$NAME-vs-$kind" "$point")"
      fi
    done
  done
  all_done
fi

if [[ " $PARTS " == *" search "* ]] && ! asked; then
  export YGO_EXTRA_DECKS=$LISTS
  for point in $SEARCHED; do
    for deals in $SUITE_SEED $AGAIN; do
      for kind in $AGAINST; do
        found=$OUT/$NAME-vs-$kind/$point/search
        [ "$deals" = "$SUITE_SEED" ] || found=$found-$deals
        mkdir -p "$(dirname "$found")"
        if [ -f "$found.json" ] || asked; then
          continue
        fi
        # shellcheck disable=SC2086 # a trial's options, one word each
        if ! "${python[@]}" tools/network_search.py play "$found.json.part" \
          --checkpoint "$(at "$RUNS/$NAME-vs-$kind" "$point")" --opponent "$THIRD" \
          --suite "$MEASURED/searched.json" --against "$(lists_of "$kind")" --seed "$deals" --screen \
          --threads "$SEARCH_THREADS" --device "$DEVICE" --records "$found.records.jsonl" \
          $SEARCH_TRIAL > "$found.log" 2>&1 < /dev/null; then
          echo "The search of $found failed:" >&2
          tail -n 20 "$found.log" >&2
          exit 1
        fi
        mv "$found.json.part" "$found.json"
        echo "$(date +%H:%M) $found.json"
      done
    done
  done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  # shellcheck disable=SC2086 # the kinds and the points, one word each
  "${python[@]}" tools/theme_specialists_report.py --out "$OUT" --name "$NAME" --against $AGAINST \
    --points $POINTS --measured "$MEASURED" --longer "$LONGER" --kinds "$KINDS" \
    --output "$OUT/report.json" > "$OUT/report.txt.part"
  mv "$OUT/report.txt.part" "$OUT/report.txt"
  cat "$OUT/report.txt"
fi
