#!/usr/bin/env bash
# Networks from nothing with pilots opposite while they are young
# (experiments/2026-12-24-early-pilots.md): the recipe of the champions
# (experiments/commands/champion-from-nothing.sh's NETWORK) on the decks of DECKS, those whose
# pilots were made better, any two of them in a duel, the pilots of the decks in the network's
# place in a share of the duels from its update AFTER until its update UNTIL, and in none before
# or after. Run from the repository root, a part a job of the queue. PARTS names what is made, in
# its order:
#
# run. For each seed of SEEDS and each share of SHARES, in per cent of an update's duels, a
# network from nothing (RUNS/pilots-SHARE/seed-SEED), to LAST updates of its learner:
# experiments/commands/from-nothing.sh, a ring of OF runs, with `train --early-pilots`. A share of
# 0 is the baseline, which only ever meets itself and its past selves. Runs of one seed begin from
# the same weights and are dealt the same duels in the same order: who sits opposite is what
# differs. A checkpoint every 500 updates of the learner.
#
# measure. Each run's network at POINTS, those made, at its first choice, playing each of the
# decks against each, GAMES games a pairing, on the same deals for every network (SUITE_SEED), into
# OUT/pilots-SHARE/seed-SEED/POINT/OPPONENT.json, AT_ONCE at a time. In the other seat the recipe's
# network at 32,000 updates (THIRD), which no run here trains on; at the points of WHOLE batch
# seven and gen 2's student too, the decks' own pilots, and, for a share over 0, the baseline of the
# same seed. Beside them, how its duels went as it was trained (training.json).
#
# search. Asked for by name only: each run's network at LAST searched (tools/network_search.py, by
# its screen) in SEARCH_GAMES games among the decks, the same deals for every network, THIRD in the
# other seat: what its own plays leave a game, into OUT/pilots-SHARE/seed-SEED/LAST/search.txt and
# beside it (the record's ninth reading).
#
# report. tools/early_pilots_report.py over what is measured, the readings fixed before the runs,
# into OUT/report.txt and OUT/report.json.
#
# Asked to stop (STOP_FILE, a queue's pause), it stops at the end of an update and goes on from
# there when started again.
#
#   SEEDS=2016 SHARES=0 bash experiments/commands/early-pilots.sh
set -euo pipefail
PARTS=${PARTS:-run measure report}
SHARES=${SHARES:-0 100 50}
SEEDS=${SEEDS:-2016 2020}
DECKS=${DECKS:-agents,blackwing,gladiator,gravekeeper,machina,macro-dd,six-samurai,x-saber}
AFTER=${AFTER:-100}
UNTIL=${UNTIL:-2000}
LAST=${LAST:-4000}
RUNS=${RUNS:-runs/gen-3/early-pilots}
OUT=${OUT:-analysis/gen-3/early-pilots}
LOGS=${LOGS:-$OUT/logs}
NETWORK=${NETWORK:---card-rows cards --member-values levels --effect-index kinds --seat-view kept --entropy-coefficient 0.03}
OF=${OF:-4}
DUELS=${DUELS:-520}
POINTS=${POINTS:-500 1000 1500 2000 2500 3000 3500 4000}
WHOLE=${WHOLE:-2000 3000 3500 4000}
BATCH_SEVEN=${BATCH_SEVEN:-runs/expanded-pool/batch-seven-mean/3840.pt}
STUDENT=${STUDENT:-runs/gen2-students-512/37m/student-mean/8192.pt}
THIRD=${THIRD:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
SUITE_SEED=${SUITE_SEED:-2012}
GAMES=${GAMES:-64}
SEARCH_GAMES=${SEARCH_GAMES:-512}
# A trial's: what makes a search a small one, as "--most 3".
SEARCH_TRIAL=${SEARCH_TRIAL:-}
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
    run | measure | search | report) ;;
    *)
      echo "A part is run, measure, search or report, not $part" >&2
      exit 1
      ;;
  esac
done
for share in $SHARES; do
  if ! [[ "$share" =~ ^(0|[1-9][0-9]?|100)$ ]] || ((DUELS * share % 100)); then
    echo "A share is a whole per cent of the $DUELS duels, 0 to 100, not $share" >&2
    exit 1
  fi
done

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# checkpoint SHARE SEED POINT: the run's learner after POINT updates.
checkpoint() {
  printf '%s/pilots-%d/seed-%d/r%d/checkpoints/model-%05d.pt' "$RUNS" "$1" "$2" $((OF - 1)) \
    $(($3 / OF - 1))
}

if [[ " $PARTS " == *" run "* ]]; then
  for seed in $SEEDS; do
    for share in $SHARES; do
      asked && break 2
      network=$NETWORK
      ((share == 0)) || network+=" --early-pilots $((DUELS * share / 100)) $AFTER $UNTIL $UNTIL"
      at=pilots-$share/seed-$seed
      echo "$(date +%H:%M) pilots in $share% of the duels from $AFTER to $UNTIL updates, seed $seed"
      env PARTS=run SEED="$seed" LAST="$LAST" POINTS="$LAST" LEARNERS="$DECKS" DUELS="$DUELS" \
        NETWORK="$network" RUN="$RUNS/$at" OUT="$OUT/$at" LOGS="$OUT/$at/logs" UNSEEN= OF="$OF" \
        THREADS="$THREADS" WORKERS="$WORKERS" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" \
        PYTHON="$PYTHON" bash "$here/from-nothing.sh"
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
# against FILE NETWORK HELD: the network against a held one, where both are there.
against() {
  if there "$3"; then
    played "$1" "$OUT/networks.json" "$2" --opponent-checkpoint "$3"
  fi
}

if [[ " $PARTS " == *" measure "* ]] && ! asked; then
  AT_ONCE_STOP=$STOP_FILE
  # shellcheck source=experiments/commands/at-once.sh
  source "$here/at-once.sh"
  mkdir -p "$OUT"
  for kind in networks=checkpoint pilots=ygo-policies; do
    if [ ! -f "$OUT/${kind%=*}.json" ]; then
      "${python[@]}" tools/early_pilots_report.py suite "$DECKS" --policy "${kind#*=}" \
        --games "$GAMES" --output "$OUT/${kind%=*}.json.part"
      mv "$OUT/${kind%=*}.json.part" "$OUT/${kind%=*}.json"
    fi
  done
  for seed in $SEEDS; do
    for share in $SHARES; do
      run=$RUNS/pilots-$share/seed-$seed
      for point in $POINTS; do
        network=$(checkpoint "$share" "$seed" "$point")
        if [ ! -f "$network" ]; then
          echo "pilots-$share, seed $seed: $point updates are not made yet"
          continue
        fi
        at=$OUT/pilots-$share/seed-$seed/$point
        against "$at/recipe-32000" "$network" "$THIRD"
        [[ " $WHOLE " == *" $point "* ]] || continue
        against "$at/batch-seven" "$network" "$BATCH_SEVEN"
        against "$at/student" "$network" "$STUDENT"
        played "$at/pilots" "$OUT/pilots.json" "$network"
        ((share == 0)) || against "$at/baseline" "$network" "$(checkpoint 0 "$seed" "$point")"
      done
      if [ -f "$run/r$((OF - 1))/metrics.jsonl" ]; then
        mkdir -p "$OUT/pilots-$share/seed-$seed"
        "${python[@]}" tools/early_pilots_report.py training "$run" \
          --output "$OUT/pilots-$share/seed-$seed/training.json"
      fi
    done
  done
  all_done
fi

if [[ " $PARTS " == *" search "* ]] && ! asked; then
  # The decks as lists of a folder, which the search draws both seats' from.
  lists=$OUT/decks
  if [ ! -d "$lists" ]; then
    mkdir -p "$lists.part"
    "${python[@]}" - "$DECKS" "$lists.part" <<'EOF'
import sys
from pathlib import Path

from ygo_training.environment import Environment

with Environment(".") as environment:
    for deck in sys.argv[1].split(","):
        listed = environment.decks[deck]
        cards = ["#main", *map(str, listed["main"]), "#extra", *map(str, listed["extra"]), "!side"]
        Path(sys.argv[2], f"early-{deck}.ydk").write_text("\n".join(cards) + "\n")
EOF
    mv "$lists.part" "$lists"
  fi
  for seed in $SEEDS; do
    for share in $SHARES; do
      network=$(checkpoint "$share" "$seed" "$LAST")
      at=$OUT/pilots-$share/seed-$seed/$LAST/search
      if asked || ! there "$network" || ! there "$THIRD"; then
        continue
      fi
      if [ ! -f "$at.json" ]; then
        echo "$(date +%H:%M) searching pilots-$share, seed $seed, at $LAST"
        mkdir -p "$(dirname "$at")"
        # shellcheck disable=SC2086 # a trial's options, one word each
        if ! YGO_EXTRA_DECKS=$lists "${python[@]}" tools/network_search.py play "$at.json.part" \
          --checkpoint "$network" --opponent "$THIRD" --lists "$lists" --games "$SEARCH_GAMES" \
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
  done
fi

if [[ " $PARTS " == *" report "* ]] && ! asked; then
  "${python[@]}" tools/early_pilots_report.py report "$OUT" --output "$OUT/report.json" |
    tee "$OUT/report.txt"
fi

if ((${#missing[@]})); then
  printf 'Missing, and what needs it not measured: %s\n' "${!missing[@]}" >&2
  exit 1
fi
