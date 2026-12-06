#!/usr/bin/env bash
# Champions of decks no network was trained on, against the 256 students
# (experiments/2026-12-06-new-deck-champions.md). Each deck of NEW is a list outside the
# repository, in the folder YGO_EXTRA_DECKS names, every card of which a deck of the 256
# teachers holds. Its champion is made by the pool champions' recipe
# (experiments/commands/cluster-champions.sh: from START, HELD=1, opponents by cluster,
# 960 updates) and measured as the 256 decks were: on its suite against START at its first
# choice, by START, by the champion's mean at 960 updates and by each of STUDENTS, all on
# the same deals. Run from the repository root. PARTS names what is made, in its order:
#
# setup. CLUSTERS, RUNS/clusters.json: BASE's clusters with the decks of NEW, each in the
# cluster NEW gives it (the cluster of the pool's deck that shares most of its Main Deck),
# and those decks as its test decks. For each deck, its weights and its suite are made from
# BASE with that deck alone added, so that no deck of NEW meets another.
#
# run, mean, measure. cluster-champions.sh's, on CLUSTERS.
#
# students. Each of STUDENTS on each deck's suite against START, into OUT/DECK/NAME.json,
# as cluster-champions.sh's measure plays the others.
#
# report. The readings, into OUT/report.json and OUT/report.txt (tools/deck_clusters.py
# new-decks-report): each student's share of the champions' gains, by the distillation's
# marks, BEFORE's champions (those the students were taught by) beside.
#
#   NEW="rd-0001=13 rd-0002=4 rd-0003=1" YGO_EXTRA_DECKS=/path/of/the/lists \
#     PARTS="setup run" bash experiments/commands/new-deck-champions.sh
set -euo pipefail
NEW=${NEW:?each new deck and its cluster: "DECK=CLUSTER ..."}
export YGO_EXTRA_DECKS=${YGO_EXTRA_DECKS:?the folder of the new decks lists}
PARTS=${PARTS:-setup run measure students report}
BASE=${BASE:-data/deck-clusters/batch-seven-teachers-256.json}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
RUNS=${RUNS:-runs/new-deck-champions}
OUT=${OUT:-analysis/new-deck-champions}
LOGS=${LOGS:-$OUT/logs}
STUDENTS=${STUDENTS:-37m-record=runs/hf-ygo-models/mirror/runs/gen2-students-256-record/37m/student-mean/4096.pt 16m-record=runs/hf-ygo-models/mirror/runs/gen2-students-256-record/16m/student-mean/4096.pt}
BEFORE=${BEFORE:-analysis/gen2-students-256-record/before}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-6}
SLOTS=${SLOTS:-64}
SEED=${SEED:-2012}
GAMES=${GAMES:-16}
HELD_GAMES=${HELD_GAMES:-64}
AT_ONCE=${AT_ONCE:-3}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

CLUSTERS=$RUNS/clusters.json
decks=()
for pair in $NEW; do
  decks+=("${pair%%=*}")
done
for part in $PARTS; do
  case $part in
    setup | run | mean | measure | students | report) ;;
    *)
      echo "PARTS names setup, run, mean, measure, students and report, not $part" >&2
      exit 1
      ;;
  esac
done
mkdir -p "$RUNS" "$OUT" "$LOGS"

# joined OUTPUT DECK=CLUSTER...: BASE with those decks in those clusters, as its test decks.
joined() {
  python3 - "$BASE" "$@" << 'EOF'
import json, sys
base, output, *pairs = sys.argv[1:]
found = json.load(open(base))
found["test"] = []
for pair in pairs:
    deck, cluster = pair.split("=")
    if deck in found["clusters"]:
        raise SystemExit(f"{deck} is a deck of the pool")
    found["clusters"][deck] = int(cluster)
    found["test"].append(deck)
open(output, "w").write(json.dumps(found, indent=1) + "\n")
EOF
}

if [[ " $PARTS " == *" setup "* ]]; then
  # shellcheck disable=SC2086
  joined "$CLUSTERS" $NEW
  for pair in $NEW; do
    deck=${pair%%=*}
    alone=$RUNS/$deck.clusters.json
    joined "$alone" "$pair"
    "${python[@]}" tools/deck_clusters.py weights "$alone" "$deck" clusters \
      --output "$RUNS/$deck-clusters.weights.json"
    mkdir -p "$OUT/$deck"
    "${python[@]}" tools/deck_clusters.py suite "$alone" "$deck" --games "$GAMES" \
      --held-games "$HELD_GAMES" --output "$OUT/$deck/suite.json"
  done
  echo "$(date +%H:%M) set up: ${decks[*]}"
fi

champion_parts=()
for part in $PARTS; do
  case $part in
    run | mean | measure) champion_parts+=("$part") ;;
  esac
done
if [ ${#champion_parts[@]} -gt 0 ]; then
  CLUSTERS="$CLUSTERS" RUNS="$RUNS" OUT="$OUT" LOGS="$LOGS" START="$START" HELD=1 ARMS=clusters \
    POINTS=${POINTS:-960} UPDATES=${UPDATES:-960} SEED="$SEED" GAMES="$GAMES" \
    HELD_GAMES="$HELD_GAMES" DEVICE="$DEVICE" WORKERS="$WORKERS" THREADS="$THREADS" \
    SLOTS="$SLOTS" AT_ONCE="$AT_ONCE" PYTHON="$PYTHON" PARTS="${champion_parts[*]}" \
    bash "$(dirname "${BASH_SOURCE[0]}")/cluster-champions.sh"
fi

failed() {
  grep -q '"error_type"' "$1"
}
# student FILE SUITE NETWORK: as cluster-champions.sh's measure plays a network.
student() {
  local file=$1 suite=$2 network=$3
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$suite" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" students "* ]]; then
  cargo build --release
  for deck in "${decks[@]}"; do
    for pair in $STUDENTS; do
      name=${pair%%=*}
      network=${pair#*=}
      file=$OUT/$deck/$name
      if [ ! -f "$file.json" ] || failed "$file.json"; then
        at_once "$deck-$name" student "$file" "$OUT/$deck/suite.json" "$network"
      fi
    done
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  names=()
  for pair in $STUDENTS; do
    names+=("${pair%%=*}")
  done
  "${python[@]}" tools/deck_clusters.py new-decks-report "$CLUSTERS" "$OUT" --names "${names[@]}" \
    --before "$BEFORE" | tee "$OUT/report.txt"
fi
