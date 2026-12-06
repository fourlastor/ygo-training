#!/usr/bin/env bash
# The champions of new decks against Rogue Duelist's AI, both sides on decks they know
# (experiments/2026-12-06-new-deck-champions-against-the-ai.md). Each deck of DECKS, a list in
# LISTS, is played by each network of NETWORKS at its first choice, the generic pilot placing
# its cards: `start` (START), `champion` (the deck's own, RUNS/DECK-clusters-mean/960.pt, made
# by experiments/commands/new-deck-champions.sh) and each of STUDENTS. The other side plays
# each deck of OPPONENTS, a folder of the AI's lists, GAMES deals a pairing, half with each
# side first: played by START, and by the AI. Run from the repository root. PARTS names what
# is made, in its order:
#
# suites. OUT/DECK/suite.json: the deck against every deck of OPPONENTS, GAMES deals each,
# START at its first choice in the other seat (the lists seated by name, `YGO_EXTRA_DECKS`).
#
# checkpoint. Each network on its deck's suite, into OUT/DECK/NAME.json (`evaluate-suite`, on
# DEVICE, AT_ONCE at a time).
#
# ai. Each network against the AI through its bridge (BRIDGE, run by NODE), on the same
# decks and deals: OUT/DECK/ai-NAME.json (tools/outside_duels.py play, on the processor with
# AI_THREADS threads, AT_ONCE at a time). The AI answers by its seed alone, so every network
# meets it on the same deals.
#
# report. The readings, into OUT/report.json and OUT/report.txt (tools/new_deck_outside.py).
#
#   LISTS=/path/of/the/new/lists OPPONENTS=/path/of/the/AI/lists PARTS="suites checkpoint" \
#     bash experiments/commands/new-deck-champions-ai.sh
#   LISTS=... OPPONENTS=... BRIDGE=/path/of/tools/edopro_ai_bridge.mjs PARTS=ai DEVICE=cpu \
#     AT_ONCE=3 bash experiments/commands/new-deck-champions-ai.sh
set -euo pipefail
LISTS=${LISTS:?the folder of the new decks lists}
OPPONENTS=${OPPONENTS:?the folder of the AI decks lists}
export YGO_EXTRA_DECKS="$LISTS:$OPPONENTS"
DECKS=${DECKS:-rd-0001 rd-0002 rd-0003}
PARTS=${PARTS:-suites checkpoint ai report}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
RUNS=${RUNS:-runs/new-deck-champions}
OUT=${OUT:-analysis/new-deck-champions/against-the-ai}
LOGS=${LOGS:-$OUT/logs}
STUDENTS=${STUDENTS:-37m-record=runs/hf-ygo-models/mirror/runs/gen2-students-256-record/37m/student-mean/4096.pt 16m-record=runs/hf-ygo-models/mirror/runs/gen2-students-256-record/16m/student-mean/4096.pt}
NETWORKS=${NETWORKS:-start champion 37m-record 16m-record}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-6}
SLOTS=${SLOTS:-64}
SEED=${SEED:-2012}
GAMES=${GAMES:-32}
AT_ONCE=${AT_ONCE:-3}
BRIDGE=${BRIDGE:-}
NODE=${NODE:-node}
AI_THREADS=${AI_THREADS:-3}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for part in $PARTS; do
  case $part in
    suites | checkpoint | ai | report) ;;
    *)
      echo "PARTS names suites, checkpoint, ai and report, not $part" >&2
      exit 1
      ;;
  esac
done
mkdir -p "$OUT" "$LOGS"

# network DECK NAME: the checkpoint the network NAME plays DECK with.
network() {
  local pair
  case $2 in
    start) echo "$START" ;;
    champion) echo "$RUNS/$1-clusters-mean/960.pt" ;;
    *)
      for pair in $STUDENTS; do
        if [ "${pair%%=*}" = "$2" ]; then
          echo "${pair#*=}"
          return 0
        fi
      done
      echo "No network named $2: start, champion or one of STUDENTS" >&2
      return 1
      ;;
  esac
}
failed() {
  grep -q '"error_type"' "$1"
}

if [[ " $PARTS " == *" suites "* ]]; then
  for deck in $DECKS; do
    mkdir -p "$OUT/$deck"
    python3 - "$deck" "$OPPONENTS" "$GAMES" "$OUT/$deck/suite.json" << 'EOF'
import json, sys
from pathlib import Path
deck, folder, games, output = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
opponents = sorted(path.stem for path in folder.glob("*.ydk"))
case = {
    "name": f"{deck}-vs-outside-checkpoint", "learner": deck, "opponent": ",".join(opponents),
    "opponent_policy": "checkpoint", "games": games,
}
suite = {"name": f"new-deck-champions-ai-{deck}", "primary": case["name"], "cases": [case]}
output.write_text(json.dumps(suite, indent=1) + "\n")
EOF
  done
  echo "$(date +%H:%M) suites: $DECKS"
fi

# measured FILE SUITE NETWORK: the network on the suite against START, as
# cluster-champions.sh's measure plays one.
measured() {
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

if [[ " $PARTS " == *" checkpoint "* ]]; then
  cargo build --release
  for deck in $DECKS; do
    for name in $NETWORKS; do
      file=$OUT/$deck/$name
      checkpoint=$(network "$deck" "$name")
      if [ ! -f "$file.json" ] || failed "$file.json"; then
        at_once "$deck-$name" measured "$file" "$OUT/$deck/suite.json" "$checkpoint"
      fi
    done
  done
  all_done
fi

# against FILE DECK NETWORK: the network on the deck against the AI on every deck of
# OPPONENTS; a game the AI could not finish is kept apart in the file. Taken on from where
# it stands where FILE.json.part is there.
against() {
  local file=$1 deck=$2 network=$3
  local opponents=("$OPPONENTS"/*.ydk)
  "${python[@]}" tools/outside_duels.py play "$file.json.part" --bridge "$BRIDGE" \
    --node "$NODE" --checkpoint "$network" --decks "$LISTS/$deck.ydk" \
    --their-decks "${opponents[@]}" --games "$GAMES" --seed "$SEED" \
    --threads "$AI_THREADS" > /dev/null
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" ai "* ]]; then
  if [ -z "$BRIDGE" ]; then
    echo "BRIDGE names the AI's bridge (tools/edopro_ai_bridge.mjs of its repository)" >&2
    exit 1
  fi
  cargo build --release
  for deck in $DECKS; do
    for name in $NETWORKS; do
      file=$OUT/$deck/ai-$name
      checkpoint=$(network "$deck" "$name")
      if [ ! -f "$file.json" ]; then
        at_once "$deck-ai-$name" against "$file" "$deck" "$checkpoint"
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
  # shellcheck disable=SC2086
  "${python[@]}" tools/new_deck_outside.py "$OUT" --decks $DECKS --names "${names[@]}" \
    | tee "$OUT/report.txt"
fi
