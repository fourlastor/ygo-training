#!/usr/bin/env bash
# A batch of Rogue Duelist's decks (experiments/2026-12-08-rogue-duelist-batch.md): their lists
# taught to batch seven's network by the batch recipe (experiments/commands/pool-batch.sh), in
# plain duels, and read against their own AI and against batch seven. LISTS is the folder their
# lists are staged in under neutral names (tools/rogue_duelist_decks.py stage, whose names.txt
# says the commit), CLONE the clone of their repository they were staged from, kept at that
# commit until their AI has played. Run from the repository root. PARTS names what is made, in
# its order:
#
# run. PPO from START, as batch seven was made from batch six's network: the new decks every
# list of LISTS but those that hold a card that names a card or that the engine cannot play
# (tools/rogue_duelist_decks.py trained), fixed with the lists' commit at the run's first part
# in RUNS/RUN.decks (every list of LISTS in RUNS/RUN.lists); the old decks the seventy-one and
# every game deck batch seven trained, their duels at 0.4 of their weights, held by distillation
# to START, to DISTILL_SECOND in duels between two of the seventy-one. Plain duels: 8,000 life
# points, none of their game's rules. To TO updates, UPDATES where unset, so that a part of the
# run ends there and the next goes on from its latest checkpoint, its duels on every core it is
# given (RUN_THREADS); STOP_FILE stops a part once the update it is making is made.
#
# measure. The mean of the last MEAN_KEPT checkpoints at each of POINTS, and the learning
# reading on the card (evaluate-suite, AT_ONCE at a time): each trained deck against START at
# DRAWN of the lists the engine can play, drawn at random for it (OUT/learn-suite.json), two
# games each from both seats, played by START at 0 and by the mean at each point, into
# OUT/POINT/learn.json.
#
# ai. START and the mean at the last point against their AI through its bridge (CLONE's
# tools/edopro_ai_bridge.mjs, run by NODE), with the decks their game fields
# (tools/rogue_duelist_decks.py indexed, into OUT/indexed.txt): each against each of them,
# AI_GAMES deals a pairing, half with each side first, the same deals for both networks, on the
# processor (tools/outside_duels.py play, AI_THREADS threads, AT_ONCE at a time), a file a deck
# of ours: OUT/ai/start/DECK.json and OUT/ai/network/DECK.json. Taken on from where it stands.
# AI_DECKS names other decks for both sides, a smoke test's few.
#
# itself. Their AI against itself on the deals of ai, with the decks of OUT/indexed.txt (ai
# writes it): each deck in its hands against each of them, a second instance of it in our
# seat (tools/outside_duels.py play --itself), into OUT/ai/itself/DECK.json. What a deck wins
# in its own AI's hands, a network's share with the same deck set beside it, deck by deck.
#
# report. The readings (tools/rogue_duelist_report.py), into OUT/report.json and
# OUT/report.txt.
#
# With OURS=0 their lists are trained alone (experiments/2026-12-11-rogue-duelist-theirs-alone.md):
# no old decks and none held, MIRRORS_SHARE of the duels in their mirrors and the rest between
# two of them. With BESIDE, another batch's OUT on the same lists, read beside this one at
# BESIDE_POINT, its last: its learning suite and START's games, at 0 against batch seven and
# against their AI, are taken from it, being the same games, and the report reads this batch's
# network against BESIDE's on the same deals (tools/rogue_duelist_report.py --against).
#
# The run in parts of a queue, each at most three hours, then the measure on the card and their
# AI on the processor:
#   LISTS=... CLONE=... PARTS=run TO=720 bash experiments/commands/rogue-duelist-batch.sh
#   LISTS=... CLONE=... PARTS=measure AT_ONCE=4 bash experiments/commands/rogue-duelist-batch.sh
#   LISTS=... CLONE=... PARTS="ai report" AT_ONCE=6 bash experiments/commands/rogue-duelist-batch.sh
set -euo pipefail
LISTS=${LISTS:?the folder of their lists, staged by tools/rogue_duelist_decks.py stage}
CLONE=${CLONE:?the clone of their repository the lists were staged from}
PARTS=${PARTS:-run measure ai report}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
# seventy-one-champions' network, ppo-mean/21900.pt, as luna has it (the same file).
DISTILL_SECOND=${DISTILL_SECOND:-runs/hf-ygo-models/mirror/runs/seventy-one-champions/ppo-mean/21900.pt}
RUNS=${RUNS:-runs/rogue-duelist}
RUN=${RUN:-batch-one}
OUT=${OUT:-analysis/rogue-duelist/$RUN}
LOGS=${LOGS:-$OUT/logs}
# Batch seven's network is at 82,800 updates.
FIRST=${FIRST:-82800}
UPDATES=${UPDATES:-6660}
TO=${TO:-$UPDATES}
POINTS=${POINTS:-3840 6660}
STEP=${STEP:-60}
MEAN_KEPT=${MEAN_KEPT:-6}
DUELS=${DUELS:-520}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
RUN_THREADS=${RUN_THREADS:-$(nproc)}
THREADS=${THREADS:-4}
SLOTS=${SLOTS:-16}
SEED=${SEED:-2012}
DRAWN=${DRAWN:-64}
AI_GAMES=${AI_GAMES:-2}
AI_THREADS=${AI_THREADS:-2}
AI_DECKS=${AI_DECKS:-}
NODE=${NODE:-node}
OURS=${OURS:-1}
MIRRORS_SHARE=${MIRRORS_SHARE:-0.25}
BESIDE=${BESIDE:-}
BESIDE_POINT=${BESIDE_POINT:-}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for part in $PARTS; do
  case $part in
    run | measure | ai | itself | report) ;;
    *)
      echo "PARTS names run, measure, ai, itself and report, not $part" >&2
      exit 1
      ;;
  esac
done
last=${POINTS##* }
if [ "$last" != "$UPDATES" ]; then
  echo "The last of POINTS is UPDATES" >&2
  exit 1
fi
needed=("$START" "$LISTS/names.txt")
[ "$OURS" = 0 ] || needed+=("$DISTILL_SECOND")
for path in "${needed[@]}"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
if [ -n "$BESIDE" ] && { [ ! -d "$BESIDE" ] || [ -z "$BESIDE_POINT" ]; }; then
  echo "BESIDE is a batch's directory, with BESIDE_POINT its last point" >&2
  exit 1
fi
export YGO_EXTRA_DECKS=$LISTS
# The commit the lists were staged from: the last word of names.txt's first line.
staged=$(head -1 "$LISTS/names.txt" | awk '{print $NF}')
decks=$RUNS/$RUN.decks
lists=$RUNS/$RUN.lists
mkdir -p "$RUNS" "$OUT"

# The run's decks, fixed at its first part with the commit of the lists.
if [ ! -f "$decks" ]; then
  if [[ " $PARTS " != *" run "* ]]; then
    echo "No run is begun: $decks is missing" >&2
    exit 1
  fi
  if [ "$(git -C "$CLONE" rev-parse HEAD)" != "$staged" ]; then
    echo "$LISTS was staged from $staged and $CLONE is at another commit: stage it again" >&2
    exit 1
  fi
  { echo "# $LISTS at $staged"; "${python[@]}" tools/rogue_duelist_decks.py trained "$LISTS"; } \
    > "$decks.part"
  { echo "# $LISTS at $staged"; find "$LISTS" -maxdepth 1 -name 'rd-*.ydk' -printf '%f\n' \
    | sed 's/\.ydk$//' | sort; } > "$lists"
  mv "$decks.part" "$decks"
fi
begun=$(head -1 "$decks" | awk '{print $NF}')
if [ "$staged" != "$begun" ]; then
  echo "The run began on the lists at $begun and $LISTS is at $staged now" >&2
  exit 1
fi
mapfile -t trained < <(grep -v '^#' "$decks")
mapfile -t listed < <(grep -v '^#' "$lists")
for deck in "${listed[@]}"; do
  if [ ! -f "$LISTS/$deck.ydk" ]; then
    echo "Missing $LISTS/$deck.ydk, a list of the run" >&2
    exit 1
  fi
done

# checkpoint POINT: the checkpoint the run kept after POINT updates.
checkpoint() {
  printf '%s/%s/checkpoints/model-%05d.pt' "$RUNS" "$RUN" $((FIRST + $1 - 1))
}
failed() {
  grep -q '"error_type"' "$1"
}

if [[ " $PARTS " == *" run "* ]]; then
  if ((TO % STEP)) || ((TO > UPDATES)) || ((TO <= 0)); then
    echo "TO is a multiple of $STEP up to $UPDATES, not $TO" >&2
    exit 1
  fi
  # Every game deck batch seven trained: game-0001 to game-0484 but the nine it left out.
  earlier=$(printf "game-%04d," $(seq 1 36) $(seq 38 64) $(seq 66 92) $(seq 94 166) \
    $(seq 168 170) $(seq 172 232) $(seq 234 334) $(seq 336 378) $(seq 380 396) \
    $(seq 398 484) | sed "s/,$//")
  settings=(
    RUN="$RUN" RUNS="$RUNS" OUT="$OUT" LOGS="$LOGS" NETWORK="$START" PARTS=run FIRST="$FIRST"
    UPDATES="$TO" POINTS="$TO" OLD_POINTS="$TO" STEP="$STEP" DUELS="$DUELS" DEVICE="$DEVICE"
    WORKERS="$WORKERS" THREADS="$RUN_THREADS" SEED="$SEED" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON"
    NEW="$(IFS=,; echo "${trained[*]}")" MIRRORS_SHARE="$MIRRORS_SHARE"
  )
  if [ "$OURS" = 0 ]; then
    settings+=(SEVENTY_ONE=0 EARLIER= OLD_SHARE=0 DISTILL_REFERENCE= DISTILL_SECOND=)
  else
    settings+=(EARLIER="$earlier" OLD_SCALE=0.4 DISTILL_REFERENCE="$START" DISTILL_SECOND="$DISTILL_SECOND")
  fi
  env "${settings[@]}" bash "$(dirname "${BASH_SOURCE[0]}")/pool-batch.sh"
fi

# On the processor, PyTorch's default of a thread a core makes an evaluation several times
# slower, and far slower beside other work: the learning suite's 828 games a network on 207
# decks had not ended in nearly five hours (2026-12-08).
if [ "$DEVICE" = cpu ]; then
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$THREADS}
fi

# learning FILE NETWORK: the network on the learning suite against START.
learning() {
  local file=$1 network=$2
  mkdir -p "$(dirname "$file")"
  "${python[@]}" -m ygo_training evaluate-suite "$network" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$THREADS" --pool-slots "$SLOTS" \
    --seed "$SEED" --suite "$OUT/learn-suite.json" --output "$file.json.part" > /dev/null
  if failed "$file.json.part"; then
    echo "A case of $file failed: $file.json.part" >&2
    return 1
  fi
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" measure "* ]]; then
  if [ ! -f "$(checkpoint "$UPDATES")" ]; then
    echo "The run has not made its $UPDATES updates: $(checkpoint "$UPDATES") is missing" >&2
    exit 1
  fi
  for point in $POINTS; do
    mean=$RUNS/$RUN-mean/$point.pt
    if [ ! -f "$mean" ]; then
      kept=()
      for ((back = MEAN_KEPT - 1; back >= 0; back--)); do
        kept+=("$(checkpoint $((point - back * STEP)))")
      done
      mkdir -p "$(dirname "$mean")"
      "${python[@]}" tools/mean_checkpoint.py "${kept[@]}" --output "$mean"
    fi
  done
  if [ -n "$BESIDE" ]; then
    # The suite and START's games on it are BESIDE's: the same games.
    mkdir -p "$OUT/0"
    [ -f "$OUT/learn-suite.json" ] || cp "$BESIDE/learn-suite.json" "$OUT/learn-suite.json"
    [ -f "$OUT/0/learn.json" ] || cp "$BESIDE/0/learn.json" "$OUT/0/learn.json"
    "${python[@]}" - "$OUT/learn-suite.json" "$decks" << 'EOF'
import json
import sys
from pathlib import Path

suite, decks = sys.argv[1:3]
learners = sorted(case["learner"] for case in json.loads(Path(suite).read_text(encoding="utf8"))["cases"])
trained = sorted(name for name in Path(decks).read_text(encoding="utf8").split() if name.startswith("rd-"))
if learners != trained:
    sys.exit(f"{suite} is a suite of other decks than {decks}")
EOF
  fi
  if [ ! -f "$OUT/learn-suite.json" ]; then
    # An opponent is a list of the run the engine can play: rd-0215 at their commit 4bd2264
    # holds a card of their game's own, and every duel it met failed (2026-12-11).
    playable=$("${python[@]}" tools/rogue_duelist_decks.py playable "$LISTS")
    "${python[@]}" - "$decks" "$lists" "$DRAWN" "$SEED" "$OUT/learn-suite.json" "$playable" \
      << 'EOF'
import json
import random
import sys
from pathlib import Path

decks, lists, drawn, seed, output, playable = sys.argv[1:7]
named = lambda path: [l for l in Path(path).read_text(encoding="utf8").split() if l.startswith("rd-")]
trained, listed, plays = named(decks), named(lists), set(playable.split())
chance = random.Random(int(seed))
cases = []
for deck in trained:
    met = sorted(chance.sample([other for other in listed if other != deck and other in plays],
                               int(drawn)))
    cases.append({"name": f"{deck}-vs-each-checkpoint", "learner": deck, "opponent": ",".join(met),
                  "opponent_policy": "checkpoint", "games": 2})
suite = {"name": "rogue-duelist-learn", "primary": cases[0]["name"], "cases": cases}
Path(output).write_text(json.dumps(suite, indent=1) + "\n", encoding="utf8")
EOF
  fi
  cargo build --release
  for point in 0 $POINTS; do
    file=$OUT/$point/learn
    network=$START
    [ "$point" = 0 ] || network=$RUNS/$RUN-mean/$point.pt
    if [ ! -f "$file.json" ] || failed "$file.json"; then
      at_once "learn-$point" learning "$file" "$network"
    fi
  done
  all_done
  cp "$RUNS/$RUN/metrics.jsonl" "$OUT/$RUN.metrics.jsonl"
fi

# against FILE DECK NETWORK: the network with DECK against their AI with each of the decks
# their game fields; a game the AI could not finish is kept apart in the file.
against() {
  local file=$1 deck=$2 network=$3
  mkdir -p "$(dirname "$file")"
  "${python[@]}" tools/outside_duels.py play "$file.json.part" --bridge "$CLONE/tools/edopro_ai_bridge.mjs" \
    --node "$NODE" --checkpoint "$network" --decks "$LISTS/$deck.ydk" \
    --their-decks "${theirs[@]}" --games "$AI_GAMES" --seed "$SEED" \
    --threads "$AI_THREADS" > /dev/null
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" ai "* ]]; then
  if [ "$(git -C "$CLONE" rev-parse HEAD)" != "$begun" ]; then
    echo "The run's lists are their decks at $begun: $CLONE must be at it for their AI" >&2
    exit 1
  fi
  network=$RUNS/$RUN-mean/$last.pt
  if [ ! -f "$network" ]; then
    echo "Missing $network: the measure makes it" >&2
    exit 1
  fi
  if [ -n "$AI_DECKS" ]; then
    read -r -a fielded <<< "$AI_DECKS"
  else
    mapfile -t fielded < <("${python[@]}" tools/rogue_duelist_decks.py indexed "$CLONE" "$LISTS")
  fi
  printf '%s\n' "${fielded[@]}" > "$OUT/indexed.txt"
  if [ -n "$BESIDE" ]; then
    if ! cmp -s "$OUT/indexed.txt" "$BESIDE/indexed.txt"; then
      echo "$BESIDE played other decks against their AI" >&2
      exit 1
    fi
    # START's games against their AI are BESIDE's: the same deals.
    mkdir -p "$OUT/ai/start"
    for deck in "${fielded[@]}"; do
      [ -f "$OUT/ai/start/$deck.json" ] || cp "$BESIDE/ai/start/$deck.json" "$OUT/ai/start/$deck.json"
    done
  fi
  theirs=()
  for deck in "${fielded[@]}"; do
    theirs+=("$LISTS/$deck.ydk")
  done
  cargo build --release
  # Their AI and our networks on the processor: no MPS server.
  DEVICE=cpu
  for deck in "${fielded[@]}"; do
    [ -f "$OUT/ai/start/$deck.json" ] || at_once "ai-start-$deck" against "$OUT/ai/start/$deck" "$deck" "$START"
    [ -f "$OUT/ai/network/$deck.json" ] || at_once "ai-network-$deck" against "$OUT/ai/network/$deck" "$deck" "$network"
  done
  all_done
fi

# itself FILE DECK: their AI with DECK against itself with each of the decks their game fields.
itself() {
  local file=$1 deck=$2
  mkdir -p "$(dirname "$file")"
  "${python[@]}" tools/outside_duels.py play "$file.json.part" --bridge "$CLONE/tools/edopro_ai_bridge.mjs" \
    --node "$NODE" --itself --decks "$LISTS/$deck.ydk" \
    --their-decks "${theirs[@]}" --games "$AI_GAMES" --seed "$SEED" \
    --threads "$AI_THREADS" > /dev/null
  mv "$file.json.part" "$file.json"
  echo "$(date +%H:%M) $file"
}

if [[ " $PARTS " == *" itself "* ]]; then
  if [ "$(git -C "$CLONE" rev-parse HEAD)" != "$begun" ]; then
    echo "The run's lists are their decks at $begun: $CLONE must be at it for their AI" >&2
    exit 1
  fi
  if [ ! -f "$OUT/indexed.txt" ]; then
    echo "Missing $OUT/indexed.txt: the ai part writes it" >&2
    exit 1
  fi
  mapfile -t fielded < "$OUT/indexed.txt"
  theirs=()
  for deck in "${fielded[@]}"; do
    theirs+=("$LISTS/$deck.ydk")
  done
  cargo build --release
  DEVICE=cpu
  for deck in "${fielded[@]}"; do
    [ -f "$OUT/ai/itself/$deck.json" ] || at_once "ai-itself-$deck" itself "$OUT/ai/itself/$deck" "$deck"
  done
  all_done
fi

if [[ " $PARTS " == *" report "* ]]; then
  against=()
  [ -z "$BESIDE" ] || against=(--against "$BESIDE" --against-point "$BESIDE_POINT")
  "${python[@]}" tools/rogue_duelist_report.py "$OUT" --points "${POINTS// /,}" --run "$RUN" \
    --decks "$decks" "${against[@]}" | tee "$OUT/report.txt"
fi
