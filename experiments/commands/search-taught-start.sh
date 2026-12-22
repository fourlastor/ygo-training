#!/usr/bin/env bash
# A start taught by the search (experiments/2026-12-19-search-taught-start.md). Run from the
# repository root, a part a job of the queue; with STOP_FILE there, no chunk, run or ring
# begins, and a run asked stops at the end of its update and goes on from it when started again.
# PARTS names what is made, in its order:
#
# search. The teacher's searched games. The teacher (TEACHER, the entropy arm's learner at
# 16,000 updates) searched by the agreed screen (tools/network_search.py --screen) against itself
# held, among the lists of LISTS, each seat on any list as training draws its pairs, in chunks
# (CHUNKS): chunk K is GAMES games on the deals of seed BASE + K, the held-out chunk HELD_GAMES
# games on HELD_SEED. Game i of a chunk is dealt from its seed + 10,000 i, so chunks of seeds
# apart by less than 10,000 share no deal, nor any with the readings, whose seeds are 2012 and its
# multiples of 10,000 added. Each chunk's search, its games' records and its report into
# OUT/chunk-K (OUT/held): .json, .records.jsonl, .log, .txt. A chunk already made is not made
# again, so the chunks may be shared out between machines and a part stopped goes on where it was.
#
# trunk. A fresh network from the initial weights of SEED's run (`train --init-seed`) taught by
# the teacher in imitation-only updates (TRUNK): its distribution the target at every decision,
# the teacher at its first choice in both seats of every duel, DUELS duels an update among the
# lists, the value each game's result at four of its positions, each game seen once, at
# TAUGHT_RATE in minibatches of 256, as the champions' copies were taught. Made SPAN updates at a
# time, until the share of the teacher's first choices it takes on the update's new games, the
# mean of its last WINDOW updates, has risen by less than RISE over the WINDOW updates SPAN before
# them (each check a line of TRUNK/plateau.txt), or until MOST: then TRUNK/ended holds the updates
# it made, its last checkpoint the branches'.
#
# branches. From the trunk's last checkpoint, a branch for each name of NAMES, BRANCH_UPDATES
# updates on as the trunk was taught (BRANCHES/NAME, a checkpoint every BRANCH_STEP): `taught` on
# alone; `searched` with SEARCHED_DUELS of each update's duels the searched games of the chunks
# SEARCHED played again to their digests, each once, in their order (`train --searched-games`),
# their searched seat alone taught, the search's answer half the target where it left the first
# choice and its fresh worlds hold the lead; `replayed` the same games and seat uncorrected.
# With FROM=nothing they are the search imitation from nothing
# (experiments/2026-12-21-search-imitation-from-nothing.md): each begins from the initial weights
# of SEED's run, not from the trunk, and goes through the searched games PASSES times
# (`train --searched-passes`), in their order each time; `taught`, the teacher's own games from
# nothing, is then the trunk itself and is not made. BRANCH_NETWORK, options of `train`, then
# makes them another network than the trunk's 7M (experiments/2026-12-22-search-imitation-16m.md).
#
# measured. Each branch's last checkpoint at its first choice on the readings' suites, as the
# recipe's points are measured (from-nothing.sh's measure, one run), into
# READINGS/branches/NAME, to be read beside the teacher's own at 16,000 updates.
#
# gate. The reading before PPO: at each decision the search made in the held-out games, the
# teacher, the trunk's last checkpoint and each branch at GATE_POINTS of its updates asked from
# the position played again (tools/every_answer.py mistakes), into READINGS/gate/mistakes.json,
# refused where the teacher asked again leaves the search's first choice at more than APART of
# them; then at each point `searched` less `replayed` (the mark's pair), less `taught`,
# `replayed` less `taught` and each branch less the trunk, at the large mistakes (the search's
# answer BAR points or more ahead in its fresh worlds) and at the decisions it kept, the error
# clustered by game (READINGS/gate/told.txt). The same beside in games the branches were
# taught, the chunks TAUGHT_CHUNKS (READINGS/gate/chunk-K). The branches asked are GATE_NAMES;
# the networks BESIDE (LABEL=CHECKPOINT ...) are asked with them, told as BESIDE_PAIRS
# (ARM=CONTROL ...) after the gate's own pairs, then the pairs BETWEEN (ARM=CONTROL:OTHER=CONTROL
# ...), one pair's difference less the other's.
#
# rings. Each branch's last checkpoint, or for `teacher` the teacher, as the four runs of a ring
# at the recipe (experiments/commands/from-nothing.sh with START: the entropy bonus at ENTROPY,
# past selves drawing), RING_UPDATES updates of its learner (RINGS/NAME), a checkpoint every
# RING_STEP of a run's updates (a ring keeps its past selves where it may keep a checkpoint, and
# a branch of 40 updates begins its ring where 25 would not); then measured there as the
# recipe's points are, into READINGS/rings/NAME.
#
# along. The gate's reading along the rings, whatever their verdict: at each decision the search
# made in the held-out games, the learner of each ring (`taught`, `searched`, `teacher`) at
# RING_POINTS of its updates, the branches' last checkpoints, and the doubling's ring as far on
# from the teacher (TEACHER_RING, its learner the teacher at TEACHER_FROM updates), asked as the
# gate asks them (READINGS/along/mistakes.json); then each ring less its start, `searched`'s
# ring less `taught`'s and less the teacher's (READINGS/along/told.txt).
#
#   PARTS=search CHUNKS="0 1 2" THREADS=24 bash experiments/commands/search-taught-start.sh
#   PARTS=search CHUNKS=held THREADS=24 bash experiments/commands/search-taught-start.sh
#   PARTS=trunk THREADS=20 bash experiments/commands/search-taught-start.sh
#   PARTS="branches gate" NAMES="replayed searched" THREADS=20 bash experiments/commands/search-taught-start.sh
#   PARTS=branches FROM=nothing PASSES=32 NAMES=searched BRANCHES=... bash experiments/commands/search-taught-start.sh
#     (experiments/commands/search-imitation-from-nothing.sh gives the rest)
#   PARTS=rings NAMES="taught searched teacher" THREADS=20 bash experiments/commands/search-taught-start.sh
#   PARTS=along bash experiments/commands/search-taught-start.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PARTS=${PARTS:-search}
CHUNKS=${CHUNKS:-}
TEACHER=${TEACHER:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-03999.pt}
LISTS=${LISTS:-data/decks/tournament-lists-2011}
OUT=${OUT:-runs/gen-3/search-taught/searches}
GAMES=${GAMES:-1000}
BASE=${BASE:-7100}
HELD_SEED=${HELD_SEED:-7199}
HELD_GAMES=${HELD_GAMES:-1028}
THREADS=${THREADS:-24}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-.venv/bin/python}
# The students.
TRUNK=${TRUNK:-runs/gen-3/search-taught/trunk}
BRANCHES=${BRANCHES:-runs/gen-3/search-taught/branches}
RINGS=${RINGS:-runs/gen-3/search-taught/rings}
NAMES=${NAMES:-taught replayed searched}
DEVICE=${DEVICE:-cuda}
SEED=${SEED:-2016}
DUELS=${DUELS:-520}
WORKERS=${WORKERS:-24}
TAUGHT_RATE=${TAUGHT_RATE:-3e-4}
SPAN=${SPAN:-200}
WINDOW=${WINDOW:-100}
RISE=${RISE:-0.005}
MOST=${MOST:-4000}
BRANCH_UPDATES=${BRANCH_UPDATES:-40}
BRANCH_STEP=${BRANCH_STEP:-5}
SEARCHED_DUELS=${SEARCHED_DUELS:-500}
SEARCHED=${SEARCHED:-$(seq -s ' ' 0 19)}
GATE_POINTS=${GATE_POINTS:-10 20 $BRANCH_UPDATES}
# The gate beside in games the branches were taught: the first chunk and the last.
TAUGHT_CHUNKS=${TAUGHT_CHUNKS:-0 19}
# Where the branches begin, the trunk's last checkpoint or nothing, and how many times they go
# through the searched games.
FROM=${FROM:-trunk}
PASSES=${PASSES:-1}
# The options of `train` that make the network of a branch begun from nothing (none: the 7M).
BRANCH_NETWORK=${BRANCH_NETWORK:-}
# The branches the gate asks, and the networks asked beside them with the pairs they are told in.
GATE_NAMES=${GATE_NAMES:-taught replayed searched}
BESIDE=${BESIDE:-}
BESIDE_PAIRS=${BESIDE_PAIRS:-}
BETWEEN=${BETWEEN:-}
# The share of the decisions at which the teacher asked again may leave the search's first
# choice (a near tie read on another machine): past it, the positions are not the search's.
APART=${APART:-0.005}
BAR=${BAR:-10}
READINGS=${READINGS:-analysis/gen-3/search-taught}
RING_UPDATES=${RING_UPDATES:-4000}
RING_STEP=${RING_STEP:-5}
ENTROPY=${ENTROPY:-0.03}
# The reading along the rings: their learners at these points, and the doubling's ring, its
# learner the teacher at TEACHER_FROM updates, as far on from it.
RING_POINTS=${RING_POINTS:-500 1000 2000 $RING_UPDATES}
TEACHER_RING=${TEACHER_RING:-runs/gen-3/from-nothing/recipe-32000/seed-2016}
TEACHER_FROM=${TEACHER_FROM:-16000}
# Named as the batches name them; no duel is played against them (every duel is the teacher's
# against itself).
OPPONENTS=${OPPONENTS:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}

[ -f "$TEACHER" ] || { echo "No teacher $TEACHER" >&2; exit 1; }
[ -d "$LISTS" ] || { echo "No folder of lists $LISTS" >&2; exit 1; }
lists=$(cd "$LISTS" && pwd)
YGO_EXTRA_DECKS=$lists${YGO_EXTRA_DECKS:+:$YGO_EXTRA_DECKS}
export YGO_EXTRA_DECKS
decks=$(cd "$LISTS" && ls tl-*.ydk | sed 's/\.ydk$//' | paste -sd, -)
# The pool's slots for an update's duels at once over THREADS threads, an even number.
slots=$(((((DUELS + THREADS - 1) / THREADS + 1) / 2) * 2))
if ((SPAN % BRANCH_STEP || BRANCH_UPDATES % BRANCH_STEP || MOST % SPAN || WINDOW > SPAN)); then
  echo "BRANCH_STEP ($BRANCH_STEP) divides SPAN ($SPAN) and BRANCH_UPDATES ($BRANCH_UPDATES)," \
    "SPAN divides MOST ($MOST), WINDOW ($WINDOW) is SPAN at most" >&2
  exit 1
fi
case $FROM in
  trunk | nothing) ;;
  *)
    echo "The branches begin from the trunk or from nothing (FROM), not $FROM" >&2
    exit 2
    ;;
esac
[[ "$PASSES" =~ ^[1-9][0-9]*$ ]] || { echo "PASSES is 1 or more, not $PASSES" >&2; exit 2; }
if [ "$FROM" != nothing ] && [ -n "$BRANCH_NETWORK" ]; then
  echo "A branch from the trunk is the trunk's network: BRANCH_NETWORK is given FROM=nothing" >&2
  exit 2
fi

asked() {
  [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]
}

# search CHUNK: the chunk's search, made where it is not there.
search() {
  local chunk=$1 seed games at
  if [ "$chunk" = held ]; then
    seed=$HELD_SEED
    games=$HELD_GAMES
    at=$OUT/held
  else
    [[ "$chunk" =~ ^[0-9]+$ ]] || { echo "A chunk is a number or held, not $chunk" >&2; exit 2; }
    seed=$((BASE + chunk))
    games=$GAMES
    at=$OUT/chunk-$chunk
    if [ "$seed" = "$HELD_SEED" ]; then
      echo "Chunk $chunk would be dealt as the held-out chunk is" >&2
      exit 2
    fi
  fi
  mkdir -p "$OUT"
  if [ ! -f "$at.json" ]; then
    echo "$(date '+%H:%M') searching $at: $games games among the lists, seed $seed"
    nice -n 19 "$PYTHON" tools/network_search.py play "$at.json.part" --checkpoint "$TEACHER" \
      --opponent "$TEACHER" --lists "$LISTS" --games "$games" --seed "$seed" \
      --threads "$THREADS" --records "$at.records.jsonl" --screen > "$at.log" 2>&1
    mv "$at.json.part" "$at.json"
  fi
  "$PYTHON" tools/network_search.py report "$at.json" > "$at.txt"
  echo "$(date '+%H:%M') $at searched: $at.txt"
}

# made RUN: the updates RUN has made since it began, 0 where it has no checkpoint.
made() {
  local found origin
  found=$(ls "$1"/checkpoints/model-*.pt 2> /dev/null | sort | tail -1)
  if [ -z "$found" ]; then
    echo 0
    return
  fi
  origin=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$1/run.json")
  echo $((10#$(basename "$found" .pt | sed 's/^model-//') - origin + 1))
}

# checkpoint RUN UPDATES: RUN's checkpoint after UPDATES updates of its own.
checkpoint() {
  local origin
  origin=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$1/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$1" $((origin + $2 - 1))
}

# taught RUN KEPT UPDATES BEGIN... [-- ALWAYS...]: RUN taught by the teacher to UPDATES updates
# of its own, from where it stands, a checkpoint every KEPT; the BEGIN options begin it where it
# has none, the ALWAYS options are given at every launch (a branch's searched games: the trainer
# refuses a run continued without them).
taught() {
  local run=$1 kept=$2 updates=$3 done first=() always=() stop=()
  shift 3
  while (($#)) && [ "$1" != -- ]; do
    first+=("$1")
    shift
  done
  (($# == 0)) || shift
  always=("$@")
  done=$(made "$run")
  ((done < updates)) || return 0
  ((done == 0)) || first=(--continue)
  [ -z "$STOP_FILE" ] || stop=(--stop-file "$STOP_FILE")
  mkdir -p "$run"
  echo "$(date '+%H:%M') $run: $done updates made, to $updates"
  "$PYTHON" -m ygo_training train --device "$DEVICE" --run "$run" --learner "$decks" \
    --opponents "$OPPONENTS" --duels "$DUELS" --self-play-duels "$DUELS" --self-play-pairs all \
    --eval-every 0 --seed "$SEED" --training-seed "$SEED" --workers "$WORKERS" --ppo-epochs 1 \
    --duels-in-flight 0 --minibatch 256 --learning-rate "$TAUGHT_RATE" --inference-graphs 0 \
    --pool-groups 2 --pool-threads "$THREADS" --pool-slots "$slots" \
    --imitation-only-updates 1000000 --imitation-value-weight 0.5 --imitation-value-positions 4 \
    --imitation-teacher "$TEACHER" --imitation-teacher-targets distribution \
    --keep-checkpoints "$kept" "${stop[@]}" "${first[@]}" "${always[@]}" \
    --updates $((updates - done)) < /dev/null >> "$run/train.log" 2>&1
}

# risen: the trunk's share of the teacher's first choices, the mean of its last WINDOW updates
# less that of the WINDOW updates SPAN before them, a line of TRUNK/plateau.txt; 0 where it rose
# by less than RISE, 3 where it did not, anything else a check that failed.
risen() {
  "$PYTHON" - "$TRUNK" "$SPAN" "$WINDOW" "$RISE" << 'EOF'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
span, window, rise = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
agreement = {}
for line in (run / "metrics.jsonl").read_text(encoding="utf8").splitlines():
    record = json.loads(line)
    if "imitation_model_teacher_agreement" in record:
        agreement[int(record["version"])] = float(record["imitation_model_teacher_agreement"])
last = max(agreement)


def mean(first: int) -> float:
    found = [agreement[version] for version in range(first, first + window) if version in agreement]
    if len(found) < window // 2:
        raise SystemExit(f"{len(found)} of the {window} updates from {first} told their agreement")
    return sum(found) / len(found)


now, before = mean(last - window + 1), mean(last - span - window + 1)
line = (
    f"{last + 1} updates: {now:.4f} of the teacher's first choices over the last {window}, "
    f"{before:.4f} {span} before, risen {now - before:+.4f} "
    f"({'under' if now - before < rise else 'not under'} {rise})"
)
with (run / "plateau.txt").open("a", encoding="utf8") as told:
    told.write(line + "\n")
print(line)
raise SystemExit(0 if now - before < rise else 3)
EOF
}

trunk() {
  local done verdict
  while [ ! -f "$TRUNK/ended" ]; do
    done=$(made "$TRUNK")
    verdict=3
    if ((done >= MOST)); then
      verdict=0
    elif ((done % SPAN == 0 && done >= SPAN + WINDOW)); then
      risen && verdict=0 || verdict=$?
    fi
    case $verdict in
      0)
        echo "$done" > "$TRUNK/ended"
        break
        ;;
      3) ;;
      *)
        echo "The check of the trunk's agreement failed ($verdict) at $done updates" >&2
        exit 1
        ;;
    esac
    if asked; then
      echo "$(date '+%H:%M') Asked to stop ($STOP_FILE): the trunk stands at $done updates"
      return 0
    fi
    taught "$TRUNK" "$SPAN" $((done - done % SPAN + SPAN)) --init-seed "$SEED"
    if (($(made "$TRUNK") % SPAN)); then
      echo "$(date '+%H:%M') The trunk stopped at $(made "$TRUNK") updates"
      return 0
    fi
  done
  echo "$(date '+%H:%M') The trunk ended at $(cat "$TRUNK/ended") updates:" \
    "$(checkpoint "$TRUNK" "$(cat "$TRUNK/ended")")"
}

# branch NAME: the branch from the trunk's last checkpoint, or from nothing (FROM=nothing).
branch() {
  local name=$1 begin=() searched=() network=() chunk
  if [ "$FROM" = nothing ]; then
    if [ "$name" = taught ]; then
      echo "From nothing, taught is the trunk itself: a branch is replayed or searched" >&2
      exit 2
    fi
    begin=(--init-seed "$SEED")
  else
    [ -f "$TRUNK/ended" ] || { echo "The trunk has not ended (no $TRUNK/ended)" >&2; exit 1; }
    begin=(--resume "$(checkpoint "$TRUNK" "$(cat "$TRUNK/ended")")"
      --resume-learning-rate "$TAUGHT_RATE")
  fi
  case $name in
    taught) ;;
    replayed | searched)
      for chunk in $SEARCHED; do
        [ -f "$OUT/chunk-$chunk.json" ] || { echo "No search $OUT/chunk-$chunk.json" >&2; exit 1; }
        searched+=("$OUT/chunk-$chunk.json")
      done
      searched=(--searched-games "${searched[@]}" --searched-duels "$SEARCHED_DUELS"
        --searched-passes "$PASSES")
      # The same games and seat uncorrected: no lead reaches 2, a chance leads by 1 at most.
      [ "$name" = searched ] || searched+=(--searched-lead 2)
      ;;
    *)
      echo "A branch is taught, replayed or searched, not $name" >&2
      exit 2
      ;;
  esac
  if asked; then
    echo "$(date '+%H:%M') Asked to stop ($STOP_FILE): the branch $name does not go on"
    return 0
  fi
  # The network's options too at every launch: the trainer refuses to go on from a checkpoint of
  # other widths than it is told.
  read -ra network <<< "$BRANCH_NETWORK"
  taught "$BRANCHES/$name" "$BRANCH_STEP" "$BRANCH_UPDATES" "${begin[@]}" -- "${searched[@]}" \
    "${network[@]}"
}

# answers SEARCH AT: at each decision of the search SEARCH, the teacher and the caller's
# `networks` asked from the position played again (AT/mistakes.json), refused where the teacher
# asked again leaves the search's first choice at more than APART of them, or where they were
# asked before a network it holds was made; then the caller's `pairs`, and the pairs BETWEEN, told
# (AT/told.txt).
answers() {
  local search=$1 at=$2 network between=() two
  for two in $BETWEEN; do
    between+=(--between "$two")
  done
  mkdir -p "$at"
  if [ -f "$at/mistakes.json" ]; then
    for network in "${networks[@]}"; do
      if [ "${network#*=}" -nt "$at/mistakes.json" ]; then
        echo "$at/mistakes.json was asked before ${network#*=} was made: remove it to ask again" >&2
        exit 1
      fi
    done
  else
    "$PYTHON" tools/every_answer.py mistakes "$search" --start "$TEACHER" "${networks[@]}" \
      --to "$at/mistakes.json.part" --device "$DEVICE"
    mv "$at/mistakes.json.part" "$at/mistakes.json"
  fi
  "$PYTHON" - "$at/mistakes.json" "$APART" "$TEACHER" "${networks[@]}" << 'EOF'
import json
import sys
from pathlib import Path

found = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
most = float(sys.argv[2])
given = dict(network.split("=", 1) for network in sys.argv[4:])
given["start"] = str(Path(sys.argv[3]))
if found["networks"] != given:
    raise SystemExit(f"{sys.argv[1]} asked other networks: remove it to ask these")
apart, decisions = found["start_apart"], len(found["decisions"])
if apart > most * decisions:
    raise SystemExit(
        f"{sys.argv[1]}: the teacher asked again leaves the first choice of the search at {apart} "
        f"of {decisions} decisions, more than {most:g} of them: not the positions searched"
    )
EOF
  "$PYTHON" tools/every_answer.py told "$at/mistakes.json" "${pairs[@]}" --bar "$BAR" \
    "${between[@]}" > "$at/told.txt"
  cat "$at/told.txt"
}

# named NAME: whether the gate asks the branch NAME (GATE_NAMES).
named() {
  [[ " $GATE_NAMES " == *" $1 "* ]]
}

gate() {
  local networks=() pairs=() point name network chunk
  [ -f "$OUT/held.json" ] || { echo "No held-out search $OUT/held.json" >&2; exit 1; }
  [ -f "$TRUNK/ended" ] || { echo "The trunk has not ended (no $TRUNK/ended)" >&2; exit 1; }
  networks=("trunk=$(checkpoint "$TRUNK" "$(cat "$TRUNK/ended")")")
  for point in $GATE_POINTS; do
    for name in $GATE_NAMES; do
      networks+=("$name-$point=$(checkpoint "$BRANCHES/$name" "$point")")
    done
    # The mark's pair first: what the corrections teach, the same games and seat without them.
    if named searched && named replayed; then
      pairs+=("searched-$point=replayed-$point")
    fi
    if named taught && named searched; then
      pairs+=("searched-$point=taught-$point")
    fi
    if named taught && named replayed; then
      pairs+=("replayed-$point=taught-$point")
    fi
    for name in $GATE_NAMES; do
      pairs+=("$name-$point=trunk")
    done
  done
  # Beside: networks asked at the same decisions, told in the pairs given for them.
  for network in $BESIDE; do
    networks+=("$network")
  done
  for network in $BESIDE_PAIRS; do
    pairs+=("$network")
  done
  for network in "${networks[@]}"; do
    [ -f "${network#*=}" ] || { echo "No checkpoint ${network#*=} (${network%%=*})" >&2; exit 1; }
  done
  answers "$OUT/held.json" "$READINGS/gate"
  # Beside, in games the branches were taught: whether `searched` took on the corrections it was
  # shown, apart from whether they carry over to games it never saw.
  for chunk in $TAUGHT_CHUNKS; do
    [ -f "$OUT/chunk-$chunk.json" ] || { echo "No search $OUT/chunk-$chunk.json" >&2; exit 1; }
    answers "$OUT/chunk-$chunk.json" "$READINGS/gate/chunk-$chunk"
  done
}

# measured NAME: the branch's last checkpoint measured.
measured() {
  local name=$1
  [ -f "$(checkpoint "$BRANCHES/$name" "$BRANCH_UPDATES" 2> /dev/null || echo none)" ] || {
    echo "The branch $name has not made its $BRANCH_UPDATES updates" >&2
    exit 1
  }
  env PARTS=measure OF=1 SEED="$SEED" LAST="$BRANCH_UPDATES" POINTS="$BRANCH_UPDATES" \
    STEP="$BRANCH_STEP" RUN="$BRANCHES/$name" OUT="$READINGS/branches/$name" \
    LOGS="$READINGS/branches/$name/logs" LISTS="$lists" THREADS="$THREADS" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash experiments/commands/from-nothing.sh
}

# ring NAME: the ring from the branch's last checkpoint, or for `teacher` from the teacher.
ring() {
  local name=$1 start=$TEACHER
  if [ "$name" != teacher ]; then
    start=$(checkpoint "$BRANCHES/$name" "$BRANCH_UPDATES" 2> /dev/null || true)
    [ -n "$start" ] && [ -f "$start" ] || {
      echo "The branch $name has not made its $BRANCH_UPDATES updates" >&2
      exit 1
    }
  fi
  env PARTS="run measure" SEED="$SEED" LAST="$RING_UPDATES" POINTS="$RING_UPDATES" \
    STEP="$RING_STEP" START="$start" NETWORK="--entropy-coefficient $ENTROPY" RUN="$RINGS/$name" \
    OUT="$READINGS/rings/$name" LOGS="$READINGS/rings/$name/logs" LISTS="$lists" \
    THREADS="$THREADS" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" \
    bash experiments/commands/from-nothing.sh
}

# learned RING POINT: the checkpoint of RING's learner, its last run, after POINT updates of the
# learner, its runs making them side by side (as from-nothing.sh counts them).
learned() {
  local ring=$1 point=$2 runs origin
  runs=$(find "$ring" -mindepth 1 -maxdepth 1 -type d -name 'r[0-9]*' 2> /dev/null | wc -l)
  if ((runs == 0 || point % runs)); then
    echo "No ring at $ring, or $point updates of its learner not made by its $runs runs alike" >&2
    exit 1
  fi
  origin=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
    "$ring/r$((runs - 1))/run.json")
  printf '%s/checkpoints/model-%05d.pt' "$ring/r$((runs - 1))" $((origin + point / runs - 1))
}

# along: the gate's reading along the rings.
along() {
  local networks=() pairs=() point name network teacher
  [ -f "$OUT/held.json" ] || { echo "No held-out search $OUT/held.json" >&2; exit 1; }
  teacher=$(learned "$TEACHER_RING" "$TEACHER_FROM")
  cmp -s "$teacher" "$TEACHER" || {
    echo "The learner of $TEACHER_RING at $TEACHER_FROM ($teacher) is not the teacher $TEACHER" >&2
    exit 1
  }
  for name in taught searched; do
    networks+=("$name-$BRANCH_UPDATES=$(checkpoint "$BRANCHES/$name" "$BRANCH_UPDATES")")
  done
  for point in $RING_POINTS; do
    for name in taught searched teacher; do
      networks+=("$name-ring-$point=$(learned "$RINGS/$name" "$point")")
    done
    networks+=("doubling-$point=$(learned "$TEACHER_RING" $((TEACHER_FROM + point)))")
  done
  for network in "${networks[@]}"; do
    [ -f "${network#*=}" ] || { echo "No checkpoint ${network#*=} (${network%%=*})" >&2; exit 1; }
  done
  # Each ring less its start, then `searched`'s ring less `taught`'s and less the teacher's.
  for name in searched taught; do
    for point in $RING_POINTS; do
      pairs+=("$name-ring-$point=$name-$BRANCH_UPDATES")
    done
  done
  for name in teacher-ring doubling; do
    for point in $RING_POINTS; do
      pairs+=("$name-$point=start")
    done
  done
  for name in taught teacher; do
    for point in $RING_POINTS; do
      pairs+=("searched-ring-$point=$name-ring-$point")
    done
  done
  answers "$OUT/held.json" "$READINGS/along"
}

for part in $PARTS; do
  case $part in
    search)
      [ -n "$CHUNKS" ] || { echo "CHUNKS, the chunks searched: numbers from 0, or held" >&2; exit 2; }
      for chunk in $CHUNKS; do
        if asked; then
          echo "$(date '+%H:%M') Asked to stop ($STOP_FILE): chunk $chunk does not begin"
          exit 0
        fi
        search "$chunk"
      done
      ;;
    trunk) trunk ;;
    branches) for name in $NAMES; do branch "$name"; done ;;
    measured) for name in $NAMES; do measured "$name"; done ;;
    gate) gate ;;
    rings) for name in $NAMES; do ring "$name"; done ;;
    along) along ;;
    *)
      echo "A part is search, trunk, branches, measured, gate, rings or along, not $part" >&2
      exit 2
      ;;
  esac
done
