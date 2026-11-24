#!/usr/bin/env bash
# Champions made on a second machine while it is free, started and stopped on request
# (2026-11-19): the development machine beside the CUDA machine. They are the champions
# of experiments/commands/cluster-champions.sh (the `clusters` arm, POINTS updates), made
# AT_ONCE at a time through MPS from WORKTREE, a checkout of its own at the commit set
# up, so that what is edited in this one meanwhile never reaches them. Each champion
# made is brought to the CUDA machine (TO), into INBOX beside its checkout, for a job of
# its queue to take in and measure (experiments/commands/import-champions.sh).
#
#   bash tools/second_machine.sh setup COMMIT  WORKTREE at COMMIT, built
#   bash tools/second_machine.sh start         the champions of DECKS, in the background
#   bash tools/second_machine.sh stop          each training stops once the update it is
#                                              making is made; waits for them unless
#                                              --no-wait
#   bash tools/second_machine.sh status        what goes, and each deck's champion
#   bash tools/second_machine.sh send          the champions made, brought to INBOX
#
# DECKS (STATE/decks.txt unless named) lists the decks, one a line, in the order they
# begin; a line beginning with # is passed over. STATE/settings holds the machine's own
# settings (AT_ONCE=3, THREADS=8, ...), one a line. The list is read when the champions
# start: a deck added or taken out is made or not from the next start. A stop costs
# nothing made: each training ends after its update with its checkpoint written, and
# goes on from it at the next start (`train --stop-file`). What a start, a stop and the
# runs write is in STATE/log and STATE/logs.
#
# The worktree's submodules are filled from this checkout's, through the network not at
# all, its build and environment its own (cargo build, uv sync --offline, the environment
# made for the card: environment below). The commit is one with the CUDA machine's pins
# and trainer, so that a champion made here is one made there.
set -euo pipefail
MAIN=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORKTREE=${WORKTREE:-$(dirname "$MAIN")/ygo-second}
STATE=${STATE:-$WORKTREE/runs/second-machine}
# The machine's own settings, as lines VARIABLE=value (AT_ONCE=3, THREADS=8 for a card
# that holds three), read before the defaults below; what the command line names wins.
if [ -f "$STATE/settings" ]; then
  while IFS='=' read -r name value; do
    [[ "$name" =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    [ -n "${!name+set}" ] || export "$name=$value"
  done < "$STATE/settings"
fi
DECKS=${DECKS:-$STATE/decks.txt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
RUNS=${RUNS:-runs/cluster-champions}
DEVICE=${DEVICE:-cuda}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
POINTS=${POINTS:-960}
UPDATES=${UPDATES:-$POINTS}
FIRST=${FIRST:-82800}
# The network the champions begin from, linked into the worktree from this checkout and
# held to the CUDA machine's (TO's CHECKOUT) by its checksum at setup.
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CHECKOUT=${CHECKOUT:-ygo-training/ygo}
# The worktree's own environment runs them, as it is: `uv run` would first make it the
# lock's again, and an environment changed for a card (a build of PyTorch for an older
# CUDA, for an older card) would not be the one that trains.
PYTHON=${PYTHON:-$WORKTREE/.venv/bin/python}
# TO is what ssh is given to reach the CUDA machine, INBOX the folder there (from its
# home) the champions are brought to; with TO empty, INBOX is a folder of this machine.
TO=${TO-daniele@luna}
INBOX=${INBOX:-ygo-training/inbox}

# running: whether the champions are being made (STATE/pid names a process that goes).
running() {
  [ -f "$STATE/pid" ] && kill -0 "$(cat "$STATE/pid")" 2> /dev/null
}

# listed: the decks of DECKS, one a line.
listed() {
  [ -f "$DECKS" ] || return 0
  grep -v '^[[:space:]]*\(#\|$\)' "$DECKS" | awk '{print $1}'
}

# made DECK: the update its champion has made, from its latest checkpoint (0: none).
made() {
  local latest
  latest=$(ls "$WORKTREE/$RUNS/$1-clusters/checkpoints/" 2> /dev/null | grep -E '^model-[0-9]+\.pt$' \
    | sort | tail -1)
  if [ -z "$latest" ]; then
    echo 0
  else
    latest=${latest#model-}
    echo $((10#${latest%.pt} - FIRST + 1))
  fi
}

# files DECK: what is brought of a champion made, from the worktree.
files() {
  local final
  final=$(printf 'model-%05d.pt' $((FIRST + POINTS - 1)))
  echo "$RUNS/$1-clusters-mean/$POINTS.pt $RUNS/$1-clusters/checkpoints/$final"
  echo "$RUNS/$1-clusters/run.json $RUNS/$1-clusters/metrics.jsonl $RUNS/$1-clusters.weights.json"
  [ ! -f "$WORKTREE/$RUNS/$1-clusters/failed-duels.jsonl" ] || echo "$RUNS/$1-clusters/failed-duels.jsonl"
}

# at COMMAND: COMMAND run in INBOX, there. Its input is none (ssh -n): ssh would
# otherwise read what the loop around it reads, send's list of decks, and the loop would
# end after the first deck.
at() {
  if [ -z "$TO" ]; then
    mkdir -p "$INBOX" && (cd "$INBOX" && bash -c "$1" < /dev/null)
  else
    # shellcheck disable=SC2029
    ssh -n -o BatchMode=yes "$TO" "mkdir -p $INBOX && cd $INBOX && $1"
  fi
}

# environment: the worktree's Python environment made the lock's for the card it runs on,
# and checked by an operation on the card. The lock's PyTorch (CUDA 13) runs from compute
# capability 7.5. An older card (the GTX 1060, 6.1) needs a build of PyTorch for an older
# CUDA put in the environment by hand (2.13.0+cu126, 2026-11-19), and a sync would keep
# that build, which uv takes for the lock's 2.13.0, but swap the CUDA libraries it loads
# for the lock's: on such a card the environment is left as it is. On a newer card a
# build with a local label (+cu126) is the lock's again only once reinstalled, and every
# package with it: the CUDA 12 libraries that build brought wrote over files of the
# lock's CUDA 13 ones (cuDNN, NCCL), and their removal takes those files away
# (2026-11-24, the RTX 5070: libcudnn.so.9 gone once PyTorch alone was reinstalled).
environment() {
  local capability="" older="" installed=""
  if [ "$DEVICE" = cuda ]; then
    capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
    if awk -v capability="$capability" 'BEGIN { exit !(capability < 7.5) }'; then
      older=yes
    fi
  fi
  if [ -n "$older" ] && [ -x "$PYTHON" ]; then
    echo "A card of compute capability $capability: the environment is left as it is"
  else
    if [ -x "$PYTHON" ]; then
      installed=$("$PYTHON" -c 'from importlib.metadata import version; print(version("torch"))' \
        2> /dev/null || true)
    fi
    if [[ "$installed" == *+* ]]; then
      uv sync --frozen --offline --reinstall
    else
      uv sync --frozen --offline
    fi
  fi
  [ "$DEVICE" = cuda ] || return 0
  if ! "$PYTHON" -c '
import torch
x = torch.ones(4, device="cuda")
assert (x @ x).item() == 4
print("PyTorch", torch.__version__, "runs on the", torch.cuda.get_device_name())'; then
    echo "The PyTorch of $PYTHON does not run on this card (compute capability $capability)" >&2
    if [ -n "$older" ]; then
      echo "Put a build of PyTorch for an older CUDA in it (2.13.0+cu126 for the GTX 1060)" >&2
    else
      echo "Every package of it reinstalled may mend it: uv sync --frozen --offline --reinstall, in $WORKTREE" >&2
    fi
    exit 1
  fi
}

setup() {
  local commit=${1:?setup COMMIT: the commit the CUDA machine makes its champions at}
  if running; then
    echo "The champions are being made: stop them first" >&2
    exit 1
  fi
  if [ ! -d "$WORKTREE" ]; then
    git -C "$MAIN" worktree add --detach "$WORKTREE" "$commit"
  else
    git -C "$WORKTREE" checkout --detach "$commit"
  fi
  # The submodules from this checkout's, at the commit's pins: each address of
  # .gitmodules read as this checkout's copy, for this command alone.
  local policies=$MAIN/native/ygo-policies
  GIT_CONFIG_COUNT=7 \
    GIT_CONFIG_KEY_0=protocol.file.allow GIT_CONFIG_VALUE_0=always \
    GIT_CONFIG_KEY_1="url.$policies.insteadOf" \
    GIT_CONFIG_VALUE_1=https://github.com/fourlastor/ygo-policies \
    GIT_CONFIG_KEY_2="url.$MAIN/native/ygo-model-input.insteadOf" \
    GIT_CONFIG_VALUE_2=https://github.com/fourlastor/ygo-model-input \
    GIT_CONFIG_KEY_3="url.$policies/vendor/ocgcore.insteadOf" \
    GIT_CONFIG_VALUE_3=https://github.com/fourlastor/ygopro-core.git \
    GIT_CONFIG_KEY_4="url.$policies/vendor/CardScripts.insteadOf" \
    GIT_CONFIG_VALUE_4=https://github.com/ProjectIgnis/CardScripts.git \
    GIT_CONFIG_KEY_5="url.$policies/vendor/BabelCdb.insteadOf" \
    GIT_CONFIG_VALUE_5=https://github.com/ProjectIgnis/BabelCdb.git \
    GIT_CONFIG_KEY_6="url.$policies/vendor/ocgcore/lua/src.insteadOf" \
    GIT_CONFIG_VALUE_6=https://github.com/lua/lua/ \
    git -C "$WORKTREE" submodule update --init --recursive
  (
    cd "$WORKTREE"
    nice cargo build --release
    environment
  )
  local file here there
  for file in "$START" "$START.json"; do
    [ -f "$MAIN/$file" ] || continue
    mkdir -p "$(dirname "$WORKTREE/$file")"
    ln -sfn "$MAIN/$file" "$WORKTREE/$file"
  done
  if [ -n "$TO" ]; then
    here=$(sha256sum < "$MAIN/$START")
    # shellcheck disable=SC2029
    there=$(ssh -n -o BatchMode=yes "$TO" "sha256sum < $CHECKOUT/$START")
    if [ "$here" != "$there" ]; then
      echo "$START here is not the CUDA machine's" >&2
      exit 1
    fi
  fi
  mkdir -p "$STATE"
  echo "$WORKTREE at $(git -C "$WORKTREE" rev-parse --short HEAD), built, $START linked"
}

start() {
  local waited=0
  if [ ! -f "$WORKTREE/target/release/libygo_env.so" ] || [ ! -f "$WORKTREE/$START" ]; then
    echo "No worktree built at $WORKTREE: setup COMMIT makes it" >&2
    exit 1
  fi
  if running; then
    echo "The champions are being made already (status says how far)"
    return 0
  fi
  if [ -z "$(listed)" ]; then
    echo "No deck listed in $DECKS" >&2
    exit 1
  fi
  mkdir -p "$STATE"
  rm -f "$STATE/stop" "$STATE/pid"
  # The worktree's own copy runs them, at its commit, apart from this terminal; it
  # names itself in STATE/pid.
  setsid nohup bash "$WORKTREE/tools/second_machine.sh" run >> "$STATE/log" 2>&1 < /dev/null &
  while [ ! -f "$STATE/pid" ] && ((waited < 20)); do
    sleep 0.5
    waited=$((waited + 1))
  done
  if ! running; then
    echo "It did not begin: $STATE/log says why" >&2
    tail -n 5 "$STATE/log" >&2
    exit 1
  fi
  echo "Started: $(listed | wc -l) decks listed, $AT_ONCE at a time. stop ends each training"
  echo "once the update it is making is made; status says how far (the log: $STATE/log)"
}

stop() {
  if ! running; then
    rm -f "$STATE/stop"
    echo "Nothing is being made"
    return 0
  fi
  touch "$STATE/stop"
  echo "Asked to stop: each training ends once the update it is making is made, and no other begins"
  [ "${1:-}" != --no-wait ] || return 0
  while running; do
    printf '\r%s %s trainings going ' "$(date +%T)" \
      "$(pgrep -fc "bin/python3? -m ygo_training train .*$STATE/stop" || true)"
    sleep 5
  done
  printf '\n%s Stopped: the card is free; start goes on from where they stood\n' "$(date +%T)"
}

status() {
  local deck at sent=0 made_count=0 going=0 waiting=0
  if running; then
    if [ -e "$STATE/stop" ]; then
      echo "Stopping: the trainings end once their updates are made"
    else
      echo "Being made ($(git -C "$WORKTREE" rev-parse --short HEAD))"
    fi
  else
    echo "Not going"
  fi
  while read -r deck; do
    at=$(made "$deck")
    if [ -e "$STATE/sent/$deck" ]; then
      sent=$((sent + 1))
    elif [ -f "$WORKTREE/$RUNS/$deck-clusters-mean/$POINTS.pt" ]; then
      made_count=$((made_count + 1))
      echo "  $deck: made, not yet sent"
    elif ((at > 0)); then
      going=$((going + 1))
      echo "  $deck: $at of $UPDATES updates"
    elif pgrep -f "ygo_training train .*--run $RUNS/$deck-clusters( |\$)" > /dev/null; then
      # Its training goes, its first checkpoint not yet written: some 30 to 60 s after a
      # start on the GTX 1060, three at once.
      going=$((going + 1))
      echo "  $deck: begun, its first update not yet made"
    else
      waiting=$((waiting + 1))
    fi
  done < <(listed)
  echo "$sent sent, $made_count made and not sent, $going begun, $waiting not begun"
}

send() {
  local deck list mine theirs
  mkdir -p "$STATE/sent"
  while read -r deck; do
    [ ! -e "$STATE/sent/$deck" ] || continue
    [ -f "$WORKTREE/$RUNS/$deck-clusters-mean/$POINTS.pt" ] || continue
    list=$(files "$deck" | tr '\n' ' ')
    # shellcheck disable=SC2086
    if [ -z "$TO" ]; then
      mkdir -p "$INBOX"
      (cd "$WORKTREE" && rsync -aR $list "$(realpath "$INBOX")/")
    else
      (cd "$WORKTREE" && rsync -aR -e 'ssh -o BatchMode=yes' $list "$TO:$INBOX/")
    fi
    # shellcheck disable=SC2086
    mine=$(cd "$WORKTREE" && sha256sum $list)
    theirs=$(at "sha256sum $list")
    if [ "$mine" != "$theirs" ]; then
      echo "$(date '+%F %T') $deck: the copy does not hold the same files; not marked sent" >&2
      continue
    fi
    # Marked there once whole, for the CUDA machine's queue to take it in.
    at "mkdir -p sent && touch sent/$deck"
    touch "$STATE/sent/$deck"
    echo "$(date '+%F %T') $deck sent to ${TO:-here}:$INBOX"
  done < <(listed)
}

# run: what start begins, in the worktree: the champions, then the means of those made
# and their sending.
run() {
  cd "$WORKTREE"
  echo $$ > "$STATE/pid"
  trap 'rm -f "$STATE/pid"' EXIT
  echo "$(date '+%F %T') begins at $(git rev-parse --short HEAD)"
  python3 - "$CLUSTERS" "$STATE/teachers.json" $(listed) << 'EOF'
import json
import sys

clusters, out, decks = sys.argv[1], sys.argv[2], sys.argv[3:]
found = json.load(open(clusters))
unknown = [deck for deck in decks if deck not in found["clusters"]]
held = [deck for deck in decks if deck in set(found["held"])]
if unknown or held:
    sys.exit(f"not decks of the pool: {unknown}; held out: {held}")
json.dump({**found, "test": decks}, open(out, "w"), indent=1)
EOF
  local code=0
  STOP_FILE=$STATE/stop AT_ONCE=$AT_ONCE THREADS=$THREADS CLUSTERS=$STATE/teachers.json \
    ARMS=clusters UPDATES=$UPDATES POINTS=$POINTS FIRST=$FIRST RUNS=$RUNS OUT=$STATE/measures \
    LOGS=$STATE/logs PARTS=run DEVICE=$DEVICE PYTHON=$PYTHON \
    bash experiments/commands/cluster-champions.sh || code=$?
  CLUSTERS=$STATE/teachers.json ARMS=clusters UPDATES=$UPDATES POINTS=$POINTS FIRST=$FIRST \
    RUNS=$RUNS OUT=$STATE/measures LOGS=$STATE/logs PARTS=mean DEVICE=$DEVICE PYTHON=$PYTHON \
    bash experiments/commands/cluster-champions.sh || code=$?
  send || code=$?
  rm -f "$STATE/stop"
  echo "$(date '+%F %T') ends ($code)"
  return "$code"
}

command=${1:-status}
shift || true
case $command in
  setup | start | stop | status | send | run) "$command" "$@" ;;
  *)
    echo "second_machine.sh setup COMMIT | start | stop [--no-wait] | status | send" >&2
    exit 1
    ;;
esac
