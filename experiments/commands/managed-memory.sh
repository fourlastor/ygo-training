#!/usr/bin/env bash
# Whether the card's memory can run over into the machine's RAM through CUDA's
# managed memory (`train --managed-memory`, ygo_training/managed.py), at what
# cost, and how many runs at once the card then takes and how fast they go
# together. Run from the repository root on the CUDA machine:
#
# 1. alone: a run of the pool's training as three-at-once.sh runs it, ALONE_UPDATES
#    updates with PyTorch's allocator and in managed memory: what managed memory
#    costs where nothing runs over, and whether it chose every answer alike.
# 2. squeezed: the same run beside a ballast, a process that holds all of the
#    card's memory but LEFT GiB, for each of SQUEEZE, SQUEEZED_UPDATES updates: in
#    managed memory, and with PyTorch's allocator, which stops where the run needs
#    more than is left.
# 3. many: COUNT runs at once through MPS for each of MANY, each with SHARED/COUNT
#    of the engines' threads (two at least), MANY_UPDATES updates, in managed
#    memory and with PyTorch's allocator: an update's seconds in each run, the
#    duels an hour of all of them, the runs that stopped.
#
# Each run is given TIMEOUT seconds at most. The card's memory in use and the
# machine's, how busy the card is and how busy the processors, the processors'
# temperature and clock, are sampled every SAMPLE seconds through each part, into
# OUT: which of them runs out first as runs are added. The processors' throttle
# count is read as each part begins and ends: how often they met their thermal
# limit through it.
#
# WAYS names the allocators the parts after the first go with (1 managed memory,
# 0 PyTorch's), SQUEEZE none to leave the second part out: for a long load in the
# card's memory alone, `SQUEEZE= MANY="3 6" MANY_UPDATES=60 WAYS=0`.
#
#   bash experiments/commands/managed-memory.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
THREADS_ALONE=${THREADS_ALONE:-16}
SHARED=${SHARED:-24}
DUELS=${DUELS:-520}
IN_FLIGHT=${IN_FLIGHT:-1040}
ALONE_UPDATES=${ALONE_UPDATES:-10}
SQUEEZE=${SQUEEZE:-1.5 0.75}
SQUEEZED_UPDATES=${SQUEEZED_UPDATES:-6}
MANY=${MANY:-3 6 10}
MANY_UPDATES=${MANY_UPDATES:-8}
WAYS=${WAYS:-1 0}
TIMEOUT=${TIMEOUT:-1800}
SAMPLE=${SAMPLE:-15}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
RATE=${RATE:-1e-4}
RUNS=${RUNS:-runs/managed-memory}
OUT=${OUT:-analysis/managed-memory}
LOGS=${LOGS:-$OUT/logs}
THIRTEEN=${THIRTEEN:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
PYTHON=${PYTHON:-}
python=(uv run python)
managed_python=(uv run --group managed python)
[ -z "$PYTHON" ] || python=("$PYTHON") managed_python=("$PYTHON")
AT_ONCE=1
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for path in "$START" "$CLUSTERS"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
decks=$(python3 -c 'import json, sys; print(",".join(sorted(json.load(open(sys.argv[1]))["clusters"])))' "$CLUSTERS")
met=$(python3 -c 'import json, sys; f = json.load(open(sys.argv[1])); print(",".join(sorted(d for d in f["clusters"] if d not in set(f["held"]))))' "$CLUSTERS")
cargo build --release
mkdir -p "$RUNS" "$OUT" "$LOGS"
weights=$RUNS/weights.json
[ -f "$weights" ] || "${python[@]}" tools/deck_clusters.py distill-weights "$CLUSTERS" \
  --share 1 --teachers single --learner all --output "$weights"
# RMM installed once, before the runs that ask for it go at once.
"${managed_python[@]}" -c "import rmm" > /dev/null

# run NAME SEED THREADS UPDATES MANAGED: a run of the pool's training into
# RUNS/NAME, in managed memory where MANAGED is 1; how it ended into RUNS/NAME.status.
run() {
  local name=$1 seed=$2 threads=$3 updates=$4 in_managed=$5 slots status=0
  local command=("${python[@]}") extra=()
  if [ "$in_managed" = 1 ]; then
    command=("${managed_python[@]}")
    extra=(--managed-memory)
  fi
  # The pool's slots hold every duel in flight, in an even number for its two groups.
  slots=$((((IN_FLIGHT + threads - 1) / threads + 1) / 2 * 2))
  rm -rf "${RUNS:?}/$name"
  timeout "$TIMEOUT" "${command[@]}" -m ygo_training train --device "$DEVICE" \
    --workers "$WORKERS" --pool-threads "$threads" --run "$RUNS/$name" --learner "$decks" \
    --opponents "$THIRTEEN" --duels "$DUELS" --eval-every 0 --keep-checkpoints 100000 \
    --seed "$seed" --ppo-epochs 1 --pool-slots "$slots" --rollout-estimates kept \
    --duels-in-flight "$IN_FLIGHT" --minibatch 512 --inference-graphs 0 --pool-groups 2 \
    --self-play-duels "$DUELS" --self-play-weights "$weights" \
    --distill-reference "$START" --distill-weight 1 --distill-decks "$met" \
    --resume "$START" --resume-learning-rate "$RATE" --updates "$updates" "${extra[@]}" \
    || status=$?
  echo "$status" > "$RUNS/$name.status"
  echo "$(date +%H:%M) $name ended ($status)"
}

# throttled: how many times the processors have met their thermal limit since
# the machine started, the package's count (0 where it is not told).
throttled() {
  cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count 2> /dev/null || echo 0
}

# sampled FILE: every SAMPLE seconds into FILE, until `sampled_stop`: the time, the
# card's memory in use (MiB), the machine's (MiB), how busy the card was (%), how
# busy the processors were since the sample before (% of all of them), the
# processors' package temperature (°C) and their mean clock (MHz). The throttle
# count as it begins and ends goes to FILE.throttled.
sampler=
sampler_file=
sampled() {
  sampler_file=$1
  throttled > "$1.throttled"
  (
    read -r _ user nice system idle iowait irq softirq steal _ < /proc/stat
    before_busy=$((user + nice + system + irq + softirq + steal))
    before_all=$((before_busy + idle + iowait))
    # Never past the script: a sampler left behind would sample for ever.
    while kill -0 $$ 2> /dev/null; do
      sleep "$SAMPLE"
      card=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits \
        | head -1 | tr -d ' ' | tr ',' ' ')
      machine=$(free -m | awk '/^Mem:/ {print $3}')
      read -r _ user nice system idle iowait irq softirq steal _ < /proc/stat
      busy=$((user + nice + system + irq + softirq + steal))
      all=$((busy + idle + iowait))
      processors=$(((busy - before_busy) * 100 / (all - before_all > 0 ? all - before_all : 1)))
      before_busy=$busy before_all=$all
      read -r card_memory card_busy <<< "$card"
      temperature=$(awk '{print int($1 / 1000)}' /sys/class/thermal/thermal_zone*/temp 2> /dev/null \
        | sort -n | tail -1)
      clock=$(awk -F: '/^cpu MHz/ {sum += $2; n++} END {print int(sum / (n ? n : 1))}' /proc/cpuinfo)
      echo "$(date +%s) $card_memory $machine $card_busy $processors ${temperature:-0} ${clock:-0}"
    done
  ) >> "$1" 2> /dev/null &
  sampler=$!
}
sampled_stop() {
  [ -z "$sampler" ] || kill "$sampler" 2> /dev/null || true
  [ -z "$sampler_file" ] || throttled >> "$sampler_file.throttled"
  sampler= sampler_file=
}

# ballast LEFT: a process holding all of the card's memory but LEFT GiB, until
# `ballast_stop` or the script's end, which it watches for: a ballast left behind
# would hold the card from every run after it.
ballasted=
ballast() {
  local ready=$RUNS/ballast.ready
  rm -f "$ready"
  "${python[@]}" - "$1" "$ready" "$$" <<'EOF' > "$LOGS/ballast.log" 2>&1 &
import os
import sys
import time

import torch

left = float(sys.argv[1]) * 2**30
free, _ = torch.cuda.mem_get_info()
held = torch.empty(max(0, int(free - left)), dtype=torch.uint8, device="cuda")
held.fill_(1)
open(sys.argv[2], "w").write(f"{held.numel()}\n")
while os.path.exists(f"/proc/{sys.argv[3]}"):
    time.sleep(2)
EOF
  ballasted=$!
  for _ in $(seq 120); do
    [ -f "$ready" ] && return 0
    sleep 1
  done
  echo "The ballast did not take the card's memory" >&2
  return 1
}
ballast_stop() {
  [ -z "$ballasted" ] || kill "$ballasted" 2> /dev/null || true
  wait "$ballasted" 2> /dev/null || true
  ballasted=
}
trap 'sampled_stop; ballast_stop' EXIT

echo "$(date +%H:%M) alone"
for in_managed in $(echo 0 $WAYS | tr ' ' '\n' | sort -u); do
  sampled "$OUT/alone-$in_managed.samples"
  run "alone-$in_managed" 2012 "$THREADS_ALONE" "$ALONE_UPDATES" "$in_managed" \
    > "$LOGS/alone-$in_managed.log" 2>&1
  sampled_stop
done

echo "$(date +%H:%M) squeezed"
for left in $SQUEEZE; do
  for in_managed in $WAYS; do
    name=squeezed-$left-$in_managed
    ballast "$left" || continue
    sampled "$OUT/$name.samples"
    run "$name" 2012 "$THREADS_ALONE" "$SQUEEZED_UPDATES" "$in_managed" > "$LOGS/$name.log" 2>&1
    sampled_stop
    ballast_stop
  done
done

echo "$(date +%H:%M) many at once"
# The machine's memory a run takes, from the run alone: its most less where it
# began, in MiB; a count of runs goes only where some third more than that for
# each, and the card's memory over again for what runs over, is free.
per_run=$(awk 'NR == 1 {first = $3} {if ($3 > most) most = $3} END {print most - first + 0}' \
  "$OUT/alone-0.samples")
# A run alone shows less than it takes beside others: some 7 GiB a run at six
# and ten at once (2026-11-18), the least it is taken for.
((per_run >= 7168)) || per_run=7168
card_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
for count in $MANY; do
  available=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  if ((count * per_run * 4 / 3 + card_mib > available)); then
    echo "$(date +%H:%M) $count at once would need more than the machine's $available MiB free" \
      "($per_run MiB a run): not run" >&2
    continue
  fi
  for in_managed in $WAYS; do
    threads=$((SHARED / count))
    ((threads >= 2)) || threads=2
    AT_ONCE=$count
    sampled "$OUT/many-$count-$in_managed.samples"
    for ((index = 1; index <= count; index++)); do
      name=many-$count-$in_managed-$index
      at_once "$name" run "$name" $((2011 + index)) "$threads" "$MANY_UPDATES" "$in_managed"
    done
    all_done || echo "$(date +%H:%M) a run of $count at once failed" >&2
    sampled_stop
  done
done
at_once_quit
echo "$(date +%H:%M) over"

python3 - "$RUNS" "$OUT" "$DUELS" <<'EOF' | tee "$OUT/report.txt"
import json
import statistics
import sys
from pathlib import Path

runs, out, duels = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])


def told(name):
    path = runs / name / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line] if path.is_file() else []
    status = (runs / f"{name}.status").read_text().strip() if (runs / f"{name}.status").is_file() else "?"
    seconds = [float(row.get("wall_seconds", 0)) for row in rows[1:]] or [
        float(row.get("wall_seconds", 0)) for row in rows
    ]
    first, last = seconds[:10], seconds[-10:]
    return {
        "first": statistics.median(first) if len(seconds) >= 20 else None,
        "last": statistics.median(last) if len(seconds) >= 20 else None,
        "updates": len(rows),
        "status": status,
        "seconds": statistics.median(seconds) if seconds else None,
        "fingerprint": rows[0].get("rollout_decision_fingerprint") if rows else None,
        "managed_gib": max((row.get("peak_managed_memory_bytes", 0) for row in rows), default=0) / 2**30,
        "card_gib": max((row.get("peak_accelerator_reserved_bytes", 0) for row in rows), default=0) / 2**30,
    }


def sampled(name):
    path = out / f"{name}.samples"
    if not path.is_file():
        return ""
    rows = [line.split() for line in path.read_text().splitlines() if len(line.split()) >= 5]
    if not rows:
        return ""
    card = max(int(row[1]) for row in rows) / 1024
    machine = max(int(row[2]) for row in rows) / 1024
    card_busy = statistics.mean(int(row[3]) for row in rows)
    processors = statistics.mean(int(row[4]) for row in rows)
    told = (
        f"; the card held at most {card:.1f} GiB and was busy {card_busy:.0f}% on average, "
        f"the processors {processors:.0f}%; the machine held at most {machine:.0f} GiB"
    )
    hot = [row for row in rows if len(row) >= 7]
    if hot:
        told += (
            f"; the processors at {statistics.mean(int(row[5]) for row in hot):.0f} °C on average "
            f"({max(int(row[5]) for row in hot)} at most), "
            f"{statistics.mean(int(row[6]) for row in hot):,.0f} MHz"
        )
    counts = out / f"{name}.samples.throttled"
    if counts.is_file():
        read = [int(line) for line in counts.read_text().split() if line.strip().isdigit()]
        if len(read) >= 2:
            told += f", met their thermal limit {read[-1] - read[0]:,} times"
    return told


def way(managed):
    return "managed memory" if managed == "1" else "PyTorch's allocator"


def line(name, found):
    seconds = "no update" if found["seconds"] is None else f"an update {found['seconds']:.1f} s"
    if found["first"] is not None:
        seconds += f" (its first ten {found['first']:.1f} s, its last ten {found['last']:.1f} s)"
    held = (
        f", {found['managed_gib']:.2f} GiB managed at most"
        if found["managed_gib"]
        else f", {found['card_gib']:.2f} GiB of the card kept at most" if found["card_gib"] else ""
    )
    return f"  {name}: {found['updates']} updates, ended {found['status']}; {seconds}{held}"


print("Alone:")
alone = {
    managed: told(f"alone-{managed}")
    for managed in "01"
    if (runs / f"alone-{managed}.status").is_file()
}
for managed, found in alone.items():
    print(line(way(managed), found) + sampled(f"alone-{managed}"))
if len(alone) == 2:
    same = alone["0"]["fingerprint"] is not None and alone["0"]["fingerprint"] == alone["1"]["fingerprint"]
    print(f"  the first update's answers alike both ways: {same}")
print("Squeezed beside a ballast:")
for path in sorted(runs.glob("squeezed-*.status")):
    name = path.name.removesuffix(".status")
    _, left, managed = name.split("-")
    print(line(f"{left} GiB left, {way(managed)}", told(name)) + sampled(name))
print("Many at once, through MPS:")
counts = sorted({int(path.name.split("-")[1]) for path in runs.glob("many-*.status")})
for count in counts:
    for managed in "10":
        if not (runs / f"many-{count}-{managed}-1.status").is_file():
            continue
        found = [told(f"many-{count}-{managed}-{index}") for index in range(1, count + 1)]
        ended = [f for f in found if f["status"] == "0"]
        rate = sum(duels * 3600 / f["seconds"] for f in found if f["seconds"])
        seconds = [f["seconds"] for f in found if f["seconds"]]
        median = f"{statistics.median(seconds):.1f} s" if seconds else "none"
        firsts = [f["first"] for f in found if f["first"] is not None]
        if firsts:
            lasts = [f["last"] for f in found if f["last"] is not None]
            median += (
                f" (the first ten {statistics.median(firsts):.1f} s, "
                f"the last ten {statistics.median(lasts):.1f} s)"
            )
        print(
            f"  {count} at once, {way(managed)}: {len(ended)} of {count} ended well; "
            f"an update {median} at the median; {rate:,.0f} duels an hour in all"
            + sampled(f"many-{count}-{managed}")
        )
EOF
