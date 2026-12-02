#!/usr/bin/env bash
# How fast measures play, by how many go at once and how many duels each keeps in flight
# (2026-11-18), and by how each asks its networks (2026-12-02). The experiments' measures
# go AT_ONCE at a time through MPS, each with THREADS threads of SLOTS duels in flight (16
# a thread since the pool came), where a training keeps some 170 a thread since duels in
# flight were raised for them (experiments/2026-10-23-duels-in-flight.md). Each of
# SETTINGS (AT_ONCE:THREADS:SLOTS, or AT_ONCE:THREADS:SLOTS:GROUPS:GRAPHS) plays SUITE
# AT_ONCE times at once, LEARNER (batch seven's network unless named) against batch
# seven's network held in the other seat, its duels taken forward by GROUPS groups and
# its calls of up to GRAPHS decisions answered from CUDA graphs, both networks' (`evaluate-suite
# --pool-groups`, `--inference-graphs`; 1 and 0 unless named); the report says the games a
# second of them all together, and how many of a measure's games ended otherwise than in
# the first setting's first measure: a batch's last digits change with what shares it,
# and a game can go another way where two answers are rated alike; with the same
# settings a measure plays the same games every time. A setting measured before is not
# measured again. Nothing is trained. Run from the repository root on the CUDA machine:
#
#   bash experiments/commands/measure-speed.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
LEARNER=${LEARNER:-$START}
SUITE=${SUITE:-analysis/champions-of-clusters/cluster-1/game-0209/suite.json}
SETTINGS=${SETTINGS:-6:4:16 6:4:64 6:4:160 3:8:16 3:8:64 1:20:16}
SEED=${SEED:-2012}
OUT=${OUT:-analysis/measure-speed}
LOGS=${LOGS:-$OUT/logs}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
AT_ONCE=1
# shellcheck source=experiments/commands/at-once.sh
source "$(dirname "${BASH_SOURCE[0]}")/at-once.sh"

for path in "$START" "$LEARNER" "$SUITE"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done
for setting in $SETTINGS; do
  if ! [[ "$setting" =~ ^[1-9][0-9]*:[1-9][0-9]*:[1-9][0-9]*(:[1-9][0-9]*:[0-9]+)?$ ]]; then
    echo "A setting is AT_ONCE:THREADS:SLOTS or AT_ONCE:THREADS:SLOTS:GROUPS:GRAPHS, not $setting" >&2
    exit 1
  fi
done
cargo build --release
mkdir -p "$OUT"

# measure FILE THREADS SLOTS GROUPS GRAPHS: LEARNER against START on SUITE, into FILE.json.
measure() {
  "${python[@]}" -m ygo_training evaluate-suite "$LEARNER" --opponent-checkpoint "$START" \
    --device "$DEVICE" --workers "$WORKERS" --pool-threads "$2" --pool-slots "$3" \
    --pool-groups "$4" --inference-graphs "$5" \
    --seed "$SEED" --suite "$SUITE" --output "$1.json" > /dev/null
}

# folder SETTING: where a setting's measures go, named as before for one that names
# neither groups nor graphs.
folder() {
  local many threads slots groups graphs
  IFS=: read -r many threads slots groups graphs <<< "$1"
  if [ -z "$groups" ]; then
    echo "$OUT/$many-$threads-$slots"
  else
    echo "$OUT/$many-$threads-$slots-$groups-$graphs"
  fi
}

for setting in $SETTINGS; do
  IFS=: read -r many threads slots groups graphs <<< "$setting"
  folder=$(folder "$setting")
  [ -f "$folder/wall.txt" ] && continue
  mkdir -p "$folder"
  AT_ONCE=$many
  started=$(date +%s.%N)
  for copy in $(seq 1 "$many"); do
    at_once "speed-$(basename "$folder")-$copy" measure "$folder/$copy" "$threads" "$slots" \
      "${groups:-1}" "${graphs:-0}"
  done
  all_done
  echo "$started $(date +%s.%N)" > "$folder/wall.txt"
  echo "$(date +%H:%M) $setting is over"
done

# shellcheck disable=SC2086
python3 - "$OUT" $SETTINGS << 'EOF' | tee "$OUT/report.txt"
import json
import sys
from pathlib import Path

out, settings = Path(sys.argv[1]), sys.argv[2:]
print("Measures of one suite, against batch seven's network held in the other seat, by setting")
print(
    f"{'at once':>8} {'threads':>8} {'slots':>6} {'groups':>7} {'graphs':>7} {'games/s':>8} "
    f"{'a measure':>10} {'other ends':>11}"
)
first = None
for setting in settings:
    many, threads, slots, *named = setting.split(":")
    groups, graphs = named or ("1", "0")
    folder = out / "-".join([many, threads, slots, *named])
    started, ended = map(float, (folder / "wall.txt").read_text().split())
    measures = [json.loads((folder / f"{copy}.json").read_text()) for copy in range(1, int(many) + 1)]
    ends = [
        [end for case in m["records"][0]["evaluation_suite"].values() for end in case["outcomes"]]
        for m in measures
    ]
    games = sum(len(each) for each in ends)
    first = first or ends[0]
    other = sum(a != b for a, b in zip(first, ends[0], strict=True))
    alike = all(each == ends[0] for each in ends)
    seconds = sum(m["seconds"] for m in measures) / len(measures)
    print(
        f"{many:>8} {threads:>8} {slots:>6} {groups:>7} {graphs:>7} "
        f"{games / (ended - started):8.1f} {seconds:8.1f} s "
        f"{other:>6} of {len(first)}" + ("" if alike else "  (its measures not alike)")
    )
EOF
