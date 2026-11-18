#!/usr/bin/env bash
# Three runs of the pool's training at once through MPS, as the card held before
# its memory stopped two (from 2026-11-03), now that a batch padded far past what
# its decisions hold is given to the network apart (ygo_training/apart.py) and a
# run lets go of its cache after its games and after its pass. Run from the
# repository root on the CUDA machine:
#
# 1. tools/padded_memory.py: a batch of DECISIONS ordinary decisions beside one of
#    150 answers of 30 cards each, the size of those that stopped runs, given
#    whole and apart, played and trained on: the card's memory each way.
# 2. A run alone, ALONE_UPDATES updates of the pool's training at the batches'
#    settings with THREADS_ALONE threads, to time an update as a run goes now.
# 3. Three runs at once, UPDATES updates each, THREADS threads each, seeds 2012
#    to 2014: whether they share the card, what each held of it at most (used
#    and kept in its cache) and how long an update took.
#
# Each run: batch seven's network (START) at RATE, every deck not held out in the
# learner's seat each alike, a deck of the pool in the other by cluster, every
# decision held to START as the batches held the old decks; no checkpoint kept.
#
#   bash experiments/commands/three-at-once.sh
set -euo pipefail
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
THREADS=${THREADS:-8}
THREADS_ALONE=${THREADS_ALONE:-16}
DUELS=${DUELS:-520}
IN_FLIGHT=${IN_FLIGHT:-1040}
UPDATES=${UPDATES:-60}
ALONE_UPDATES=${ALONE_UPDATES:-30}
DECISIONS=${DECISIONS:-520}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
CLUSTERS=${CLUSTERS:-data/deck-clusters/batch-seven.json}
RATE=${RATE:-1e-4}
RUNS=${RUNS:-runs/three-at-once}
OUT=${OUT:-analysis/three-at-once}
LOGS=${LOGS:-$OUT/logs}
THIRTEEN=${THIRTEEN:-blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
AT_ONCE=3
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

echo "$(date +%H:%M) the card's memory of a batch given whole and apart"
"${python[@]}" tools/padded_memory.py "$START" --decisions "$DECISIONS" | tee "$OUT/padded.json" \
  || echo "$(date +%H:%M) the check of the card's memory failed; the runs go on" >&2

# run NAME SEED THREADS UPDATES: a run of the pool's training into RUNS/NAME.
run() {
  local name=$1 seed=$2 threads=$3 updates=$4 slots
  # The pool's slots hold every duel in flight, in an even number for its two groups.
  slots=$((((IN_FLIGHT + threads - 1) / threads + 1) / 2 * 2))
  rm -rf "${RUNS:?}/$name"
  "${python[@]}" -m ygo_training train --device "$DEVICE" --workers "$WORKERS" \
    --pool-threads "$threads" --run "$RUNS/$name" --learner "$decks" --opponents "$THIRTEEN" \
    --duels "$DUELS" --eval-every 0 --keep-checkpoints 100000 --seed "$seed" --ppo-epochs 1 \
    --pool-slots "$slots" --rollout-estimates kept --duels-in-flight "$IN_FLIGHT" \
    --minibatch 512 --inference-graphs 0 --pool-groups 2 \
    --self-play-duels "$DUELS" --self-play-weights "$weights" \
    --distill-reference "$START" --distill-weight 1 --distill-decks "$met" \
    --resume "$START" --resume-learning-rate "$RATE" --updates "$updates"
}

echo "$(date +%H:%M) a run alone"
run alone 2012 "$THREADS_ALONE" "$ALONE_UPDATES" > "$LOGS/alone.log" 2>&1
echo "$(date +%H:%M) three runs at once"
for seed in 2012 2013 2014; do
  at_once "three-$seed" run "three-$seed" "$seed" "$THREADS" "$UPDATES"
done
all_done
echo "$(date +%H:%M) over"

python3 - "$RUNS" <<'EOF' | tee "$OUT/report.txt"
import json
import statistics
import sys
from pathlib import Path

runs = Path(sys.argv[1])
for name in ("alone", "three-2012", "three-2013", "three-2014"):
    path = runs / name / "metrics.jsonl"
    if not path.is_file():
        print(f"{name}: no updates")
        continue
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    gib = 2**30
    used = [row.get("peak_accelerator_memory_bytes", 0) / gib for row in rows]
    kept = [row.get("peak_accelerator_reserved_bytes", 0) / gib for row in rows]
    seconds = [float(row.get("wall_seconds", 0)) for row in rows]
    print(
        f"{name}: {len(rows)} updates; the card used at most {max(used):.2f} GiB "
        f"(median {statistics.median(used):.2f}), kept {max(kept):.2f} GiB; "
        f"an update {statistics.median(seconds):.1f} s at the median"
    )
EOF
