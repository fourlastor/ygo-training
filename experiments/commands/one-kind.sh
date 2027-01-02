#!/usr/bin/env bash
# What a change does to one kind of deck: the lists of one kind in the network's seat against lists of
# every other kind, for several networks on the same deals, one network held in the other seat. First
# asked of the correction for waste and Infernity's lists
# (experiments/2026-12-30-a-correction-for-waste.md). Run from the repository root, a job of the queue.
#
# KIND names the kind by one of its lists, as KINDS has them (tools/deck_clusters.py). Each of its lists
# meets EACH lists drawn from the other kinds, the same for all of the networks, both seats going first.
# NETWORKS are NAME=CHECKPOINT; AGAINST is the checkpoint in the other seat. Into OUT/NAME-SEED.json,
# each of SEEDS other deals; what is there already is not made again. With CHAMPIONS, a file of champions
# and the lists each plays, they sit in AGAINST's place where the list there is theirs
# (`evaluate-suite --opponent-champions`).
#
#   KIND=tl-00270 AGAINST=start.pt NETWORKS="start=start.pt tidy=tidy.pt" OUT=analysis/x \
#     bash experiments/commands/one-kind.sh
set -euo pipefail
KIND=${KIND:?KIND is a list of the kind that is asked about}
AGAINST=${AGAINST:?AGAINST is the checkpoint in the other seat}
NETWORKS=${NETWORKS:?NETWORKS are the checkpoints read, NAME=CHECKPOINT}
OUT=${OUT:?OUT is the folder of what is measured}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
CHAMPIONS=${CHAMPIONS:-}
EACH=${EACH:-288}
SEEDS=${SEEDS:-2012}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
MEASURE_THREADS=${MEASURE_THREADS:-16}
SLOTS=${SLOTS:-64}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
for network in "$AGAINST" $NETWORKS; do
  if [ ! -f "${network#*=}" ]; then
    echo "Missing ${network#*=}" >&2
    exit 1
  fi
done
against=(--opponent-checkpoint "$AGAINST")
if [ -n "$CHAMPIONS" ]; then
  if [ ! -f "$CHAMPIONS" ]; then
    echo "Missing $CHAMPIONS, the champions in the other seat" >&2
    exit 1
  fi
  against+=(--opponent-champions "$CHAMPIONS")
fi
mkdir -p "$OUT"
if [ ! -f "$OUT/suite.json" ]; then
  "${python[@]}" - "$KINDS" "$KIND" "$EACH" "$OUT/suite.json" <<'PY'
import json, random, sys

kinds = json.load(open(sys.argv[1]))["clusters"]
kind, each = kinds[sys.argv[2]], int(sys.argv[3])
others = sorted(name for name, its in kinds.items() if its != kind)
cases = []
for name in sorted(name for name, its in kinds.items() if its == kind):
    met = random.Random(name).sample(others, min(each, len(others)))
    cases += [
        {
            "name": f"{name}-{at // 8:03d}",
            "learner": name,
            "opponent": ",".join(met[at : at + 8]),
            "opponent_policy": "checkpoint",
            "games": 2,
        }
        for at in range(0, len(met), 8)
    ]
suite = {"name": f"one-kind-{sys.argv[2]}", "primary": cases[0]["name"], "cases": cases}
json.dump(suite, open(sys.argv[4], "w"))
PY
fi
export YGO_EXTRA_DECKS=$LISTS
for seed in $SEEDS; do
  for network in $NETWORKS; do
    if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
      exit 0
    fi
    file=$OUT/${network%%=*}-$seed.json
    [ ! -f "$file" ] || continue
    "${python[@]}" -m ygo_training evaluate-suite "${network#*=}" "${against[@]}" \
      --together --device "$DEVICE" --workers "$WORKERS" --pool-threads "$MEASURE_THREADS" \
      --pool-slots "$SLOTS" --seed "$seed" --suite "$OUT/suite.json" --output "$file.part" > /dev/null
    mv "$file.part" "$file"
    echo "$(date +%H:%M) $file"
  done
done
