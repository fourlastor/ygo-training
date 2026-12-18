#!/usr/bin/env bash
# The belief head's weight and its cost, before its arm (experiments/2026-12-17-kept-cards-and-belief-head.md):
# from the entropy arm's network at 4,000 updates of its learner (seed B's, gen 3's recipe), UPDATES
# updates of one run alone on the arm's recipe, twice from the same training seed: with the head
# beside the network at a weight of 0 (`train --belief-head --belief-head-weight 0`), the network
# learning as without it while the head learns, then without the head. The weight is a quarter of
# the median, over the first run's updates, of the policy loss's gradient's norm over the head's
# (`belief_head_policy_gradient_norm` / `belief_head_gradient_norm`: at an update's first
# minibatch, the head's at a weight of 1); the cost, the time an update takes with the head
# against without (tools/belief_probe.py). The past selves are left out: the entropy arm's folder
# holds its checkpoints past 4,000, which a run begun at 4,000 would meet. Into OUT/probe.json.
#   bash experiments/commands/belief-probe.sh
set -euo pipefail
CHECKPOINT=${CHECKPOINT:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-00999.pt}
RUNS=${RUNS:-runs/gen-3/belief/probe}
OUT=${OUT:-analysis/gen-3/belief}
UPDATES=${UPDATES:-50}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
SEED=${SEED:-2016}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-20}
WORKERS=${WORKERS:-24}
PYTHON=${PYTHON:-.venv/bin/python}
# The recipe's, as experiments/commands/from-nothing.sh gives it, and the entropy arm's bonus.
DUELS=520
IN_FLIGHT=1040
MINIBATCH=512
RATE=1e-4
ENTROPY=0.03
OPPONENTS=blackwing,lightsworn,gishki,burn,crystal,dragunity,gladiator,heroes,infernity,monarch,morphtronic,rock-block,spellcaster
for run in head plain; do
  if [ -e "$RUNS/$run" ]; then
    echo "$RUNS/$run is there: a probe is made once, into folders of its own" >&2
    exit 1
  fi
done
export YGO_EXTRA_DECKS=$LISTS
decks=$(cd "$LISTS" && ls tl-*.ydk | sed 's/\.ydk$//' | paste -sd, -)
slots=$(((((IN_FLIGHT + THREADS - 1) / THREADS + 1) / 2) * 2))
recipe=(
  --learner "$decks" --opponents "$OPPONENTS" --duels "$DUELS" --self-play-duels "$DUELS"
  --self-play-pairs all --eval-every 0 --seed "$SEED" --workers "$WORKERS" --ppo-epochs 1
  --rollout-estimates kept --duels-in-flight "$IN_FLIGHT" --minibatch "$MINIBATCH"
  --inference-graphs 0 --pool-groups 2 --learning-rate "$RATE" --entropy-coefficient "$ENTROPY"
  --pool-threads "$THREADS" --pool-slots "$slots" --training-seed "$SEED"
  --resume "$CHECKPOINT" --resume-learning-rate "$RATE" --updates "$UPDATES"
)
cargo build --release
mkdir -p "$OUT/logs"
echo "$(date +%H:%M) the head beside, at a weight of 0"
"$PYTHON" -m ygo_training train --device "$DEVICE" "${recipe[@]}" --belief-head \
  --belief-head-weight 0 --run "$RUNS/head" < /dev/null > "$OUT/logs/probe-head.log" 2>&1
echo "$(date +%H:%M) without the head"
"$PYTHON" -m ygo_training train --device "$DEVICE" "${recipe[@]}" --run "$RUNS/plain" \
  < /dev/null > "$OUT/logs/probe-plain.log" 2>&1
"$PYTHON" tools/belief_probe.py "$RUNS/head" "$RUNS/plain" --output "$OUT/probe.json"
