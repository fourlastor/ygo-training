#!/usr/bin/env bash
# The kept view's cost in speed, reading 2 of experiments/2026-12-17-kept-cards-and-belief-head.md:
# the entropy arm's network at 4,000 updates against itself on the readings' deals, BLOCKS blocks
# of DUELS duels each played by the environment built at BEFORE, the revision before the kept view
# (its policies' pin 9dde4bd), and by this checkout's, the builds alternated block by block
# (tools/kept_speed.py). The build at BEFORE is a worktree beside this checkout (tools/old_checkout.sh),
# made where it is missing. Run from the checkout, on a machine nothing else runs on:
#   bash experiments/commands/kept-speed.sh
set -euo pipefail
BEFORE=${BEFORE:-9aee4175}
OLD=${OLD:-../ygo-$BEFORE}
CHECKPOINT=${CHECKPOINT:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-00999.pt}
SUITE=${SUITE:-analysis/gen-3/from-nothing/suites/pairings.json}
SEED=${SEED:-2012}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
BLOCKS=${BLOCKS:-4}
DUELS=${DUELS:-2000}
THREADS=${THREADS:-8}
SLOTS=${SLOTS:-32}
TORCH_THREADS=${TORCH_THREADS:-4}
OUT=${OUT:-analysis/gen-3/kept/speed.json}
if [ ! -f "$OLD/target/release/libygo_env.so" ]; then
  bash tools/old_checkout.sh "$BEFORE" "$OLD"
fi
cargo build --release
mkdir -p "$(dirname "$OUT")"
export YGO_EXTRA_DECKS=$LISTS
export OMP_NUM_THREADS=$TORCH_THREADS
.venv/bin/python tools/kept_speed.py measure "$CHECKPOINT" --suite "$SUITE" --seed "$SEED" \
  --duels "$DUELS" --blocks "$BLOCKS" --threads "$THREADS" --slots "$SLOTS" \
  --torch-threads "$TORCH_THREADS" --library before="$OLD/target/release/libygo_env.so" \
  --library with=target/release/libygo_env.so --output "$OUT"
