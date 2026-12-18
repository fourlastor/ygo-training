#!/usr/bin/env bash
# Beside reading 3 of experiments/2026-12-17-kept-cards-and-belief-head.md: what the kept view
# changes in the answers of the kept arm's network at 4,000 updates and, read the same way, of the
# entropy arm's at 4,000, never shown it (tools/kept_read.py): each against itself at its first
# choice on DUELS of the readings' deals, each deal in a pool of seats shown their kept view and a
# pool of seats shown the view as now. Run from the checkout:
#   bash experiments/commands/kept-read.sh
set -euo pipefail
KEPT=${KEPT:-runs/gen-3/from-nothing/arms-entropy-0.03/kept/seed-2016/r3/checkpoints/model-00999.pt}
BASE=${BASE:-runs/gen-3/from-nothing/dials/entropy/seed-2016/r3/checkpoints/model-00999.pt}
SUITE=${SUITE:-analysis/gen-3/from-nothing/suites/pairings.json}
SEED=${SEED:-2012}
DUELS=${DUELS:-2000}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
THREADS=${THREADS:-8}
SLOTS=${SLOTS:-32}
TORCH_THREADS=${TORCH_THREADS:-4}
OUT=${OUT:-analysis/gen-3/kept/read}
cargo build --release
mkdir -p "$OUT"
export YGO_EXTRA_DECKS=$LISTS
export OMP_NUM_THREADS=$TORCH_THREADS
for pair in "kept=$KEPT" "entropy=$BASE"; do
  .venv/bin/python tools/kept_read.py "${pair#*=}" --suite "$SUITE" --seed "$SEED" \
    --duels "$DUELS" --threads "$THREADS" --slots "$SLOTS" --torch-threads "$TORCH_THREADS" \
    --output "$OUT/${pair%%=*}-4000.json"
done
