#!/usr/bin/env bash
# Reading 5 of experiments/2026-12-17-kept-cards-and-belief-head.md, the head's own numbers
# (tools/belief_read.py): at each of POINTS updates of the belief arm's learner, its head's
# cross-entropy for each hidden card on DUELS duels of the run's own dealing from rollouts it never
# reaches, beside two guesses that read nothing; and over the ring's runs, the policy loss's
# gradient's norm over the head's and their cosine by spans of SPAN updates. Run from the checkout:
#   bash experiments/commands/belief-read.sh
set -euo pipefail
RUN=${RUN:-runs/gen-3/from-nothing/arms-entropy-0.03/belief/seed-2016}
OF=${OF:-4}
POINTS=${POINTS:-4000 8000 16000}
DUELS=${DUELS:-2000}
SPAN=${SPAN:-500}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
THREADS=${THREADS:-8}
SLOTS=${SLOTS:-32}
TORCH_THREADS=${TORCH_THREADS:-4}
OUT=${OUT:-analysis/gen-3/belief/read}
cargo build --release
mkdir -p "$OUT"
export YGO_EXTRA_DECKS=$LISTS
export OMP_NUM_THREADS=$TORCH_THREADS
last=$((OF - 1))
for point in $POINTS; do
  # The learner after POINT updates: model POINT / OF - 1 of the ring's last run (ring.sh).
  checkpoint=$RUN/r$last/checkpoints/model-$(printf %05d $((point / OF - 1))).pt
  .venv/bin/python tools/belief_read.py play "$checkpoint" --duels "$DUELS" --threads "$THREADS" \
    --slots "$SLOTS" --torch-threads "$TORCH_THREADS" --output "$OUT/play-$point.json"
done
runs=()
for ((place = 0; place < OF; place++)); do
  runs+=("$RUN/r$place")
done
.venv/bin/python tools/belief_read.py gradients "${runs[@]}" --span "$SPAN" --output "$OUT/gradients.json"
