#!/usr/bin/env bash
# The decisions that name a card shown on the CUDA machine's card before a run seats the
# lists that hold them (experiments/2026-11-02-expanded-pool.md): sixteen updates of a batch
# from batch seven's network, the nine lists kept out until the fixes its new decks (the
# seven that hold a card that names a card, game-0233's Last Turn and game-0379's Flame
# Ruler) and every deck before them old, at batch seven's settings, into a run of its own.
# Each update tells its decisions far wider than the others, a card to name, each batched
# apart (wide_decisions in the run's metrics), and the card's peak memory.
#   bash experiments/commands/named-cards-check.sh
set -euo pipefail
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
RUNS=${RUNS:-runs/expanded-pool-checks}
if [ ! -f "$START" ]; then
  echo "Missing $START" >&2
  exit 1
fi
RUN=named-cards-check RUNS=$RUNS OUT=${OUT:-analysis/expanded-pool/named-cards-check} \
  NETWORK=$START PARTS=run FIRST=82800 UPDATES=${UPDATES:-16} STEP=8 \
  POINTS=${UPDATES:-16} OLD_POINTS=${UPDATES:-16} \
  NEW=game-0037,game-0065,game-0093,game-0167,game-0171,game-0233,game-0335,game-0379,game-0397 \
  EARLIER=$(printf "game-%04d," $(seq 1 36) $(seq 38 64) $(seq 66 92) $(seq 94 166) \
    $(seq 168 170) $(seq 172 232) $(seq 234 334) $(seq 336 378) $(seq 380 396) \
    $(seq 398 484) | sed "s/,$//") \
  OLD_SCALE=0.4 DISTILL_REFERENCE=$START \
  DISTILL_SECOND=${DISTILL_SECOND:-runs/seventy-one-champions/ppo-mean/21900.pt} \
  bash "$(dirname "${BASH_SOURCE[0]}")/pool-batch.sh"
