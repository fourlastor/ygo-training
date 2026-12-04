#!/usr/bin/env bash
# A champion's step, forked from 960 (experiments/2026-11-29-step-fork.md): the champions of
# CLUSTERS' test, made by the recipe from the fifth round in CHAMPIONS (960 updates of
# cluster-champions.sh with HELD=1), each continued from its 960th update to 1,920, its
# optimizer's state and all, in one of five ways, every other setting the recipe's:
#
#   control  the recipe: a rate of 1e-4, minibatches of 512, the runs' own seed (2012);
#   seed     the same, its training seeded otherwise (2013): how far two runs of it differ;
#   low      a rate of 3e-5;
#   small    minibatches of 128: four times the optimizer's steps a duel;
#   drop     the control to 1,440 updates, then a rate of 3e-5 to 1,920.
#
# Beside them, a floor on the network's confidence (experiments/2026-11-30-confidence-floor.md),
# each run otherwise the control's, its HALF-th update kept as the control's is:
#
#   floor1   at 1% of the learner's searched kinds of decision, an answer forced (`train --floor`);
#   floor3   at 3%.
#
# And a larger entropy bonus (experiments/2026-12-03-entropy-bonus.md), each run otherwise the
# control's, its HALF-th update kept as the control's is:
#
#   entropy3  an entropy bonus of 0.03 (`train --entropy-coefficient`; the recipe's is 0.01);
#   entropy5  of 0.05.
#
# And the floor redesigned, its losers counted by their chance
# (experiments/2026-12-03-floor-by-chance.md; `train --floor` as built since): each run otherwise
# the control's, its HALF-th update kept as the control's is, and before them its check of
# stability, game-0104's champion from its 960th update for 300 updates
# (data/deck-clusters/floor-check.json, POINT 1,260, its runs alone, nothing measured):
#
#   chance1  at 1% of the learner's searched kinds of decision, an answer forced;
#   chance3  at 3%;
#   check3   the check at 3%;
#   check10  the check at 10%.
#
# ARM names one (or report), UPDATES the update it goes to (POINT by default; a part of it
# for a shorter job), PARTS what cluster-champions.sh makes of it (run, measure, mean). MADE,
# HALF and POINT are 960, 1,440 and 1,920 (others for a smoke test, with cluster-champions.sh's
# STEP, MEAN_KEPT, DUELS and the like in the environment). Each arm's mean of its last six
# checkpoints at 1,920 is measured on its deck's suite against batch
# seven at its first choice, on the deals of its champion's own measure (MEASURED/DECK, its
# suite and batch seven's measure copied beside the arm's). ARM=report reads them
# (tools/step_fork.py report, into OUT/report.txt and OUT/report.json). The floors' single
# checkpoint at HALF, and the control's, are measured with POINT=$HALF MEAN_KEPT=1 PARTS=measure;
# ARM=floor-report reads the floors (tools/confidence_floor.py report, into
# OUT/floor-report.txt and OUT/floor-report.json), ARM=entropy-report the entropy arms the same
# way (into OUT/entropy-report.txt and OUT/entropy-report.json), their single checkpoint at HALF
# measured as the floors' is, ARM=chance-report the floor by chance's arms (into
# OUT/chance-report.txt and OUT/chance-report.json), and ARM=check-report its check of stability
# by the record's rules, beside game-0104's own run (OWN, its metrics) over the same updates
# (tools/confidence_floor.py stability, into OUT/check-report.txt and OUT/check-report.json).
# Run from the repository root on the CUDA machine:
#
#   ARM=control UPDATES=1440 PARTS=run bash experiments/commands/step-fork.sh
set -euo pipefail
ARMS_NAMED="control, seed, low, small, drop, floor1, floor3, entropy3, entropy5, chance1, chance3, check3, check10, report, floor-report, entropy-report, chance-report or check-report"
ARM=${ARM:?ARM names $ARMS_NAMED}
case $ARM in
  check3 | check10 | check-report)
    # The floor's check of stability: game-0104's champion alone, 300 updates from its 960th.
    CLUSTERS=${CLUSTERS:-data/deck-clusters/floor-check.json}
    POINT=${POINT:-$((${MADE:-960} + 300))}
    PARTS=${PARTS:-run}
    ;;
esac
MADE=${MADE:-960}
HALF=${HALF:-1440}
POINT=${POINT:-1920}
UPDATES=${UPDATES:-$POINT}
PARTS=${PARTS:-run measure}
CLUSTERS=${CLUSTERS:-data/deck-clusters/step-fork.json}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
MEASURED=${MEASURED:-analysis/many-teachers/champions}
START=${START:-runs/expanded-pool/batch-seven-mean/3840.pt}
RUNS=${RUNS:-runs/step-fork}
OUT=${OUT:-analysis/step-fork}
AT_ONCE=${AT_ONCE:-6}
THREADS=${THREADS:-4}
FIRST=${FIRST:-82800}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")

if [ "$ARM" = report ]; then
  "${python[@]}" tools/step_fork.py report "$CLUSTERS" "$OUT" --measured "$MEASURED" \
    --champions "$CHAMPIONS" --runs "$RUNS" --start "$START" | tee "$OUT/report.txt"
  exit 0
fi
if [ "$ARM" = floor-report ]; then
  "${python[@]}" tools/confidence_floor.py report "$CLUSTERS" "$OUT" --measured "$MEASURED" \
    --champions "$CHAMPIONS" --runs "$RUNS" --start "$START" | tee "$OUT/floor-report.txt"
  exit 0
fi
if [ "$ARM" = entropy-report ]; then
  "${python[@]}" tools/confidence_floor.py report "$CLUSTERS" "$OUT" --measured "$MEASURED" \
    --champions "$CHAMPIONS" --runs "$RUNS" --start "$START" \
    --arms control seed entropy3 entropy5 --name entropy-report | tee "$OUT/entropy-report.txt"
  exit 0
fi
if [ "$ARM" = chance-report ]; then
  "${python[@]}" tools/confidence_floor.py report "$CLUSTERS" "$OUT" --measured "$MEASURED" \
    --champions "$CHAMPIONS" --runs "$RUNS" --start "$START" \
    --arms control seed chance1 chance3 --name chance-report | tee "$OUT/chance-report.txt"
  exit 0
fi
if [ "$ARM" = check-report ]; then
  # game-0104's own run, where it went on without a floor (experiments/2026-11-28-champion-extended.md).
  OWN=${OWN:-$CHAMPIONS/game-0104-clusters/metrics.jsonl}
  "${python[@]}" tools/confidence_floor.py stability "$CLUSTERS" "$OUT" --runs "$RUNS" \
    --arms check3 check10 --made "$MADE" --own "$OWN" | tee "$OUT/check-report.txt"
  exit 0
fi

# The recipe, from the champion's 960th update, and what the arm changes of it.
settings=(RATE=1e-4 MINIBATCH=512 TRAIN_SEED=2012 FROM="$CHAMPIONS" FROM_POINT="$MADE")
case $ARM in
  # Its HALF-th update kept too, which the drop goes on from.
  control) settings+=(KEEP_FROM=$((FIRST + HALF - 1))) ;;
  seed) settings+=(TRAIN_SEED=2013) ;;
  low) settings+=(RATE=3e-5) ;;
  small) settings+=(MINIBATCH=128) ;;
  drop) settings+=(RATE=3e-5 FROM="$RUNS/control" FROM_POINT="$HALF") ;;
  floor1) settings+=(TRAIN_ARGS="--floor 0.01" KEEP_FROM=$((FIRST + HALF - 1))) ;;
  floor3) settings+=(TRAIN_ARGS="--floor 0.03" KEEP_FROM=$((FIRST + HALF - 1))) ;;
  entropy3) settings+=(TRAIN_ARGS="--entropy-coefficient 0.03" KEEP_FROM=$((FIRST + HALF - 1))) ;;
  entropy5) settings+=(TRAIN_ARGS="--entropy-coefficient 0.05" KEEP_FROM=$((FIRST + HALF - 1))) ;;
  chance1) settings+=(TRAIN_ARGS="--floor 0.01" KEEP_FROM=$((FIRST + HALF - 1))) ;;
  chance3) settings+=(TRAIN_ARGS="--floor 0.03" KEEP_FROM=$((FIRST + HALF - 1))) ;;
  check3) settings+=(TRAIN_ARGS="--floor 0.03") ;;
  check10) settings+=(TRAIN_ARGS="--floor 0.1") ;;
  *)
    echo "ARM names $ARMS_NAMED, not $ARM" >&2
    exit 1
    ;;
esac
mapfile -t decks < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["test"]))' "$CLUSTERS")
for deck in "${decks[@]}"; do
  mkdir -p "$OUT/$ARM/$deck"
  for file in suite.json start.json; do
    if [ ! -f "$MEASURED/$deck/$file" ]; then
      echo "Missing $MEASURED/$deck/$file" >&2
      exit 1
    fi
    [ -f "$OUT/$ARM/$deck/$file" ] || cp "$MEASURED/$deck/$file" "$OUT/$ARM/$deck/$file"
  done
done
env "${settings[@]}" CLUSTERS="$CLUSTERS" START="$START" ARMS=clusters HELD=1 \
  AT_ONCE="$AT_ONCE" THREADS="$THREADS" FIRST="$FIRST" POINTS="$POINT" UPDATES="$UPDATES" \
  RUNS="$RUNS/$ARM" OUT="$OUT/$ARM" PARTS="$PARTS" PYTHON="$PYTHON" \
  bash experiments/commands/cluster-champions.sh
