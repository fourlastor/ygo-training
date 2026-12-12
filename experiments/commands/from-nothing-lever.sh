#!/usr/bin/env bash
# The run from nothing with EDOPro's pass lever (experiments/2026-12-12-pass-lever-from-nothing.md):
# seed B's recipe from seed B's network (SEED, experiments/commands/from-nothing.sh), every chain
# window that may be passed and holds no special answer by the engine's count passed for it, in
# its training and at play (`train --chain-pass`, `evaluate-suite --chain-pass`), its past selves
# sitting with the lever as it does (`pool._setups`). To LAST updates of the learner, read at
# POINTS on the readings' suites as seed B is read at them. Its run and readings are its own,
# RUN and OUT; the suites are seed B's. No exploiters, and no measure against its own point
# before, which would sit without the lever. PARTS as from-nothing.sh's (run, measure, report);
# every other setting is given to from-nothing.sh as it is given here (THREADS, OF, AT_ONCE,
# HOURS, STOP_FILE...).
#
#   PARTS=run HOURS=3 bash experiments/commands/from-nothing-lever.sh
set -euo pipefail
SEED=${SEED:-2016}
here=$(dirname "${BASH_SOURCE[0]}")
exec env PARTS="${PARTS:-run measure report}" SEED="$SEED" LAST="${LAST:-4000}" \
  POINTS="${POINTS:-500 1000 2000 4000}" NETWORK="--chain-pass" PLAY="--chain-pass" \
  RUN="${RUN:-runs/gen-3/from-nothing/pass-lever/seed-$SEED}" \
  OUT="${OUT:-analysis/gen-3/from-nothing/pass-lever/seed-$SEED}" \
  EXPLOIT_RUNS="${EXPLOIT_RUNS:-runs/gen-3/from-nothing/pass-lever/exploit}" ANCHORS= \
  bash "$here/from-nothing.sh"
