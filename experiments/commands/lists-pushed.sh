#!/usr/bin/env bash
# A network pushed from its usual turns (experiments/2026-12-31-pushed-from-its-usual-turns.md): the
# newest design on the tournament lists of 2011, gone on with from its network after 4,000 updates,
# beside that run's own after 6,000 and 8,000. Run from the repository root, a job of the queue.
#
# CHANGE is one of the two ways of experiments/commands/changes.sh: odd-S, unusual turns tried in a share
# S of its own and paid by their duels alone; or usual-W, a price W on a turn that ends as an ordinary
# network's. The run, what it is measured against and its search are experiments/commands/lists-tidy.sh's
# (LAST, POINTS, PARTS, SEARCHED and the rest as there), the search on two sets of deals: a network's
# large mistakes are read over both.
#
#   CHANGE=odd-0.125 bash experiments/commands/lists-pushed.sh
#   CHANGE=usual-0.2 LAST=4000 POINTS="3000 4000" bash experiments/commands/lists-pushed.sh
set -euo pipefail
case ${CHANGE:?CHANGE is odd-S or usual-W} in
  odd-* | usual-*) ;;
  *)
    echo "CHANGE is odd-S or usual-W, not $CHANGE" >&2
    exit 1
    ;;
esac
of=${PLAIN:-runs/gen-3/what-learns-faster/muon+reading+full/seed-2016/r3/checkpoints}
export CHANGE START=${START:-$of/model-00999.pt}
export BESIDE=${BESIDE:-plain-6000=$of/model-01499.pt plain-8000=$of/model-01999.pt}
export RUNS=${RUNS:-runs/gen-3/pushed-lists} OUT=${OUT:-analysis/gen-3/pushed-lists}
export SEARCH_SEEDS=${SEARCH_SEEDS:-7100 7012}
exec bash "$(dirname "${BASH_SOURCE[0]}")/lists-tidy.sh"
