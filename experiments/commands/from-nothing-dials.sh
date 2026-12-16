#!/usr/bin/env bash
# Two dials of a network's sureness from nothing (experiments/2026-12-12-sureness-dials-from-nothing.md):
# seed B's run from seed B's network (SEED, experiments/commands/from-nothing.sh) again with a
# change to its loss in each arm, everything else as the pass lever's arm
# (experiments/commands/from-nothing-lever.sh) but the lever, which none has, in training or at
# play, and no chain window withheld:
#
#   entropy  the entropy bonus at ENTROPY, 0.03, rather than 0.01 (`train --entropy-coefficient`)
#   ach      ACH's threshold at THRESHOLD, 5 (`train --logits-threshold`)
#   both     the two together (experiments/2026-12-13-both-dials-long-run.md, to 16,000 updates)
#   both-first  the two together, the past selves at their first choice rather than drawing
#            (`train --past-self-temperature 0`; experiments/2026-12-15-past-selves-first-choice.md
#            as designed)
#   entropy-first  the entropy bonus alone, the past selves at their first choice (the same
#            record, as run from 2026-12-16)
#   plain    neither: seed B's recipe from the network of SEED, the control of another seed's
#            arms (experiments/2026-12-13-dials-second-seed.md, SEED=2012)
#
# To LAST updates of the learner, read at POINTS on the readings' suites as seed B is read at
# them. Each arm's runs and readings are its own, RUNS/ARM/seed-SEED and OUTS/ARM/seed-SEED; the
# suites are seed B's. Run from the repository root, a part a job of the queue. PARTS names what
# is made, in its order; ARMS which arms (entropy and ach by default):
#
# run. The arms' rings at once on one card, each a ring of OF runs with THREADS of the
# machine's threads (THREADS / OF to each run), through one MPS server started here
# (experiments/commands/at-once.sh), which their runs reach through the pipes it names and
# start none of their own. Each stops as from-nothing.sh's run does (HOURS, STOP_FILE) and goes
# on from where it stands when started again. With one arm, its ring alone, as from-nothing.sh
# runs it. Both at once need some 100 GB of the machine's memory, each of their eight runs some
# 12 GB: on the CUDA machine (91 GB) they run one after the other, ARMS=entropy then ARMS=ach,
# each with THREADS=20 as the pass lever's arm.
#
# measure, exploit, report. Each arm's in turn, as from-nothing.sh makes them, AT_ONCE measures
# at a time; exploiters only where PARTS names them (the long run's, at its confirmed marks'
# points and at EXPLOIT_AT), under RUNS/ARM/exploit. SAMPLED and EXPLOIT_AT, where set, are
# from-nothing.sh's.
#
#   PARTS=run HOURS=15.5 bash experiments/commands/from-nothing-dials.sh
#   ARMS=both LAST=4000 POINTS="500 1000 2000 4000 8000 16000" PARTS=run THREADS=20 \
#     bash experiments/commands/from-nothing-dials.sh
set -euo pipefail
PARTS=${PARTS:-run measure report}
ARMS=${ARMS:-entropy ach}
SEED=${SEED:-2016}
LAST=${LAST:-4000}
POINTS=${POINTS:-500 1000 2000 4000}
ENTROPY=${ENTROPY:-0.03}
THRESHOLD=${THRESHOLD:-5}
RUNS=${RUNS:-runs/gen-3/from-nothing/dials}
OUTS=${OUTS:-analysis/gen-3/from-nothing/dials}
THREADS=${THREADS:-10}
DEVICE=${DEVICE:-cuda}
# The measures' own: AT_ONCE is this script's below, for its arms.
MEASURES_AT_ONCE=${AT_ONCE:-4}
here=$(dirname "${BASH_SOURCE[0]}")
read -ra arms <<< "$ARMS"
for name in "${arms[@]}"; do
  case $name in
    entropy | ach | both | both-first | entropy-first | plain) ;;
    *)
      echo "An arm is entropy, ach, both, both-first, entropy-first or plain, not $name" >&2
      exit 1
      ;;
  esac
done

# arm NAME PARTS MPS: from-nothing.sh for the arm NAME, making PARTS; MPS=0 where its runs reach
# a server started here.
arm() {
  local name=$1 parts=$2 mps=$3 network
  case $name in
    entropy) network="--entropy-coefficient $ENTROPY" ;;
    ach) network="--logits-threshold $THRESHOLD" ;;
    both) network="--entropy-coefficient $ENTROPY --logits-threshold $THRESHOLD" ;;
    both-first)
      network="--entropy-coefficient $ENTROPY --logits-threshold $THRESHOLD --past-self-temperature 0"
      ;;
    entropy-first) network="--entropy-coefficient $ENTROPY --past-self-temperature 0" ;;
    plain) network= ;;
  esac
  env PARTS="$parts" SEED="$SEED" LAST="$LAST" POINTS="$POINTS" NETWORK="$network" PLAY= \
    RUN="$RUNS/$name/seed-$SEED" OUT="$OUTS/$name/seed-$SEED" LOGS="$OUTS/$name/seed-$SEED/logs" \
    EXPLOIT_RUNS="$RUNS/$name/exploit" ANCHORS= THREADS="$THREADS" DEVICE="$DEVICE" \
    AT_ONCE="$MEASURES_AT_ONCE" MPS="$mps" bash "$here/from-nothing.sh"
}

if [[ " $PARTS " == *" run "* ]]; then
  if ((${#arms[@]} == 1)); then
    arm "${arms[0]}" run "${MPS:-1}"
  else
    AT_ONCE=${#arms[@]}
    LOGS=$OUTS/logs
    # shellcheck source=experiments/commands/at-once.sh
    source "$here/at-once.sh"
    for name in "${arms[@]}"; do
      at_once "$name" arm "$name" run 0
    done
    all_done
  fi
fi

later=()
for part in measure exploit report; do
  [[ " $PARTS " != *" $part "* ]] || later+=("$part")
done
if ((${#later[@]})); then
  for name in "${arms[@]}"; do
    arm "$name" "${later[*]}" "${MPS:-1}"
  done
fi
