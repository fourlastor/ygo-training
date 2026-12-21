#!/usr/bin/env bash
# The arms of the network's two by two from nothing (experiments/2026-12-12-width-and-card-rows.md):
# networks other than seed B's 7M of two halves, each made, read and exploited as
# experiments/commands/from-nothing.sh made seed B's, from the network of SEED, to LAST
# updates of the learner. ARMS names them:
#
#   16m        16M (embedding 192, hidden 384), a card's identity two halves
#   rows       7M, a card's identity a row of its own (`train --card-rows cards`)
#   16m-rows   16M, a row of its own
#
# and the screens of the network's reading and its optimizer
# (experiments/2026-12-16-answers-adamw-clip-screens.md), each 7M of two halves:
#
#   answers    an answer's members read in levels and its effect as one of sixteen
#              (`train --member-values levels --effect-index kinds`, format 18)
#   adamw      AdamW of a decay of 0.01 (`train --weight-decay 0.01`)
#   clip-NORM  each step's gradient clipped to NORM, 0 none (`train --max-grad-norm NORM`); built,
#              not run
#
# and the state's cards attending to each other (experiments/2026-12-16-attention-from-nothing.md):
#
#   attention  the mean of the cards of the seat's view once each has read the others, two layers
#              of four heads 96 wide (`train --board-representation attended-mean`, format 19)
#
# and what the seat keeps (experiments/2026-12-17-kept-cards-and-belief-head.md):
#
#   kept       7M of two halves whose seat is shown the other player's cards it saw and can still
#              tell apart, in training and at play (`train --seat-view kept`, format 20)
#   belief     7M of two halves with a head beside it, in training only, that guesses the other
#              player's hidden cards, its gradient given the network at BELIEF_WEIGHT
#              (`train --belief-head --belief-head-weight BELIEF_WEIGHT`), the weight
#              experiments/commands/belief-probe.sh fixed
#
# and the changes gen 3 takes, with and without attention and the critic that sees the hidden
# cards (experiments/2026-12-21-attention-with-sighted-critic.md):
#
#   taken          a row each, an answer's members and effects, the kept view, together
#                  (`train --card-rows cards --member-values levels --effect-index kinds
#                  --seat-view kept`, format 20)
#   taken-sighted  the same, its cards attending (`--board-representation attended-mean`) and a
#                  critic in training only that sees the hidden cards and the next five of each
#                  Deck (`--critic --critic-deck 5`), handed on in the ring with the network
#
# PARTS names what is made, as from-nothing.sh's do, part by part: the run of every arm at
# once on the card, through one MPS server (experiments/commands/at-once.sh), each begun
# STAGGER seconds after the one before it, so that their first updates, which ready each
# run's kernels and cache, do not fall together; or with one arm through its ring's own.
# Every other part arm by arm, each as from-nothing.sh makes it.
# An arm's runs, its readings and its exploiters' runs are its own: ARMS_RUNS/ARM/seed-SEED,
# ARMS_OUT/ARM/seed-SEED and ARMS_RUNS/ARM/exploit. The readings' suites, the exploiters'
# pairings and their suites are seed B's; the anchors are not made here. Every other setting
# is given to from-nothing.sh as it is given here (THREADS, AT_ONCE, HOURS, STOP_FILE...).
#
# ENTROPY, where set, is every arm's entropy bonus (`train --entropy-coefficient`): the recipe
# gen 3 takes from 2026-12-16 (experiments/2026-12-13-both-dials-long-run.md), whose 7M of two
# halves is the entropy arm of experiments/commands/from-nothing-dials.sh. Its arms' folders are
# then ARMS_RUNS and ARMS_OUT with -entropy-ENTROPY, apart from seed B's recipe's.
#
#   ARMS="16m rows" PARTS=run HOURS=3 bash experiments/commands/from-nothing-arms.sh
#   ARMS=rows ENTROPY=0.03 PARTS=run HOURS=2.5 bash experiments/commands/from-nothing-arms.sh
#   ARMS=answers ENTROPY=0.03 LAST=4000 PARTS=run HOURS=2.5 bash experiments/commands/from-nothing-arms.sh
#   ARMS=attention ENTROPY=0.03 PARTS=run HOURS=3 bash experiments/commands/from-nothing-arms.sh
#   ARMS=kept ENTROPY=0.03 LAST=4000 PARTS=run HOURS=2.5 bash experiments/commands/from-nothing-arms.sh
#   ARMS=belief BELIEF_WEIGHT=0.1 ENTROPY=0.03 PARTS=run HOURS=3 bash experiments/commands/from-nothing-arms.sh
set -euo pipefail
ARMS=${ARMS:?ARMS names the arms, of 16m, rows, 16m-rows, answers, adamw, clip-NORM, attention, kept, belief, taken and taken-sighted}
BELIEF_WEIGHT=${BELIEF_WEIGHT:-}
PARTS=${PARTS:-run measure exploit report}
SEED=${SEED:-2016}
LAST=${LAST:-16000}
ENTROPY=${ENTROPY:-}
recipe=${ENTROPY:+-entropy-$ENTROPY}
ARMS_RUNS=${ARMS_RUNS:-runs/gen-3/from-nothing/arms$recipe}
ARMS_OUT=${ARMS_OUT:-analysis/gen-3/from-nothing/arms$recipe}
DEVICE=${DEVICE:-cuda}
STOP_FILE=${STOP_FILE:-}
STAGGER=${STAGGER:-180}
# The measures at a time of each arm's measure part, from-nothing.sh's.
MEASURES=${AT_ONCE:-4}
LOGS=$ARMS_OUT/logs
here=$(dirname "${BASH_SOURCE[0]}")
arms=()
for arm in $ARMS; do
  case $arm in
    16m | rows | 16m-rows | answers | adamw | attention | kept | taken | taken-sighted) arms+=("$arm") ;;
    belief)
      if [ -z "$BELIEF_WEIGHT" ]; then
        echo "The belief arm gives the network its head's gradient at BELIEF_WEIGHT, the probe's" >&2
        exit 1
      fi
      arms+=("$arm")
      ;;
    clip-*)
      if ! [[ ${arm#clip-} =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "A clip's arm names its norm, clip-0.25 or clip-0 for none, not $arm" >&2
        exit 1
      fi
      arms+=("$arm")
      ;;
    *)
      echo "An arm is 16m, rows, 16m-rows, answers, adamw, clip-NORM, attention, kept, belief, taken" \
        "or taken-sighted, not $arm" >&2
      exit 1
      ;;
  esac
done

# The changes gen 3 takes, together.
taken="--card-rows cards --member-values levels --effect-index kinds --seat-view kept"

# network ARM: the options of `train` that make its network, and the recipe's bonus.
network() {
  local options
  case $1 in
    16m) options="--embedding-dim 192 --hidden-dim 384" ;;
    rows) options="--card-rows cards" ;;
    16m-rows) options="--embedding-dim 192 --hidden-dim 384 --card-rows cards" ;;
    answers) options="--member-values levels --effect-index kinds" ;;
    adamw) options="--weight-decay 0.01" ;;
    clip-*) options="--max-grad-norm ${1#clip-}" ;;
    attention) options="--board-representation attended-mean" ;;
    kept) options="--seat-view kept" ;;
    belief) options="--belief-head --belief-head-weight $BELIEF_WEIGHT" ;;
    taken) options="$taken" ;;
    taken-sighted) options="$taken --board-representation attended-mean --critic --critic-deck 5" ;;
  esac
  echo "$options${ENTROPY:+ --entropy-coefficient $ENTROPY}"
}

# arm ARM PART MPS: from-nothing.sh's PART of ARM, its ring through an MPS server of its own
# where MPS is 1, through the one it is given where 0.
arm() {
  env PARTS="$2" MPS="$3" SEED="$SEED" LAST="$LAST" NETWORK="$(network "$1")" \
    RUN="$ARMS_RUNS/$1/seed-$SEED" OUT="$ARMS_OUT/$1/seed-$SEED" \
    LOGS="$ARMS_OUT/$1/seed-$SEED/logs" EXPLOIT_RUNS="$ARMS_RUNS/$1/exploit" ANCHORS= \
    AT_ONCE="$MEASURES" DEVICE="$DEVICE" STOP_FILE="$STOP_FILE" bash "$here/from-nothing.sh"
}

AT_ONCE=${#arms[@]}
# shellcheck source=experiments/commands/at-once.sh
source "$here/at-once.sh"
for part in $PARTS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $part does not begin"
    break
  fi
  if [ "$part" = run ] && ((${#arms[@]} > 1)); then
    # Every arm's ring at once, through this script's server.
    for index in "${!arms[@]}"; do
      ((index == 0)) || sleep "$STAGGER"
      at_once "${arms[$index]}" arm "${arms[$index]}" run 0
    done
    all_done
  else
    for name in "${arms[@]}"; do
      echo "$(date +%H:%M) $name: $part"
      arm "$name" "$part" 1
    done
  fi
done
