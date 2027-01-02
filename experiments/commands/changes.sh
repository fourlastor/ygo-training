#!/usr/bin/env bash
# The changes to how a network is trained that are tried one at a time, the same for a champion
# (experiments/commands/what-changes-the-play.sh) and from nothing
# (experiments/commands/from-nothing-changes.sh). Sourced, with NETWORK the options of `train` it
# starts from, RATE the learning rate, LAST the updates the run is to make and MADE those the network
# it begins from had made (0 from nothing):
#
#   changed NAME   adds NAME to NETWORK or to RATE; returns 1 where it is none of these:
#
#     calm      Less left to chance as it trains: the entropy bonus at 0.004 for 0.03, its answers
#               drawn at a temperature of 0.5 for 1, and its past selves at their first choice.
#     tempered  calm's temperature and past selves alone, the entropy bonus as it was.
#     fast      A learning rate of 3e-4 for 1e-4; rate-R one of R.
#     falling   The rate, whatever it is, lowered on a straight line from the run's first update to
#               its last, to a tenth of it (`train --learning-rate-decay`). Of a run that is to end at
#               LAST: it does not go on from there.
#     bonus-B   An entropy bonus of B for 0.03.
#     ach-N     An answer that scores N or more above the mean of its decision's is pushed no higher, nor one
#               as far below it lower (`train --logits-threshold`).
#     twice     Two passes over each update's duels for one.
#     margin    A share of MARGIN of the reward is not the duel's result but how many more cards
#               than the other player a seat has left at its end (`train --margin-weight`).
#     decided   The entropy bonus of a decision counts 1 less the square of what its seat puts the
#               duel's end at, DECIDED at the least (`train --decided-entropy`).
#     rare      An answer's push counted one over the chance it was drawn at, RARE times at most
#               (`train --rare-weight`).
#     thinned   No change in what is learned, but in what is trained on: of the transactions whose
#               answers were drawn at a chance of SURE or over, one in ONE_IN, counted for all of
#               them (`train --thin-sure`), at the square root of two times the rate for half as
#               many of the optimizer's steps.
#     batch-N   Minibatches of N decisions for 512 (1024 or 2048), at the rate that moves as far a
#               duel: a pass of fewer, larger steps, which a card makes in less time.
#     muon      Its layers' matrices stepped by Muon, as far along the directions few decisions ask
#               for as along the common ones, and the rest by Adam (`train --optimizer muon`): steps
#               of the size Adam's have, or muon-SIZE's, a multiple of the rate (Adam's: 0.2).
#
#     lambda-L  An answer's credit reckoned at a λ of L for 0.95 (`train --duel-gae-lambda`): over some
#               one in 1 - L of its seat's transactions after it.
#     upgo      A credit that goes on along what followed for as long as each answer went at least as
#               well as was expected (`train --upgo`).
#     value-V   The value's part in the loss at V for 0.5 (`train --value-coefficient`).
#     normed    What the network's layers give normalised (`train --layer-norm`): another network,
#               from nothing alone.
#     reading   Each answer reads every card of the state apart and every other answer before it is
#               scored, over two layers of attention (`train --answer-layers 2`): another network, from
#               nothing, or from a trained one given the layers first (`tools/widen_checkpoint.py`).
#     reading-N The same over N layers.
#     floor-S   At a share S of the decisions the network search searches, the answer drawn evenly among
#               the network's second to sixth likeliest and not by its chances, one that loses
#               counted by the chance the network gave it (`train --floor`).
#     tidy-S    A share S of the decisions checked for waste, and an answer that leaves the same table
#               and more than another taught over it, a pair at TIDY_WEIGHT transactions
#               (`train --tidy-share`).
#     apart-N   With `tidy`: the better answer may leave something else, if not less, in N of the four
#               other worlds (`train --tidy-apart`).
#     picks-S   With `tidy`: the first card of a share S of its picks checked in the same way
#               (`train --tidy-picks`).
#     odd-S     A share S of its own turns run through ODD_RUNS times from the first command, drawn at
#               ODD_TEMPERATURE, and the one that ends least like the others played in place of the
#               usual one, its duel's result alone paying for it (`train --odd-share`).
#     usual-W   A turn that ends unlike the same turn played by START, the network the run begins
#               from, and by its own past self earns its decisions up to W, one that ends as they do
#               loses it, at USUAL_SHARE of its own turns; START sits in USUAL_DUELS of its duels
#               (`train --usual-penalty`).
#     attending The cards of the state read each other before the state reads their mean, over two
#               layers (`train --board-representation attended-mean`); with `reading` the answers
#               read those cards. Another network, from nothing alone.
#     rows      The cards' rows at ten times the rate (`train --identity-learning-rate-scale 10`).
#
#   settle_rate    once every change is added: the rate for as many of the optimizer's steps as are
#                  left. Where an update takes a part of them, each of as many decisions that say
#                  something as all of theirs, Adam moves as far a duel, by what it learns and by
#                  chance, at the square root of that times the rate. And where it falls, its fall.
#
# Of a setting named twice the last is the one taken.

fewer_steps=1
falls=

changed() {
  case $1 in
    calm)
      NETWORK="$NETWORK --entropy-coefficient 0.004 --rollout-temperature 0.5"
      NETWORK="$NETWORK --past-self-temperature 0"
      ;;
    tempered) NETWORK="$NETWORK --rollout-temperature 0.5 --past-self-temperature 0" ;;
    fast) RATE=3e-4 ;;
    rate-*) RATE=${1#rate-} ;;
    falling) falls=1 ;;
    bonus-*) NETWORK="$NETWORK --entropy-coefficient ${1#bonus-}" ;;
    ach-*) NETWORK="$NETWORK --logits-threshold ${1#ach-}" ;;
    twice) NETWORK="$NETWORK --ppo-epochs 2" ;;
    margin) NETWORK="$NETWORK --margin-weight ${MARGIN:-0.3}" ;;
    decided) NETWORK="$NETWORK --decided-entropy ${DECIDED:-0.1}" ;;
    rare) NETWORK="$NETWORK --rare-weight ${RARE:-10}" ;;
    thinned)
      NETWORK="$NETWORK --thin-sure ${SURE:-0.95} ${ONE_IN:-8}"
      fewer_steps=$((fewer_steps * 2))
      ;;
    batch-*)
      export MINIBATCH=${1#batch-}
      fewer_steps=$((fewer_steps * MINIBATCH / 512))
      ;;
    lambda-*) NETWORK="$NETWORK --duel-gae-lambda ${1#lambda-}" ;;
    upgo) NETWORK="$NETWORK --upgo" ;;
    value-*) NETWORK="$NETWORK --value-coefficient ${1#value-}" ;;
    normed) NETWORK="$NETWORK --layer-norm" ;;
    reading) NETWORK="$NETWORK --answer-layers 2" ;;
    reading-*) NETWORK="$NETWORK --answer-layers ${1#reading-}" ;;
    attending) NETWORK="$NETWORK --board-representation attended-mean" ;;
    floor-*) NETWORK="$NETWORK --floor ${1#floor-}" ;;
    tidy-*)
      NETWORK="$NETWORK --tidy-share ${1#tidy-} --tidy-weight ${TIDY_WEIGHT:-10}"
      NETWORK="$NETWORK --tidy-most 4 --tidy-worlds 4"
      ;;
    apart-*) NETWORK="$NETWORK --tidy-apart ${1#apart-}" ;;
    picks-*) NETWORK="$NETWORK --tidy-picks ${1#picks-}" ;;
    odd-*)
      NETWORK="$NETWORK --odd-share ${1#odd-} --odd-runs ${ODD_RUNS:-8}"
      NETWORK="$NETWORK --odd-temperature ${ODD_TEMPERATURE:-2} --odd-points ${ODD_POINTS:-5}"
      ;;
    usual-*)
      NETWORK="$NETWORK --usual-penalty ${1#usual-} --usual-share ${USUAL_SHARE:-0.125}"
      NETWORK="$NETWORK --usual-start ${START:?START is the network the run begins from}"
      NETWORK="$NETWORK --usual-plays 4 --usual-every ${USUAL_EVERY:-500} --usual-duels ${USUAL_DUELS:-26}"
      ;;
    rows) NETWORK="$NETWORK --identity-learning-rate-scale 10" ;;
    muon) NETWORK="$NETWORK --optimizer muon" ;;
    muon-*) NETWORK="$NETWORK --optimizer muon --muon-size ${1#muon-}" ;;
    *) return 1 ;;
  esac
}

settle_rate() {
  [ "$fewer_steps" = 1 ] ||
    RATE=$(LC_ALL=C awk -v rate="$RATE" -v fewer="$fewer_steps" 'BEGIN { printf "%.3g", rate * sqrt(fewer) }')
  if [ -n "$falls" ]; then
    local low
    low=$(LC_ALL=C awk -v rate="$RATE" 'BEGIN { printf "%.3g", rate / 10 }')
    NETWORK="$NETWORK --learning-rate-decay $low $MADE $((MADE + LAST))"
  fi
}
