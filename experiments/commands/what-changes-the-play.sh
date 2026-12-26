#!/usr/bin/env bash
# One change at a time to the champion of a theme, to find what makes a network play better
# (experiments/2026-12-25-what-changes-the-play.md): each arm is the champion of
# experiments/commands/theme-champion.sh made again, begun from the same network, on the same lists
# and to the same updates, with one change, and read beside it on the same deals. Run from the
# repository root, an arm a job of the queue.
#
# ARM names the change, or several joined by a plus (calm+margin), each made:
#   calm. Less left to chance as it trains: the entropy bonus at 0.004 for 0.03, its answers drawn
#     at a temperature of 0.5 for 1, and its past selves at their first choice.
#   tempered. calm's temperature and past selves alone, the entropy bonus left at 0.03.
#   fast. A learning rate of 3e-4 for 1e-4.
#   twice. Two passes over each update's duels for one.
#   full. Shown all a player can tell of the duel (`train --seat-view full`), begun from the same
#     network made to read it (tools/widen_checkpoint.py).
#   margin. A share of MARGIN of the reward is not the duel's result but how many more cards than
#     the other player a seat has left at its end (`train --margin-weight`).
#   released. The last 1,000 of margin's made again, from its 3,000, by the result alone.
#   settled. The plain champion's last 1,000 made again, from its 3,000 (its run in PLAIN_RUNS), the
#     entropy bonus lowered over them from 0.03 to SETTLED (`train --entropy-decay`).
#   held. The network it began from in the other seat of every duel, held as it is, at its first
#     choice: the champion's own seat alone is learned from (from-nothing.sh's HELD).
#   rare. An answer's push counted one over the chance it was drawn at, RARE times at most
#     (`train --rare-weight`).
#   thinned. No change in what is learned, but in what is trained on: of the transactions whose
#     answers were drawn at a chance of SURE or over, one in ONE_IN, counted for all of them
#     (`train --thin-sure`): it tells what the time saved costs. At the square root of two times
#     the rate, for half as many of the optimizer's steps.
#   longer. No change: the plain champion gone on for as many updates again, from its last (its run
#     in PLAIN_RUNS), measured at half of them and at their end.
#   drills. The decisions of its own seat likeliest to be a large mistake, a share of DRILLED of
#     them, picked by what it says there itself (data/risky-decisions.npz, made by
#     tools/risky_decisions.py): each of the four likeliest answers played on to its next turn,
#     both seats at their first choice, and its score moved by its lead there, a whole push at 30
#     points, the term weighted DRILL_WEIGHT (`train --branch-aimed`).
#   sooner. With drills alone (drills+sooner): each answer read at the next turn's first decision,
#     whichever player's it is (`train --branch-either`).
#
# PARTS and the rest are theme-champion.sh's own: the run, its measures at POINTS, its search at
# LAST and what it would play at every decision of TAKEN's search, its runs in RUNS/ARM and what is
# read of them in OUT/ARM. The suites, and the measure and the search of the network it begins from,
# are the plain champion's (PLAIN_OUT), brought before anything is made: that machine must hold them.
#
#   ARM=calm bash experiments/commands/what-changes-the-play.sh
set -euo pipefail
ARM=${ARM:?ARM names the change, as calm}
THEMES=${THEMES:-blackwings=tl-00156}
PARTS=${PARTS:-run measure search ask}
RUNS=${RUNS:-runs/gen-3/what-changes-the-play}/$ARM
OUT=${OUT:-analysis/gen-3/what-changes-the-play}/$ARM
PLAIN_OUT=${PLAIN_OUT:-analysis/gen-3/theme-champion}
TAKEN=${TAKEN:-runs/gen-3/from-nothing/arms-entropy-0.03/taken/seed-2016}
TAKEN_LAST=${TAKEN_LAST:-16000}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
NETWORK="--card-rows cards --member-values levels --effect-index kinds --seat-view kept"
NETWORK="$NETWORK --entropy-coefficient 0.03"
RATE=${RATE:-1e-4}
fewer_steps=1
START_AT=${START_AT:-}
for change in ${ARM//+/ }; do
  case $change in
    # The last of a setting named twice is the one taken.
    calm)
      NETWORK="$NETWORK --entropy-coefficient 0.004 --rollout-temperature 0.5"
      NETWORK="$NETWORK --past-self-temperature 0"
      ;;
    tempered) NETWORK="$NETWORK --rollout-temperature 0.5 --past-self-temperature 0" ;;
    fast) RATE=3e-4 ;;
    twice) NETWORK="$NETWORK --ppo-epochs 2" ;;
    margin) NETWORK="$NETWORK --margin-weight ${MARGIN:-0.3}" ;;
    rare) NETWORK="$NETWORK --rare-weight ${RARE:-10}" ;;
    thinned)
      NETWORK="$NETWORK --thin-sure ${SURE:-0.95} ${ONE_IN:-8}"
      fewer_steps=2
      ;;
    full)
      NETWORK=${NETWORK/--seat-view kept/--seat-view full}
      START_AT=$RUNS/start.pt
      # It is shown what no other network is, and is asked at no other's decisions.
      PARTS=${PARTS/ ask/}
      ;;
    held)
      HELD=${HELD:-$(printf '%s/r3/checkpoints/model-%05d.pt' "$TAKEN" $((TAKEN_LAST / 4 - 1)))}
      export HELD
      ;;
    longer)
      START_AT=${PLAIN_RUNS:-runs/gen-3/theme-champion}/${THEMES%%=*}/continued-2016/r3/checkpoints/$(
        printf 'model-%05d.pt' $(((TAKEN_LAST + 4000) / 4 - 1))
      )
      export POINTS=${POINTS:-2000 4000} ASKED_AT=${ASKED_AT:-4000}
      ;;
    settled)
      # The learner's updates as its checkpoints count them: those its last 1,000 begin and end at.
      made=$((TAKEN_LAST + 3000))
      NETWORK="$NETWORK --entropy-decay ${SETTLED:-0.003} $made $((made + 1000))"
      START_AT=${PLAIN_RUNS:-runs/gen-3/theme-champion}/${THEMES%%=*}/continued-2016/r3/checkpoints/$(
        printf 'model-%05d.pt' $((made / 4 - 1))
      )
      # Read at 1,000 beside the plain champion at 4,000, as `released`.
      export LAST=1000 POINTS=1000 SEARCHED=1000 ASKED_AT=1000 PAST_EVERY=500
      ;;
    released)
      # What is read of it at 1,000 is read beside the plain champion at 4,000.
      START_AT=${RUNS%/*}/margin/${THEMES%%=*}/continued-2016/r3/checkpoints/$(
        printf 'model-%05d.pt' $(((TAKEN_LAST + 3000) / 4 - 1))
      )
      export LAST=1000 POINTS=1000 SEARCHED=1000 ASKED_AT=1000
      # It has no past self of before its start: the first is that of 500 of its own updates.
      export PAST_EVERY=500
      ;;
    drills)
      NETWORK="$NETWORK --branch-share ${DRILLED:-0.05} --branch-aimed data/risky-decisions.npz"
      NETWORK="$NETWORK --branch-most 4 --branch-points 30 --branch-weight ${DRILL_WEIGHT:-3}"
      ;;
    sooner) NETWORK="$NETWORK --branch-either" ;;
    *)
      echo "No arm is named $change" >&2
      exit 1
      ;;
  esac
done
# Where an update takes a part of the optimizer's steps, each of as many decisions that say
# something as all of theirs, Adam moves as far a duel, by what it learns and by chance, at the
# square root of that times the rate.
[ "$fewer_steps" = 1 ] ||
  RATE=$(LC_ALL=C awk -v rate="$RATE" -v fewer="$fewer_steps" 'BEGIN { printf "%.3g", rate * sqrt(fewer) }')

for theme in $THEMES; do
  name=${theme%%=*}
  for part in suite.json lists.json searched.json taken; do
    [ -e "$OUT/$name/$part" ] && continue
    if [ ! -e "$PLAIN_OUT/$name/$part" ]; then
      echo "Missing $PLAIN_OUT/$name/$part, the plain champion's" >&2
      exit 1
    fi
    mkdir -p "$OUT/$name"
    cp -r "$PLAIN_OUT/$name/$part" "$OUT/$name/$part.part"
    # What the plain champions would play there is theirs.
    rm -f "$OUT/$name/$part.part"/*/asked.*
    mv "$OUT/$name/$part.part" "$OUT/$name/$part"
  done
done
if [ "$START_AT" = "$RUNS/start.pt" ] && [ ! -f "$START_AT" ]; then
  mkdir -p "$RUNS"
  "${python[@]}" tools/widen_checkpoint.py \
    "$(printf '%s/r3/checkpoints/model-%05d.pt' "$TAKEN" $((TAKEN_LAST / 4 - 1)))" \
    --seat-view full --output "$START_AT"
fi

export THEMES PARTS RUNS OUT TAKEN TAKEN_LAST NETWORK RATE START_AT PYTHON
# No champion of one list is read beside these.
export ONE_LIST_SEEDS=${ONE_LIST_SEEDS:-none}
exec bash "$here/theme-champion.sh"
