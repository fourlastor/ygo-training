#!/usr/bin/env bash
# One change at a time to the champion of a theme, to find what makes a network play better
# (experiments/2026-12-25-what-changes-the-play.md): each arm is the champion of
# experiments/commands/theme-champion.sh made again, begun from the same network, on the same lists
# and to the same updates, with one change, and read beside it on the same deals. Run from the
# repository root, an arm a job of the queue.
#
# ARM names the change, or several joined by a plus (calm+margin), each made: one of
# experiments/commands/changes.sh (calm, tempered, fast, twice, margin, rare, thinned, muon), or
#   full. Shown all a player can tell of the duel (`train --seat-view full`), begun from the same
#     network made to read it (tools/widen_checkpoint.py).
#   released. The last 1,000 of margin's made again, from its 3,000, by the result alone.
#   settled. The plain champion's last 1,000 made again, from its 3,000 (its run in PLAIN_RUNS), the
#     entropy bonus lowered over them from 0.03 to SETTLED (`train --entropy-decay`).
#   held. The network it began from in the other seat of every duel, held as it is, at its first
#     choice: the champion's own seat alone is learned from (from-nothing.sh's HELD).
#   longer. No change: the plain champion gone on for as many updates again, from its last (its run
#     in PLAIN_RUNS), measured at half of them and at their end.
#   finish. Named with the changes it is to be finished with (finish+drills+sooner+pairs+windows):
#     1,000 updates of them from the end of longer, the plain champion's 8,000 (its run in RUNS).
#   drills. The decisions of its own seat likeliest to be a large mistake, a share of DRILLED of
#     them, picked by what it says there itself (data/risky-decisions.npz, made by
#     tools/risky_decisions.py): each of the four likeliest answers played on to its next turn,
#     both seats at their first choice, and its score moved by its lead there, a whole push at 30
#     points, the term weighted DRILL_WEIGHT (`train --branch-aimed`).
#   sooner. With drills alone (drills+sooner): each answer read at the next turn's first decision,
#     whichever player's it is (`train --branch-either`).
#   pairs. With drills alone (drills+sooner+pairs): a push moves the answer looked at and the first
#     choice, half each, and no other answer (`train --branch-pairs`), whole at 60 points ahead or
#     behind and not at 30, a small lead's as large.
#   windows. With drills alone (drills+sooner+pairs+windows): the decisions practised picked kind
#     by kind, a share BY_KIND of the Main Phase's commands, of the Battle Phase's, of the chain
#     windows and of the yes or no each, by a reader that is told the duel's numbers too
#     (data/risky-by-kind.npz; `train --branch-kinds`), in place of DRILLED of them all.
#
# PARTS and the rest are theme-champion.sh's own: the run, its measures at POINTS, its search at
# LAST and what it would play at every decision of TAKEN's search, its runs in RUNS/ARM and what is
# read of them in OUT/ARM. The suites, and the measure and the search of the network it begins from,
# are the plain champion's (PLAIN_OUT), brought before anything is made: that machine must hold them.
# PARTS=again searches an arm once more, on the deals of another seed (AGAIN, 7012), and before it the
# plain champion (its run in PLAIN_RUNS) where PLAIN_OUT has none of its on those: what the record
# asks where the first search leaves it open.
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
START_AT=${START_AT:-}
# shellcheck source=experiments/commands/changes.sh
source "$here/changes.sh"
for change in ${ARM//+/ }; do
  ! changed "$change" || continue
  case $change in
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
    finish)
      START_AT=${RUNS%/*}/longer/${THEMES%%=*}/continued-2016/r3/checkpoints/$(
        printf 'model-%05d.pt' $(((TAKEN_LAST + 8000) / 4 - 1))
      )
      # Read at 1,000 beside longer at its end; its first past self is that of 500 of its own.
      export LAST=${LAST:-1000} PAST_EVERY=${PAST_EVERY:-500}
      export POINTS=${POINTS:-500 1000} SEARCHED=${SEARCHED:-1000} ASKED_AT=${ASKED_AT:-1000}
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
    pairs)
      # As hard a push for a point as drills' where the look is within 30.
      NETWORK="$NETWORK --branch-pairs --branch-points 60 --branch-weight 6"
      ;;
    windows)
      # In the place of what drills names before it.
      NETWORK="$NETWORK --branch-share 0 --branch-kinds ${BY_KIND:-0.16 0 0.05 0}"
      NETWORK="$NETWORK --branch-aimed data/risky-by-kind.npz"
      ;;
    *)
      echo "No arm is named $change" >&2
      exit 1
      ;;
  esac
done
# The updates it begins at and makes, for a rate that falls over them.
MADE=$TAKEN_LAST
LAST=${LAST:-4000}
settle_rate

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

if [[ " $PARTS " == *" again "* ]]; then
  env PARTS=again THEMES="$THEMES" RUNS="${PLAIN_RUNS:-runs/gen-3/theme-champion}" OUT="$PLAIN_OUT" \
    TAKEN="$TAKEN" TAKEN_LAST="$TAKEN_LAST" PYTHON="$PYTHON" LAST=4000 SEARCHED=4000 \
    ONE_LIST_SEEDS=none bash "$here/theme-champion.sh"
fi

export THEMES PARTS RUNS OUT TAKEN TAKEN_LAST NETWORK RATE START_AT PYTHON LAST
# No champion of one list is read beside these.
export ONE_LIST_SEEDS=${ONE_LIST_SEEDS:-none}
exec bash "$here/theme-champion.sh"
