#!/usr/bin/env bash
# What a champion of one theme costs from nothing, and begun from a network of many decks, with a theme
# that network learned and with one it never met (experiments/2027-01-01-what-a-champion-costs.md). Run
# from the repository root, a job of the queue. PARTS names what is made, in its order:
#
# run. The champion of THEME, NAME=LIST, the lists of LIST's kind, to LAST updates of its learner
# (experiments/commands/from-nothing-changes.sh): in one seat of every duel a list of the theme, each
# alike, in the other one of LISTS, each kind by the square root of its lists and the lists of a kind
# alike. With BEGIN=base it begins from BASE and learns as gen 3's champions do, by Adam, BASE held in
# the other seat at its first choice; with BEGIN=nothing it begins from nothing and learns as gen 3's
# network of many decks does, by Muon, its own network in both seats and its past selves in some duels.
# Shown and read alike, and neither corrected for waste: a last thousand updates do that, once a network
# plays. A checkpoint every 500 updates; one that has made its updates goes on from there to a larger
# LAST.
#
# measure. BASE and the champion at POINTS, those made, on the theme's lists against EACH lists of the
# other kinds, THIRD in the other seat (experiments/commands/one-kind.sh), into OUT/NAME.
#
# With MEET, a file of champions and the lists each plays, the same games are played against them instead,
# THIRD playing the lists that have none, into OUT/NAME/champions, and the report is of those
# (`evaluate-suite --opponent-champions`).
#
# report. What is measured of THEME so far: each network's share of its games, over SEEDS, and the same as
# points at even strength, 25 times the logarithm of its odds, by which a theme that wins seldom is read
# beside one that wins half.
#
# DECK_CHAMPIONS, a file of other themes' champions and the lists each plays (`train --deck-champions`), seats
# them in BASE's place where the other seat is dealt a list of theirs, from where the run stands on.
#
# NEW is the folder of the theme's lists where they are not of LISTS, and NEW_KINDS names their kinds.
#
#   THEME=blackwings=tl-00156 BEGIN=base bash experiments/commands/champion-costs.sh
set -euo pipefail
THEME=${THEME:?THEME names the theme, NAME=LIST}
BEGIN=${BEGIN:?BEGIN is base or nothing}
PARTS=${PARTS:-run measure report}
SEED=${SEED:-2016}
LAST=${LAST:-4000}
POINTS=${POINTS:-$LAST 2000 1000 500}
BASE=${BASE:-runs/gen-3/tidy-lists-16000/muon+reading+full+tidy-0.03/seed-2016/r3/checkpoints/model-04249.pt}
THIRD=${THIRD:-runs/gen-3/from-nothing/recipe-32000/seed-2016/r3/checkpoints/model-07999.pt}
RUNS=${RUNS:-runs/gen-3/champion-costs}
OUT=${OUT:-analysis/gen-3/champion-costs}
LISTS=${LISTS:-$HOME/ygo-training/tournament-lists-2011}
NEW=${NEW:-}
DECK_CHAMPIONS=${DECK_CHAMPIONS:-}
MEET=${MEET:-}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
NEW_KINDS=${NEW_KINDS:-data/deck-clusters/new-decks-2026-12-25.json}
EACH=${EACH:-96}
SEEDS=${SEEDS:-2012 2013}
OF=${OF:-4}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-24}
STOP_FILE=${STOP_FILE:-}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
name=${THEME%%=*} list=${THEME#*=}
case $BEGIN in
  base) design=reading+full start=$BASE held=$BASE ;;
  nothing) design=muon+reading+full start= held= ;;
  *)
    echo "A champion begins from base or from nothing (BEGIN), not $BEGIN" >&2
    exit 1
    ;;
esac
folders=$LISTS${NEW:+:$NEW}
run=$RUNS/$name/$BEGIN
at=$OUT/$name
games=$at${MEET:+/champions}
mkdir -p "$at"

# The theme's kind beside the kinds of LISTS, and its champion's pairings.
if [ ! -f "$at/kinds.json" ]; then
  "${python[@]}" - "$KINDS" "$NEW_KINDS" "$list" "$at/kinds.json.part" <<'PY'
import json, sys

found, new = (json.load(open(path)) for path in sys.argv[1:3])
named = sys.argv[3]
if named not in found["clusters"]:
    kind = new["clusters"][named]
    at = max(found["clusters"].values()) + 1
    found["clusters"] |= {name: at for name, its in new["clusters"].items() if its == kind}
json.dump(found, open(sys.argv[4], "w"))
PY
  mv "$at/kinds.json.part" "$at/kinds.json"
fi

if [[ " $PARTS " == *" run "* ]]; then
  if [ ! -f "$at/weights.json" ]; then
    "${python[@]}" tools/deck_clusters.py cluster-weights "$at/kinds.json" "$list" --arm roots \
      --output "$at/weights.json.part"
    mv "$at/weights.json.part" "$at/weights.json"
  fi
  learners=$("${python[@]}" -c 'import json, sys
print(",".join(sorted({name for pair in json.load(open(sys.argv[1])) for name in pair.split(">")})))' \
    "$at/weights.json")
  env CHANGES="$design" PARTS=run SEED="$SEED" LAST="$LAST" POINTS="$LAST" RUNS="$run" \
    OUT="$at/runs/$BEGIN" START="$start" HELD="$held" DECK_CHAMPIONS="$DECK_CHAMPIONS" \
    LISTS="$folders" LEARNERS="$learners" \
    WEIGHTS="$at/weights.json" UNSEEN= OF="$OF" WORKERS="$WORKERS" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/from-nothing-changes.sh"
fi

learner=$run/$design/seed-$SEED/r$((OF - 1))
if [[ " $PARTS " == *" measure "* ]]; then
  origin=0
  if [ -f "$learner/run.json" ]; then
    origin=$("${python[@]}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
      "$learner/run.json")
  fi
  networks="base=$BASE"
  for point in $POINTS; do
    made=$(printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + point / OF - 1)))
    if [ -f "$made" ]; then
      networks="$networks $BEGIN-$point=$made"
    else
      echo "Not made yet: $made"
    fi
  done
  KIND="$list" AGAINST="$THIRD" NETWORKS="$networks" OUT="$games" KINDS="$at/kinds.json" CHAMPIONS="$MEET" \
    LISTS="$folders" EACH="$EACH" SEEDS="$SEEDS" DEVICE="$DEVICE" WORKERS="$WORKERS" \
    STOP_FILE="$STOP_FILE" PYTHON="$PYTHON" bash "$here/one-kind.sh"
fi

if [[ " $PARTS " == *" report "* ]]; then
  "${python[@]}" - "$games" <<'PY'
import json, math, sys
from pathlib import Path

found: dict[str, dict[str, tuple[float, int]]] = {}
for path in sorted(Path(sys.argv[1]).glob("*-20*.json")):
    network, seed = path.stem.rsplit("-", 1)
    for case, told in json.loads(path.read_text())["records"][0]["evaluation_suite"].items():
        found.setdefault(network, {})[f"{seed}/{case}"] = (
            told["wins"] + told["draws"] / 2,
            told["games"],
        )
base = found["base"]
for network, its in sorted(found.items(), key=lambda one: (one[0].split("-")[0], int((one[0].split("-") + ["0"])[1]))):
    both = [case for case in its if case in base]
    games = sum(its[case][1] for case in both)
    won = 100 * sum(its[case][0] for case in both) / games
    # Case by case against the base network, on the same deals.
    lead = [100 * (its[case][0] - base[case][0]) / its[case][1] for case in both]
    mean = sum(lead) / len(lead)
    error = math.sqrt(sum((one - mean) ** 2 for one in lead) / (len(lead) - 1) / len(lead))
    even = 25 * math.log(won / (100 - won)) if 0 < won < 100 else math.nan
    print(
        f"{network:16s} {games:6d} games {won:6.2f}%  over the base {mean:+6.2f} ± {error:.2f}"
        f"  at even strength {even:+6.1f}"
    )
PY
fi
