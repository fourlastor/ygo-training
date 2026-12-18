#!/usr/bin/env bash
# The run from nothing's search reading (experiments/2026-12-11-from-nothing-tournament-lists.md,
# reading 3, what its sureness costs): at POINT, of the 17 decks, the one whose champion the
# network's rate against is nearest half (each pairing alike, as tools/from_nothing_report.py
# takes them; the first in the order of their names at a tie), then the network search
# (tools/network_search.py, as on 2026-11-29) on the network at POINT and on gen 2's champion of
# the deck, each playing the deck against batch seven held, one game against each deck the
# champion met on its measure's deals (SUITES/DECK/suite.json, as measured beside it).
#
#   SEED=2016 POINT=16000 bash experiments/commands/from-nothing-search.sh
#   SEED=2016 POINT=4000 DECK=agents GAMES=2 SEARCH_OUT=/tmp/trial CHAMPION_OUT=/tmp/trial \
#       bash experiments/commands/from-nothing-search.sh        # a trial
#
# PARTS: "network champion" (default), either alone. A search already there is not made again,
# and a champion's is made once for both seeds (CHAMPION_OUT/champion-DECK), since it is the
# same champion, deck, opponent and deals. DECK names the deck rather than the point's
# measures (OUT/POINT/champion-*.json). THREADS engine threads (24); at the lowest priority.
# With STOP_FILE there, no part begins. With HORIZONS (turns, as "1 2 3"), the network's search
# makes beside it the screens of a value that many turns on (tools/network_search.py --horizons,
# experiments/2026-12-12-value-screen.md), its own answers, results and judgement the same, and
# the plays made for the screens alone stopped at the furthest horizon one reads them at; the
# champion's search is made without them, once for both seeds. With SCREEN, both searches are
# made by a value's screen alone (tools/network_search.py --screen): "agreed" for the one agreed
# on 2026-12-14 (the value two turns on, a bar of 3.09, a lead of 2 points or more), or its turns,
# bar and least lead in points (as "2 3.09 2"); each written apart from the searches by results
# (network-screened, champion-DECK-screened, the numbers named after where they are given).
# Beside each search, its games' searched and plain duels recorded (AT.records.jsonl), which
# `tools/network_search.py story AT.json --game INDEX --to DIRECTORY` tells.
# With LISTS, a folder of lists (data/decks/tournament-lists-2011), the network's search is played
# among them in place of a deck's suite (experiments/2026-12-18-pass-or-activate.md, among the
# lists): GAMES games (514 where none is given), each seat on any of its lists alike, as training's
# duels against itself draw them (tools/network_search.py --lists), the folder named to the
# environment through YGO_EXTRA_DECKS. The network's part alone, and no deck chosen.
set -euo pipefail
cd "$(dirname "$0")/../.."

PYTHON=${PYTHON:-.venv/bin/python}
SEED=${SEED:?SEED, the run from nothing searched: 2012 or 2016}
POINT=${POINT:?POINT, the updates of the learner the network searched has made}
OF=${OF:-4}
RUN=${RUN:-runs/gen-3/from-nothing/seed-$SEED}
OUT=${OUT:-analysis/gen-3/from-nothing/seed-$SEED}
SEARCH_OUT=${SEARCH_OUT:-$OUT/search/$POINT}
CHAMPION_OUT=${CHAMPION_OUT:-analysis/gen-3/from-nothing/search}
PARTS=${PARTS:-network champion}
DECK=${DECK:-}
GAMES=${GAMES:-}
THREADS=${THREADS:-24}
HORIZONS=${HORIZONS:-}
SCREEN=${SCREEN:-}
CHAMPIONS=${CHAMPIONS:-runs/cluster-champions}
SUITES=${SUITES:-analysis/many-teachers/champions}
HELD=${HELD:-runs/expanded-pool/batch-seven-mean/3840.pt}
STOP_FILE=${STOP_FILE:-}
LISTS=${LISTS:-}
mkdir -p "$SEARCH_OUT" "$CHAMPION_OUT"

# The network at POINT: the learner's checkpoint after POINT updates, as from-nothing.sh
# measures it.
learner=$RUN
((OF == 1)) || learner=$RUN/r$((OF - 1))
origin=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["schedule_origin"])' \
  "$learner/run.json")
network=$(printf '%s/checkpoints/model-%05d.pt' "$learner" $((origin + POINT / OF - 1)))

if [ -n "$LISTS" ]; then
  [ "$PARTS" = network ] || { echo "Among lists, the network's search alone: PARTS=network" >&2; exit 2; }
  [ -d "$LISTS" ] || { echo "No folder of lists $LISTS" >&2; exit 1; }
  YGO_EXTRA_DECKS=$(cd "$LISTS" && pwd)${YGO_EXTRA_DECKS:+:$YGO_EXTRA_DECKS}
  export YGO_EXTRA_DECKS
  games_of=(--lists "$LISTS" --games "${GAMES:-514}")
  echo "$(date '+%H:%M') searching among the lists of $LISTS at $POINT updates of seed $SEED"
elif [ -z "$DECK" ]; then
  DECK=$("$PYTHON" - "$OUT/$POINT" "$SEARCH_OUT/deck.txt" <<'EOF'
import sys
from pathlib import Path

sys.path.insert(0, "tools")
from from_nothing_report import pairings, rate

at, told = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(at.glob("champion-*.json"))
rates = {}
for path in files:
    found = pairings(path)
    if found is None:
        sys.exit(f"{path}: the champion's measure is not whole")
    rates[path.stem.removeprefix("champion-")] = rate(found)["rate"]
if len(rates) != 17:
    sys.exit(f"{at}: {len(rates)} champions measured, not the 17")
deck = min(sorted(rates), key=lambda name: abs(rates[name] - 0.5))
told.write_text(
    f"The network's rate against each champion at {at.name} updates, each pairing alike:\n"
    + "".join(f"  {name:16s} {100 * value:5.1f}%\n" for name, value in sorted(rates.items()))
    + f"Searched: {deck}, nearest half.\n",
    encoding="utf8",
)
print(deck)
EOF
)
fi
if [ -z "$LISTS" ]; then
  suite=$SUITES/$DECK/suite.json
  [ -f "$suite" ] || { echo "No suite of the champion of $DECK: $suite" >&2; exit 1; }
  games_of=(--suite "$suite" ${GAMES:+--games "$GAMES"})
  echo "$(date '+%H:%M') searching $DECK at $POINT updates of seed $SEED"
fi

# A search by a screen alone: its option, and what its outputs are named with.
screened=()
named=
if [ -n "$SCREEN" ]; then
  [ -z "$HORIZONS" ] || { echo "A search by a screen alone has no screens beside it" >&2; exit 2; }
  if [ "$SCREEN" = agreed ]; then
    screened=(--screen)
    named=-screened
  else
    # shellcheck disable=SC2206 # the numbers, one word each
    screened=(--screen $SCREEN)
    named=-screened-${SCREEN// /-}
  fi
fi

for part in $PARTS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date '+%H:%M') stopped before the $part's search"
    exit 0
  fi
  measured=()
  beside=()
  case $part in
    network)
      searched=$network
      at=$SEARCH_OUT/network$named
      # shellcheck disable=SC2206 # the turns, one word each
      [ -z "$HORIZONS" ] || beside=(--horizons $HORIZONS)
      ;;
    champion)
      searched=$CHAMPIONS/$DECK-clusters-mean/960.pt
      at=$CHAMPION_OUT/champion-$DECK$named
      [ ! -f "$SUITES/$DECK/clusters-960.json" ] || measured=(--measured "$SUITES/$DECK/clusters-960.json")
      ;;
    *)
      echo "A part is network or champion, not $part" >&2
      exit 2
      ;;
  esac
  [ -f "$searched" ] || { echo "No checkpoint $searched" >&2; exit 1; }
  if [ ! -f "$at.json" ]; then
    nice -n 19 "$PYTHON" tools/network_search.py play "$at.json.part" --checkpoint "$searched" \
      --opponent "$HELD" "${games_of[@]}" --threads "$THREADS" \
      --records "$at.records.jsonl" "${beside[@]}" "${screened[@]}" > "$at.log" 2>&1
    mv "$at.json.part" "$at.json"
  fi
  "$PYTHON" tools/network_search.py report "$at.json" "${measured[@]}" > "$at.txt"
  echo "$(date '+%H:%M') the $part's search: $at.txt"
done
