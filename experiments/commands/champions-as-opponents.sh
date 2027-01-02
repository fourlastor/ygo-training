#!/usr/bin/env bash
# The other decks' champions as a champion's opponents
# (experiments/2027-01-02-champions-as-opponents.md). Run from the repository root, a job of the queue.
#
# speed. What they cost a ring of the champions' own: THEME's champion begun from BASE
# (experiments/commands/champion-costs.sh), LAST updates of its learner for each of COUNTS, the
# champions held in the other seat, 0 the network of many decks alone. The lists of KINDS are shared
# out among so many champions, a kind to each and past that the lists of a kind among several; who
# they are makes no difference to what they cost, so the checkpoints of FOUND serve, each again where
# there are fewer. A count of N:M has an update's duels meet M of N champions (`train --champions-met`).
# Into OUT: the champions of each count, the card's memory as it ran, and the updates
# an hour of the ring over the later half of its updates, once its duels are all in flight.
#
#   PARTS=speed bash experiments/commands/champions-as-opponents.sh
set -euo pipefail
PARTS=${PARTS:-speed}
THEME=${THEME:-blackwings=tl-00156}
COUNTS=${COUNTS:-0 60 160}
LAST=${LAST:-160}
KINDS=${KINDS:-data/deck-clusters/tournament-lists-2011.json}
FOUND=${FOUND:-runs/gen-3/champion-costs/*/base/reading+full/seed-2016/r3/checkpoints/model-*.pt}
RUNS=${RUNS:-runs/gen-3/champions-as-opponents/speed}
OUT=${OUT:-analysis/gen-3/champions-as-opponents/speed}
OF=${OF:-4}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
mkdir -p "$OUT"

if [[ " $PARTS " == *" speed "* ]]; then
  for count in $COUNTS; do
    met=${count#*:}
    [ "$met" != "$count" ] || met=0
    champions=
    if ((${count%:*})); then
      champions=$OUT/champions-$count.json
      "${python[@]}" - "$KINDS" "${count%:*}" "$FOUND" "$champions" <<'PY'
import glob, json, sys
from collections import defaultdict

kinds, count, found, out = sys.argv[1], int(sys.argv[2]), sorted(glob.glob(sys.argv[3])), sys.argv[4]
if not found:
    raise SystemExit(f"No checkpoint at {sys.argv[3]}")
lists = defaultdict(list)
for name, kind in sorted(json.load(open(kinds))["clusters"].items()):
    lists[kind].append(name)
# A champion more for the kind whose champions have the most lists each, until there are enough.
shares = dict.fromkeys(lists, 1)
while sum(shares.values()) < count:
    kind = max(lists, key=lambda kind: len(lists[kind]) / shares[kind])
    if shares[kind] == len(lists[kind]):
        raise SystemExit(f"{count} champions are more than there are lists")
    shares[kind] += 1
plays = [lists[kind][place :: shares[kind]] for kind in lists for place in range(shares[kind])]
named = [{"checkpoint": found[place % len(found)], "plays": some} for place, some in enumerate(plays)]
json.dump(named, open(out, "w"), indent=1)
print(f"{len(named)} champions of {len({one['checkpoint'] for one in named})} checkpoints")
PY
    fi
    (while sleep 5; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
    done > "$OUT/memory-$count.txt" 2> /dev/null) &
    watching=$!
    THEME="$THEME" BEGIN=base PARTS=run LAST="$LAST" POINTS="$LAST" RUNS="$RUNS/$count" \
      OUT="$OUT/$count" DECK_CHAMPIONS="$champions" CHAMPIONS_MET="$met" OF="$OF" PYTHON="$PYTHON" \
      bash "$here/champion-costs.sh" || { kill "$watching"; exit 1; }
    kill "$watching"
  done
  "${python[@]}" - "$RUNS" "$OUT" "${THEME%%=*}" "$OF" $COUNTS <<'PY'
import json, sys
from pathlib import Path

runs, out, theme, of = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for count in sys.argv[5:]:
    (path,) = (runs / count / theme / "base").glob(f"*/seed-*/r{of - 1}/metrics.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    late = rows[len(rows) // 2 :]
    mean = lambda name: sum(float(row.get(name, 0.0)) for row in late) / len(late)
    memory = [int(line) for line in (out / f"memory-{count}.txt").read_text().split()]
    print(
        f"{count:>6s} champions: {of * 3600 / mean('wall_seconds'):6.0f} updates an hour over "
        f"{len(late)} of {len(rows)}; the model's calls {mean('inference_seconds'):.2f} s of "
        f"{mean('wall_seconds'):.2f} an update, {mean('inference_batches'):.0f} of them; duels "
        f"against champions {mean('champion_duels'):.0f}, held {mean('held_duels'):.0f}; the "
        f"card at most {max(memory, default=0)} MiB"
    )
PY
fi
