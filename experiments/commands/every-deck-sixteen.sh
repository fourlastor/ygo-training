#!/usr/bin/env bash
# The second reading of the distillation of every deck, measured longer
# (experiments/2026-11-17-champions-distilled.md, its design of 2026-12-09): at four games
# against each deck met it lay within a quarter of a point of no difference from
# `37m-record` (+0.24 ± 0.05 points, read on 2026-12-12), and such a reading is measured
# longer, up to the full sixteen games of its decks. Run from the repository root on the
# CUDA machine.
#
# measure. The student at POINT updates on the 256's decks alone (FIRST_TEACHERS' test
# decks), the full sixteen games against each deck met, the first case of the champions'
# suites (tools/deck_clusters.py cut-suite --games 16): the deals `37m-record` played
# there. OUT/before links those decks' folders of FROM/before, the champions' measures the
# student was read beside, and the measure is the student's own
# (experiments/commands/teachers-512.sh, PARTS=measure: its threads, groups and seed), into
# OUT/37m/cluster-CLUSTER/DECK/student-POINT.json, with its distilled report
# (OUT/37m/report.txt).
#
# report. tools/every_deck_report.py on those decks, `37m-record` at 4,096 updates on the
# same deals: reading 2 at sixteen games, with reading 1 on those decks told beside
# (OUT/report-37m.txt).
#
#   bash experiments/commands/every-deck-sixteen.sh
set -euo pipefail
PARTS=${PARTS:-measure report}
FIRST_TEACHERS=${FIRST_TEACHERS:-data/deck-clusters/batch-seven-teachers-256.json}
FROM=${FROM:-analysis/gen2-students-512}
OUT=${OUT:-$FROM/sixteen}
RUNS=${RUNS:-runs/gen2-students-512}
RECORD=${RECORD:-analysis/gen2-students-256-record/37m}
POINT=${POINT:-8192}
GAMES=${GAMES:-16}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")

for path in "$FIRST_TEACHERS" "$RUNS/37m/student-mean/$POINT.pt"; do
  if [ ! -f "$path" ]; then
    echo "Missing $path" >&2
    exit 1
  fi
done

if [[ " $PARTS " == *" measure "* ]]; then
  # Each of the 256's decks, its cluster's folder of FROM/before linked into OUT/before.
  python3 - "$FIRST_TEACHERS" "$FROM/before" "$OUT/before" <<'EOF'
import json, sys
from pathlib import Path

teachers = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
source, target = Path(sys.argv[2]).resolve(), Path(sys.argv[3])
for deck in teachers["test"]:
    name = Path(f"cluster-{teachers['clusters'][deck]}") / deck
    if not (source / name / "suite.json").is_file():
        raise SystemExit(f"Missing {source / name / 'suite.json'}")
    (target / name).parent.mkdir(parents=True, exist_ok=True)
    if not (target / name).is_symlink():
        (target / name).symlink_to(source / name, target_is_directory=True)
print(f"{len(teachers['test'])} decks linked into {target}")
EOF
  # FIRST_TEACHERS as the teachers' file: the decks the measure checks and reads are its
  # test decks (their clusters and the decks held out are the 512's).
  env PARTS=measure TEACHERS_FILE="$FIRST_TEACHERS" BEFORE="$OUT/before" OUT="$OUT" \
    RUNS="$RUNS" POINTS="$POINT" UPDATES="$POINT" LAST="$POINT" MEASURE_GAMES="$GAMES" \
    HELD_LEARNERS=0 PYTHON="$PYTHON" bash "$here/teachers-512.sh"
fi

if [[ " $PARTS " == *" report "* ]]; then
  "${python[@]}" tools/every_deck_report.py "$FIRST_TEACHERS" "$OUT/before" "$OUT/37m" \
    --points "$POINT" --record "$RECORD" --record-teachers "$FIRST_TEACHERS" \
    --runs "$RUNS/37m" --output "$OUT/report-37m.json" | tee "$OUT/report-37m.txt"
fi
