#!/usr/bin/env bash
# Every answer a turn on (experiments/2026-12-17-every-answer-a-turn-on.md): the entropy arm's
# ring (experiments/commands/from-nothing-dials.sh, ENTROPY_RUN) as it stood at FROM updates of
# its learner, taken on with a share of its learner's first decisions of a transaction branched:
# every answer played on a turn in the duel's own world and its score moved by its lead there
# (`train --branch-share`, ygo_training/branches.py). Everything else is that ring's:
# from-nothing.sh's run of seed SEED's network, the entropy bonus at ENTROPY, past selves
# drawing. On the CUDA machine that ring stands at FROM at the pins its first 4,000 updates were
# made at; the control went on from a copy of it across a move of the pins (`train
# --new-pins`), and so does every ring here, at main's pins (NEW_PINS, a move only where the
# pins differ). Run from the repository root, a part a job of the queue. PARTS names what is
# made, in its order:
#
# start. RUN as the entropy arm's ring stood at FROM (tools/every_answer.py start): each run's
# checkpoint there, the learner's every one before it (its past selves among them), their
# records to there, its past selves taken from RUN's own learner. The checkpoints are hard
# links: nothing of the entropy arm's is written. Made where RUN is not there.
#
# dose. For each share of SHARES, a start of its own (RUNS/dose-SHARE) taken on DOSE updates of
# its learner, one after the other, a share of 0 first: the recipe without the update, on the
# same card from the same start; then each one's learner updates an hour against that one's
# (tools/every_answer.py pace), into OUTS/dose.txt. The dose is the largest share that keeps
# two thirds of them.
#
# run. RUN's ring at SHARE to LAST updates of its learner, stopping as from-nothing.sh's run does
# (HOURS, STOP_FILE) and going on from where it stands when started again.
#
# measure. The arm at POINTS as from-nothing.sh measures a learner (its readings' suites, against
# batch seven, gen 2's student, the pilots and gen 2's champions), its drawn answers at SAMPLED.
#
#   PARTS="start dose" THREADS=20 bash experiments/commands/every-answer.sh
#   PARTS=run SHARE=0.02 THREADS=20 HOURS=6 bash experiments/commands/every-answer.sh
set -euo pipefail
PARTS=${PARTS:-start dose}
SEED=${SEED:-2016}
OF=${OF:-4}
FROM=${FROM:-4000}
LAST=${LAST:-8000}
ENTROPY=${ENTROPY:-0.03}
ENTROPY_RUN=${ENTROPY_RUN:-runs/gen-3/from-nothing/dials/entropy/seed-$SEED}
RUNS=${RUNS:-runs/gen-3/from-nothing/every-answer}
OUTS=${OUTS:-analysis/gen-3/from-nothing/every-answer}
RUN=${RUN:-$RUNS/branches/seed-$SEED}
OUT=${OUT:-$OUTS/branches/seed-$SEED}
SHARE=${SHARE:-}
SHARES=${SHARES:-0 0.01 0.02 0.04 0.08}
DOSE=${DOSE:-100}
POINTS=${POINTS:-5000 6000 8000}
SAMPLED=${SAMPLED:-$LAST}
THREADS=${THREADS:-20}
DEVICE=${DEVICE:-cuda}
STOP_FILE=${STOP_FILE:-}
HOURS=${HOURS:-}
NEW_PINS=${NEW_PINS-1}
PYTHON=${PYTHON:-}
python=(uv run python)
[ -z "$PYTHON" ] || python=("$PYTHON")
here=$(dirname "${BASH_SOURCE[0]}")
# The checkpoint of each run of the ring at FROM updates of its learner.
version=$((FROM / OF - 1))

# ring RUN OUT SHARE LAST PARTS: from-nothing.sh's PARTS of the ring of RUN, its decisions
# branched at SHARE where one is given. No exploiter is made here: EXPLOIT_AT, by default the
# ring's LAST (a dose's is no point of POINTS, which from-nothing.sh refuses), is SAMPLED.
ring() {
  env PARTS="$5" SEED="$SEED" OF="$OF" LAST="$4" POINTS="$POINTS" SAMPLED="$SAMPLED" \
    EXPLOIT_AT="$SAMPLED" \
    NETWORK="--entropy-coefficient $ENTROPY${3:+ --branch-share $3}" PLAY= RUN="$1" OUT="$2" \
    LOGS="$2/logs" EXPLOIT_RUNS="$RUNS/exploit" ANCHORS= THREADS="$THREADS" DEVICE="$DEVICE" \
    STOP_FILE="$STOP_FILE" HOURS="$HOURS" NEW_PINS="$NEW_PINS" PYTHON="$PYTHON" \
    bash "$here/from-nothing.sh"
}

# started RUN: RUN as the entropy arm's ring stood at FROM, made where it is not there.
started() {
  [ -d "$1" ] || "${python[@]}" tools/every_answer.py start "$ENTROPY_RUN" "$1" "$version"
}

for part in $PARTS; do
  if [ -n "$STOP_FILE" ] && [ -e "$STOP_FILE" ]; then
    echo "$(date +%H:%M) Asked to stop ($STOP_FILE): $part does not begin"
    break
  fi
  case $part in
    start) started "$RUN" ;;
    dose)
      if [ "${SHARES%% *}" != 0 ]; then
        echo "SHARES begins with 0, the pace the others are read against" >&2
        exit 1
      fi
      rings=()
      for share in $SHARES; do
        dosed=$RUNS/dose-$share/seed-$SEED
        started "$dosed"
        echo "$(date +%H:%M) The dose $share: to $((FROM + DOSE)) updates of the learner"
        ring "$dosed" "$OUTS/dose-$share/seed-$SEED" "$share" $((FROM + DOSE)) run
        rings+=("$dosed")
      done
      mkdir -p "$OUTS"
      "${python[@]}" tools/every_answer.py pace "${rings[@]:1}" --control "${rings[0]}" \
        --from "$version" | tee "$OUTS/dose.txt"
      ;;
    run)
      if [ -z "$SHARE" ]; then
        echo "SHARE is the share of decisions the arm branches, the dose's" >&2
        exit 1
      fi
      started "$RUN"
      ring "$RUN" "$OUT" "$SHARE" "$LAST" run
      ;;
    measure) ring "$RUN" "$OUT" "" "$LAST" measure ;;
    *)
      echo "A part is start, dose, run or measure, not $part" >&2
      exit 1
      ;;
  esac
done
