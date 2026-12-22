#!/bin/sh
# The runs of the 3-D frictional gate (PREDICTIONS.md, addendum 6b), one after another, 2 threads, low priority:
# the machine was shared with other work.
#
#     nohup sh run_gate.sh [width] > results/grains3d/chain.log 2>&1 &
#
# Every evaluation is stored once under its name, so the script can be restarted after an interruption.
# The XPBD runs are single-threaded Python and take long; they can run beside this chain:
#
#     PROBE_THREADS=1 nohup nice -n 15 python -I eval_grains3d.py xpbd > results/grains3d/xpbd.log 2>&1 &
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python}
WIDTH=${1:-16}
NAME=g3d_w$WIDTH
export PROBE_THREADS=2
mkdir -p results/grains3d results/train

run() { echo "== $(date '+%H:%M') $*"; nice -n 15 "$PY" -I "$@"; }

run eval_grains3d.py reference
if [ ! -f results/train/$NAME.json ]; then
    # the plan allowed 3 hours of an idle machine; on a loaded machine the same work takes longer on the clock
    run train_grains3d.py --width "$WIDTH" --iterations 20000 --minutes 480 --device cpu --name "$NAME" > results/train/$NAME.log 2>&1
fi
run eval_grains3d.py network results/train/$NAME.pt
run eval_grains3d.py xpbd
run eval_grains3d.py lbfgs
run eval_grains3d.py table "$NAME" > results/grains3d/table_$NAME.txt 2>&1
echo "== $(date '+%H:%M') done"
