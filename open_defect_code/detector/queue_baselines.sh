#!/bin/bash
# Baseline detectors under the U-Net protocol: synthetic-only (1500 steps), real-only and synthetic->real (800 steps).
# Runs one at a time (2 CPU cores). Skips any run whose predictions already exist, so it can be restarted.
PY=${PY:-python}; cd "$(dirname "$0")"; R=${OPEN_DEFECT_ROOT:-$(cd ../..; pwd)}; LOG=$R/real/runs/baselines.log
run() { [ "$2" = ft ] && out=$6 || out=$4
        if [ -f $R/real/preds/${out}_pd.pkl ]; then echo "skip $out" >> $LOG; return; fi
        $PY baselines.py "$@" >> $LOG 2>&1 || echo "FAILED $*" >> $LOG; }
for d in yolo centernet; do
  run $d pre 1500 b_${d}_pre
  for n in 10 50 1000; do
    run $d ft $n scratch 800 b_${d}_scratch_$n
    run $d ft $n b_${d}_pre 800 b_${d}_ft_$n
  done
done
# extra seeds, the same ones the U-Net has (10 images: seeds 1, 2; 50 images: seed 1)
for d in yolo centernet; do
  for sn in "10 1" "10 2" "50 1"; do set -- $sn
    run $d ft $1 scratch 800 b_${d}_scratch_$1_s$2 $2
    run $d ft $1 b_${d}_pre 800 b_${d}_ft_$1_s$2 $2
  done
done
d=frcnn; run $d pre 1500 b_${d}_pre
for n in 50 1000; do
  run $d ft $n scratch 800 b_${d}_scratch_$n
  run $d ft $n b_${d}_pre 800 b_${d}_ft_$n
done
echo ALLDONE >> $LOG
