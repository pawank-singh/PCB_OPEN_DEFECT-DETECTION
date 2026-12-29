#!/bin/bash
# Round 3: design-aware U-Net (template as second input) and the missing Faster R-CNN runs. One job at a time.
PY=${PY:-python}; cd "$(dirname "$0")"; R=${OPEN_DEFECT_ROOT:-$(cd ../..; pwd)}; LOG=$R/real/runs/round3.log
done_() { [ -f $R/real/preds/$1_test.pkl ]; }
da() { out=${@: -1}; [ "$1" = ft ] && out=$5; done_ $out && { echo "skip $out" >> $LOG; return; }
       $PY train_da.py "$@" >> $LOG 2>&1 || echo "FAILED $*" >> $LOG; }
bl() { out=$6; [ -f $R/real/preds/${out}_pd.pkl ] && { echo "skip $out" >> $LOG; return; }
       $PY baselines.py "$@" >> $LOG 2>&1 || echo "FAILED $*" >> $LOG; }
da pre 1500 da_pre
for n in 50 1000; do
  da ft $n scratch 800 da_scratch_$n
  da ft $n da_pre 800 da_ft_$n
done
for sn in "10 0" "10 1" "10 2" "50 1"; do set -- $sn
  sf=$([ $2 = 0 ] && echo "" || echo _s$2)
  bl frcnn ft $1 scratch 800 b_frcnn_scratch_$1$sf $2
  bl frcnn ft $1 b_frcnn_pre 800 b_frcnn_ft_$1$sf $2
done
echo ALLDONE >> $LOG
