"""Data root for all detector scripts. Set OPEN_DEFECT_ROOT to change it (default: the folder above this package).
Expected layout under ROOT:
  npz/train.npz, npz/val.npz, npz/test.npz      deduplicated synthetic splits (benchmark/split.py)
  real/DeepPCB/PCBData/                          DeepPCB clone (trainval.txt, test.txt, groups)
  real/runs/, real/viz/                          model weights, logs and figures (created)
  pcbdef/data/PCB_Defect/                        PCB-Defect dataset (Mendeley 10.17632/vdj74sngvn.1)
  pcbdef/viz/                                    PCB-Defect figures (created)"""
import os
ROOT = os.environ.get('OPEN_DEFECT_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))) + os.sep
for d in ['real/runs', 'real/viz', 'pcbdef/viz', 'npz']:
    os.makedirs(ROOT + d, exist_ok=True)
