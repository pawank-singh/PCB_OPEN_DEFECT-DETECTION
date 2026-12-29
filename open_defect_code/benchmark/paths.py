"""Data root for the benchmark scripts. Set OPEN_DEFECT_ROOT to change it (default: the folder above this package).
Expected layout under ROOT:
  npz/opens1.npz ... npz/opens5.npz   made from opens1.h5 ... opens5.h5 with convert.py
  out/                                 weights, logs and figures (created)"""
import os
ROOT = os.environ.get('OPEN_DEFECT_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))) + os.sep
for d in ['npz', 'out']:
    os.makedirs(ROOT + d, exist_ok=True)
