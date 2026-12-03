import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C
import evaluation as ev
for f in ["r14_mb_TX.pkl", "r14_ideas.pkl"]:
    d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f))
    print(f, type(d))
    if isinstance(d, dict):
        for k, v in d.items():
            print(" ", k, type(v), getattr(v, "shape", None), list(v.columns)[:40] if hasattr(v, "columns") else (list(v.keys())[:20] if isinstance(v, dict) else ""))
    else:
        print(d.columns.tolist(), d.shape)
