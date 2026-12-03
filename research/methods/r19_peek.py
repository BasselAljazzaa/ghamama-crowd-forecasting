"""Round 19: quick look at the cached bench tables (structure only)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C
import evaluation as ev
for f in ["r16_bench__both_weeks_jit.pkl", "r16_bench__testweek.pkl", "r16_bench__real.pkl"]:
    d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f))
    print(f, type(d), list(d.keys()) if isinstance(d, dict) else "")
    df = d["df"] if isinstance(d, dict) else d
    print(df.columns.tolist()); print(df.shape)
    print(df.groupby(["layout", "kind"]).size() if "layout" in df else "")
    print(df.drop_duplicates("recording").recording.tolist()[:40])
for f in ["r17_hidden__J.pkl", "r17_hidden__T.pkl", "r17_hidden__R.pkl"]:
    d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f))
    print(f, d.columns.tolist(), d.shape)
    print(d.groupby(["layout", "day", "unit"]).size() if "layout" in d else d.head())
d = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))
print("hf_parts", d.keys())
for k, v in d.items():
    print(k, type(v), (v.keys() if isinstance(v, dict) else ""))
    if isinstance(v, dict):
        for kk, vv in v.items():
            print(" ", kk, getattr(vv, "columns", None).tolist() if hasattr(vv, "columns") else type(vv), getattr(vv, "shape", None))
