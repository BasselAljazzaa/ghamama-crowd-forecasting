import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C
import evaluation as ev
from methods import compose as CP
R = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r17_hidden__R.pkl"))
R = R[(R.recording == C.FRI)].set_index("id")
s = CP.source("H6LVALL")
print("rows", len(R), "max |LV_R - H6LVALL|", float((R.LV - s.reindex(R.index)).abs().max()))
print(R.groupby("unit").blk.nunique(), R.LVWD.isna().sum())
