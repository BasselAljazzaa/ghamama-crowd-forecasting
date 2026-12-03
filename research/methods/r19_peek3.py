import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C
import evaluation as ev
from methods import r9_models as M9
from methods import r19_views as VW
V = VW.load()
for f, b in (("r9_fh__both_weeks_jit.pkl", "J"), ("r9_fh__testweek.pkl", "T")):
    d = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, f)))
    print(f, d.shape, d.columns.tolist()[:30])
    fc = d[(d.kind == "forecast")].head(2000)
    # is b the last value at now?
    lv = []
    for x in fc.itertuples():
        day, wd, vals = V[b][x.recording]
        lv.append(ev.last_value(vals[:, ev.UI[x.unit]], int(x.now_minute_of_day), 5)[0])
    lv = np.array(lv)
    print(" b == last value:", np.nanmax(np.abs(fc.b.values - lv)), " b==reference:", np.nanmax(np.abs(fc.b - fc.reference)))
    r16 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r16_bench__{'both_weeks_jit' if b == 'J' else 'testweek'}.pkl"))["df"]
    m = r16.set_index("id").v2.reindex(d.id)
    print(" r9 v2 vs r16 v2 max diff:", np.nanmax(np.abs(m.values - d.v2.values)), "missing ids", m.isna().sum(), len(d))
    hf = d[d.kind == "hidden-future"].head(5)
    print(hf[["unit", "now_minute_of_day", "horizon", "b", "reference", "v2_raw", "v2"]])
