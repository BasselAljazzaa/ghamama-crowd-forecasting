"""Run the frozen fresh pipeline on every validation set; per kind, per day."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import *      # noqa
from bench import *     # noqa
import build


def run_all(days, te, predict=build.predict_day):
    mw_all = build.fit_missing_weights(days)
    mw_lodo = {d: build.fit_missing_weights(days, exclude=(d,)) for d in TRAIN_DAYS}
    res = []
    for name, sets in [("sim", sim_sets(days, te)), ("tw", test_week_sets(days, te)),
                       ("hw", hidden_week_sets(days, te)), ("mw", missing_week_sets(days, te))]:
        for v, s, R, H, src, rk in sets:
            H = H.reset_index(drop=True).copy()
            mw = mw_lodo[v] if v in mw_lodo else mw_all
            H["pred"] = predict(v, days, H, mw, src=src, R=R)
            H["set"] = name
            res.append(H)
    return pd.concat(res, ignore_index=True)


def table(A):
    rows = []
    for (st, d), g in A.groupby(["set", "day"]):
        s = score(g)
        s = {k: round(x, 3) for k, x in s.items()}
        s.update(set=st, day=d)
        rows.append(s)
    T = pd.DataFrame(rows).set_index(["set", "day"])
    return T[[k for k in KINDS + ["score"] if k in T.columns]]


if __name__ == "__main__":
    days, tr, te = load()
    A = run_all(days, te)
    A.to_pickle(ROOT / "tmp" / "r20_fresh_val.pkl")
    print(table(A).to_string())
