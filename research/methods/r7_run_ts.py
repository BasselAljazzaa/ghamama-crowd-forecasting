"""Round 7: run the time-series methods of methods/r7_ts.py on bench designs and cache the result.

    python methods/r7_run_ts.py testweek both_weeks_jit          # all methods -> cache/r7_ts__<design>.pkl
    python methods/r7_run_ts.py --tfm testweek both_weeks_jit real   # TimesFM only -> cache/r7_tfm__<design>.pkl

A DataFrame per design: the bench holes plus one column per method ("real": the 4,457 test holes).
Needs the packages of the round 7 environment (statsmodels, torch, chronos-forecasting, timesfm).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r7_ts as T  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    tfm = "--tfm" in args
    args = [a for a in args if a != "--tfm"]
    if tfm:
        factory, prefix = (lambda s: T.TSAlgorithm(s, forecasters=("TFM",), smoothers=())), "r7_tfm"
    else:
        factory, prefix = (lambda s: T.TSAlgorithm(s)), "r7_ts"
    for design in args:
        t0 = time.time()
        df = T.real_multi(factory) if design == "real" else T.run_multi(factory, design)
        path = os.path.join(ev.CACHE_DIR, f"{prefix}__{design}.pkl")
        df.to_pickle(path)
        print(design, len(df), f"{time.time() - t0:.0f}s", flush=True)
