"""Round 4: run every hidden / hidden-future variant (including the slow ones that need v2's
forecasts) on the evidence designs and cache (result, store) in cache/r4_hidden__<design>.pkl.
Run from the project root:  python methods/r4_run.py [design ...]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import hidden as H  # noqa: E402

for design in (sys.argv[1:] or ["both_weeks_jit", "testweek"]):
    t0 = time.time()
    store = {}
    res = ev.evaluate(lambda s: H.HiddenAlgorithm(s, store=store, partner_fc=True), design=design)
    pd.to_pickle((res, store), os.path.join(ev.CACHE_DIR, f"r4_hidden__{design}.pkl"))
    print(design, f"{time.time() - t0:.0f} s", flush=True)
