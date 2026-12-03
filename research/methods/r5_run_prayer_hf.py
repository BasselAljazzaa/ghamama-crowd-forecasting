"""Round 5: the `prayer` hidden family's hidden-future variants (needed for C2, see the addendum of
reports/round_05_designs.md). Round 4's store did not include this family for hidden-future.
Caches (result, store) in cache/r5_prayer_hf__<design>.pkl. Run from the project root:
    python methods/r5_run_prayer_hf.py [design ...]"""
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
    res = ev.evaluate(lambda s: H.HiddenAlgorithm(s, store=store, partner_fc=True, hf_models=("prayer",)),
                      design=design)
    pd.to_pickle((res, store), os.path.join(ev.CACHE_DIR, f"r5_prayer_hf__{design}.pkl"))
    print(design, f"{time.time() - t0:.0f} s", flush=True)
