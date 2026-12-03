"""Round 7: run v2's learner swaps, the no-prayer ablation and the per-group models on a bench design.

    python methods/r7_run_v2variants.py testweek both_weeks_jit

Writes cache/r7_v2var__<design>.pkl (the bench holes plus one column per variant; column "v2" is
v2 itself, identical to its cached bench run).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r7_ts as T  # noqa: E402
from methods import r7_v2variants as V  # noqa: E402

if __name__ == "__main__":
    for design in sys.argv[1:]:
        t0 = time.time()
        df = T.run_multi(lambda s: V.V2Variants(s), design)
        path = os.path.join(ev.CACHE_DIR, f"r7_v2var__{design}.pkl")
        df.to_pickle(path)
        print(design, len(df), f"{time.time() - t0:.0f}s", flush=True)
