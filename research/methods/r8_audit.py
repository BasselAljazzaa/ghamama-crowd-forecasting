"""Round 8: scramble audit of the new forecast features / hybrids (methods/r8_forecast.py) on the real
test: every value after `now` scrambled (x U(0.2, 5), 10% removed), and the untruncated view.
Output: reports/figures/round8_audit.txt"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_forecast as R  # noqa: E402

rng = np.random.default_rng(0)
def scrambled(view, now):
    v = view.values.copy(); tail = v[now + 1:]
    tail *= rng.uniform(0.2, 5, tail.shape); tail[rng.random(tail.shape) < 0.1] = np.nan; v[now + 1:] = tail
    return ev.Recording(view.name, view.day, view.weekday, v)
cols = ["v2", "v2+FX", "HY-S", "HY-L", "HY-LX", "HY-G"]
a = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r8_fc__real.pkl")).set_index("id")[cols]
lines = []
for name, fn in (("scrambled future", scrambled), ("untruncated view", lambda view, now: view)):
    b = R.run_real(view_fn=fn).set_index("id")[cols].reindex(a.index)
    d = (a - b).abs().max()
    lines.append(f"{name}: {len(a)} forecast holes; max |change| per method: " + ", ".join(f"{c} {d[c]:.1e}" for c in cols))
    print(lines[-1], flush=True)
open(os.path.join(ev.ROOT, "reports", "figures", "round8_audit.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
