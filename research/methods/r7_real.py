"""Round 7: real-test predictions of every round 7 method (for methods/compose.py), plus the
scramble audit of the forward methods.

    python methods/r7_real.py ts        -> cache/r7_real_ts.pkl
    python methods/r7_real.py v2var     -> cache/r7_real_v2var.pkl
    python methods/r7_real.py audit-ts  -> reports/figures/round7_audit.txt (appends)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r7_ts as T  # noqa: E402

AUDIT = os.path.join(ev.ROOT, "reports", "figures", "round7_audit.txt")


def scrambler(seed=0):
    rng = np.random.default_rng(seed)

    def f(view, now):
        v = view.values.copy()
        tail = v[now + 1:]
        tail *= rng.uniform(0.2, 5, tail.shape)
        tail[rng.random(tail.shape) < 0.1] = np.nan
        v[now + 1:] = tail
        return ev.Recording(view.name, view.day, view.weekday, v)
    return f


def audit(factory, cols, label):
    """Forward predictions with the future scrambled, and with the untruncated view, must equal the
    guarded ones (the methods' own code must be causal)."""
    a = T.real_multi(factory, kinds=ev.FORWARD_KINDS)
    b = T.real_multi(factory, kinds=ev.FORWARD_KINDS, view_fn=scrambler())
    c = T.real_multi(factory, kinds=ev.FORWARD_KINDS, view_fn=lambda v, n: v)
    lines = [f"{label}: {len(a)} forward holes (real test)"]
    for m in cols:
        ok = np.isfinite(a[m])
        lines.append(f"  {m:10s} max change scrambled {np.nanmax(np.abs(a[m] - b[m])[ok]):.6f}"
                     f"   untruncated {np.nanmax(np.abs(a[m] - c[m])[ok]):.6f}")
    with open(AUDIT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "ts":
        T.real_multi(lambda s: T.TSAlgorithm(s)).to_pickle(os.path.join(ev.CACHE_DIR, "r7_real_ts.pkl"))
    elif what == "v2var":
        from methods import r7_v2variants as V
        T.real_multi(lambda s: V.V2Variants(s)).to_pickle(os.path.join(ev.CACHE_DIR, "r7_real_v2var.pkl"))
    elif what == "audit-ts":
        audit(lambda s: T.TSAlgorithm(s), T.ALL_FORECASTERS, "time-series methods")
    elif what == "audit-v2var":
        from methods import r7_v2variants as V
        audit(lambda s: V.V2Variants(s), ("v2",) + V.FC_VARIANTS, "v2 variants")
    print("done", what)
