"""Round 9, idea 4: run the flows (NMF) hidden variants on the J and T benches and on the real test.
Outputs cache/r9_flows__{both_weeks_jit,testweek,real}.pkl (hidden holes, one column per variant)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods.r9_flows import FlowsHidden  # noqa: E402

VARIANTS = {"NMF": dict(k=3, lagged=True), "NMF-k2": dict(k=2, lagged=True), "NMF-k4": dict(k=4, lagged=True),
            "NMF-nolag": dict(k=3, lagged=False)}


def bench(design):
    out = None
    for name, kw in VARIANTS.items():
        t0 = time.time()
        res = ev.evaluate(lambda s, kw=kw: FlowsHidden(s, **kw), design=design)
        h = res.holes[res.holes.kind == "hidden"].copy()
        if out is None:
            out = h.drop(columns=["pred"])
        out[name] = h.set_index("id").pred.reindex(out.id).values
        print(design, name, f"{time.time() - t0:.0f}s", flush=True)
    return out


def real():
    fold = ev.real_fold()
    out = []
    for t in fold.targets:
        h = t.holes[t.holes.kind == "hidden"].copy()
        for name, kw in VARIANTS.items():
            a = FlowsHidden(0, **kw).fit(fold.train)
            h[name] = a.predict(t.view, h[ev.HOLE_COLUMNS])
        out.append(h)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        df = real() if d == "real" else bench(d)
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r9_flows__{d}.pkl"))
