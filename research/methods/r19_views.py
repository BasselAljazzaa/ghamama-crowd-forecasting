"""
Round 19: the released views of every bench target (J = both_weeks_jit, T = testweek, TX = round 14's missing bench),
cached in cache/r19/views.pkl as {bench: {recording name: (day, weekday, values)}}. Used by ideas that need the view
around a hole (edge means for missing, the last minutes before `now` for forecast). Truth is never stored here.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402,F401
import evaluation as ev  # noqa: E402

PKL = os.path.join(ev.CACHE_DIR, "r19", "views.pkl")


def build():
    out = {}
    for name, folds in (("J", lambda: ev.build_folds("both_weeks_jit")), ("T", ev.build_testweek_folds)):
        d = {}
        for f in folds():
            for t in f.targets:
                d[t.view.name] = (t.view.day, t.view.weekday, np.array(t.view.values))
        out[name] = d
        print(name, len(d), flush=True)
    from methods import r14_missbench as MB
    d = {}
    for f in MB.build_tx():
        for t in f.targets:
            d[t.view.name] = (t.view.day, t.view.weekday, np.array(t.view.values))
    out["TX"] = d
    print("TX", len(d), flush=True)
    pd.to_pickle(out, PKL)
    return out


def load():
    return pd.read_pickle(PKL) if os.path.exists(PKL) else build()


if __name__ == "__main__":
    V = build()
    for k, d in V.items():
        print(k, sorted(d)[:6])
