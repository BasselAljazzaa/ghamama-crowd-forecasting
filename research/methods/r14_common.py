"""
Round 14: shared helpers.

`fast_load()` caches evaluation.load_data() (train.csv, test.csv, the released-only references) in
cache/r14_data.pkl, so that every round 14 script does not spend minutes recomputing it. The pickle is
the function's own output; it is rebuilt whenever data/train.csv or data/test.csv is newer than it.
sample_submission.csv is not read.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

DATA_PKL = os.path.join(ev.CACHE_DIR, "r14_data.pkl")
_orig = ev.load_data
_mem = {}


def _fresh() -> bool:
    if not os.path.exists(DATA_PKL):
        return False
    t = os.path.getmtime(DATA_PKL)
    return all(os.path.getmtime(os.path.join(ev.DATA_DIR, f)) < t for f in ("train.csv", "test.csv"))


def fast_load():
    if "d" not in _mem:
        if _fresh():
            _mem["d"] = pd.read_pickle(DATA_PKL)
        else:
            _mem["d"] = _orig()
            pd.to_pickle(_mem["d"], DATA_PKL)
    return _mem["d"]


ev.load_data = fast_load          # module-level name: every evaluation function now uses the cache

FRI, SAT = ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]


def gaps_of(holes: pd.DataFrame, kind: str = "missing") -> pd.DataFrame:
    """One row per run of consecutive hole minutes (recording, unit): a, e = first / last blank minute."""
    m = holes[holes.kind == kind].sort_values(["recording", "unit", "minute_of_day"])
    run = (m.groupby(["recording", "unit"]).minute_of_day.diff() != 1).cumsum()
    g = m.groupby(run).agg(recording=("recording", "first"), unit=("unit", "first"),
                           a=("minute_of_day", "min"), e=("minute_of_day", "max"), n=("id", "size"),
                           ids=("id", list))
    return g.reset_index(drop=True)


def say_to(lines: list):
    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        lines.append(s)
    return say
