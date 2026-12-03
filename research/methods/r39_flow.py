"""
Round 39, task 4/5: flow features for the forward kinds on four benches (strict (b): every input from view rows <= now).
Benches (v2 = the fold's own out-of-sample v2):
  J   cache/r36/j/J_*.pkl (both_weeks_jit: real layouts, jitter -2..+2, on Sep 4/5/11/12)
  T   cache/v2__testweek__fold_full__s0.pkl (testweek mode F: one random `now` per released block, h 1..15)
  TL  cache/r28/tl_table.pkl (now = block end - m, m 4..12, history >= 13)
  TW  cache/r39/tw (the test-week check: now = block end - m, m 10..16, history >= 9, h 1..10)
Features for a row (view V, camera v, now, h, t = now + h):
  L_c(s)   log of the causal 3-minute mean of camera c over [s-2, s] (>= 2 finite minutes), s <= now only
  dU(s1,s0) mean over c in {A, E, F} of L_c(s1) - L_c(s0) (cameras with both finite)
  S_d      dU(now + min(0, h - d), now - d) for d = 1..8: the upstream move that reaches v by t if v follows the upstream
           crowd with delay d (fully observed for h <= d, persisted after)
  own5     L_v(now) - L_v(now - 5) ; Lnow = L_v(now) (own causal 3-min log level; NaN for a hidden camera)
  phase    of the target minute t: after = [a+10, a+60] (Jumu'ah a+75), before = [a-45, a], quiet = otherwise
    python methods/r39_flow.py build J|T|TL|TW
"""
from __future__ import annotations

import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r14_common  # noqa: E402,F401

warnings.simplefilter("ignore")
OUT = os.path.join(ev.CACHE_DIR, "r39")
UP = ("cam_A", "cam_E", "cam_F")
DS = tuple(range(1, 9))
assert os.path.abspath(OUT).startswith(ev.ROOT)


def load_bench(b):
    """(rows, views) ; rows have: view, unit, kind, now, h, t, y, v2, ref_score, day, weekday, layout, fold."""
    if b == "J":
        M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(ev.CACHE_DIR, "r36", "j", "J_*.pkl")))],
                      ignore_index=True)
        M = M[M.ref_score.notna()].rename(columns={"target": "view"})
        views = {}
        for f in ev.build_folds("both_weeks_jit"):
            for t in f.targets:
                views[t.view.name] = t.view
        M["fold"] = M.fold_i
    elif b == "T":
        M = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl")).holes
        M = M[M.kind.isin(ev.FORWARD_KINDS)].rename(columns={"recording": "view", "pred": "v2"})
        views = {t.view.name: t.view for f in ev.build_testweek_folds() for t in f.targets}
    elif b == "TL":
        from methods import r28_tl as T28
        M = pd.read_pickle(T28.TABLE).rename(columns={"recording": "view"})
        M["fold"] = M["m"]
        views = {f.targets[0].view.name: f.targets[0].view for f in T28.folds()}
    elif b == "TW":
        from methods import r39_tw as TW
        M = TW.load().rename(columns={"recording": "view"})
        M["fold"] = M["m"]
        views = {f.targets[0].view.name: f.targets[0].view for f in TW.folds()}
    else:
        raise ValueError(b)
    M = M[M.unit.isin(ev.SCORED_UNITS)].copy()
    M = M.rename(columns={"now_minute_of_day": "now", "horizon": "h", "minute_of_day": "t"})
    M["now"] = M.now.astype(int)
    M["h"] = M.h.astype(int)
    M["t"] = M.t.astype(int)
    M["bench"] = b
    keep = ["bench", "fold", "view", "unit", "kind", "now", "h", "t", "y", "v2", "ref_score", "day", "weekday", "layout", "id"]
    return M[[c for c in keep if c in M.columns]].reset_index(drop=True), views


def logmean3(V, now):
    """L[s, c] for s <= now: log of the mean of V[s-2..s, c] (>= 2 finite)."""
    W = V[: now + 1]
    n = np.isfinite(W).astype(float)
    x = np.where(np.isfinite(W), W, 0.0)
    cs = np.vstack([np.zeros((1, W.shape[1])), np.cumsum(x, 0)])
    cn = np.vstack([np.zeros((1, W.shape[1])), np.cumsum(n, 0)])
    s = np.arange(W.shape[0])
    lo = np.clip(s - 2, 0, None)
    sm = cs[s + 1] - cs[lo]
    nn = cn[s + 1] - cn[lo]
    with np.errstate(all="ignore"):
        L = np.where(nn >= 2, np.log(np.clip(sm / np.maximum(nn, 1), 0.5, None)), np.nan)
    return L


def dU(L, s1, s0):
    if s0 < 0 or s1 < 0:
        return np.nan
    v = [L[s1, ev.UI[c]] - L[s0, ev.UI[c]] for c in UP]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def phase_of(day, wd, t):
    P = ev.prayer_times(day)
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        a = P[p]
        hi = 75 if (p == "dhuhr" and wd.startswith("Fri")) else 60
        if a + 10 <= t <= a + hi:
            return "after"
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        a = P[p]
        if a - 45 <= t <= a:
            return "before"
    return "quiet"


def features(M, views):
    S = {d: np.full(len(M), np.nan) for d in DS}
    own5 = np.full(len(M), np.nan)
    lnow = np.full(len(M), np.nan)
    up_now = np.full(len(M), np.nan)
    for (vn, now), g in M.groupby(["view", "now"]):
        V = views[vn].values
        L = logmean3(V, now)
        ix = g.index.values
        for d in DS:
            vals = {}
            for h in np.unique(g.h.values):
                vals[h] = dU(L, now + min(0, h - d), now - d)
            S[d][ix] = [vals[h] for h in g.h.values]
        for u, gu in g.groupby("unit"):
            j = ev.UI[u]
            own5[gu.index.values] = L[now, j] - L[now - 5, j] if now >= 5 else np.nan
            lnow[gu.index.values] = L[now, j]
        up_now[ix] = dU(L, now, now - 10)
    for d in DS:
        M[f"S{d}"] = S[d]
    M["own5"] = own5
    M["Lnow"] = lnow
    M["U10"] = up_now
    M["phase"] = [phase_of(d, w, t) for d, w, t in zip(M.day, M.weekday, M.t)]
    return M


def build(b):
    M, views = load_bench(b)
    M = features(M, views)
    M.to_pickle(os.path.join(OUT, f"feat_{b}.pkl"))
    print(b, len(M), M.groupby(["kind", "phase"]).size().to_dict())
    return M


def load(b):
    return pd.read_pickle(os.path.join(OUT, f"feat_{b}.pkl"))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for b in sys.argv[2].split(","):
            build(b)
