"""
F1, the flow-momentum forecast (rounds 39-40), strict (b): every input of a forecast hole comes from rows <= its `now`.

pred = v2 x exp(g[camera, phase, hb] x S3) on forecast holes; v2 unchanged where no gain applies.
  S3      the A/E/F crowd move over the last 3 minutes: mean over c in {A, E, F} of L_c(now + min(0, h - 3)) - L_c(now - 3)
          (= L_c(now) - L_c(now - 3) for every h >= 3), L_c(s) = log of camera c's mean count over minutes s-2..s
          (>= 2 finite), computed from the released view cut at `now`; missing -> 0 (no change).
  phase   of the target minute t (prayer clock only): after = [adhan+10, adhan+60] (Jumu'ah +75), before = [adhan-45, adhan],
          quiet otherwise.
  hb      horizon bucket 1-3 / 4-6 / 7-10 / 11-15.
  gains   F1_GAINS (round 39): cameras A, E, F in the after phase, g = 0.3 / 0.4 / 0.6 / 0.3, fitted on simulated holes with
          the real layout on the training days (J bench, methods/r39_eval.py; grid 0..3 step 0.1, summed |error|).
Options: skip_nows (cycles left at v2, e.g. Friday 13:07 = 787), skip_isha (cycles whose `now` lies in the Isha class
[isha+10, isha+60] left at v2), gains (another table of the same form).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

UP = ("cam_A", "cam_E", "cam_F")
D = 3
HBS = ("1-3", "4-6", "7-10", "11-15")
F1_GAINS = {(c, "after", hb): g for c in UP for hb, g in zip(HBS, (0.3, 0.4, 0.6, 0.3))}
_DATA = {}


def data():
    """ev.load_data(), loaded once per process (the data do not change during a run)."""
    if "d" not in _DATA:
        _DATA["d"] = ev.load_data()
    return _DATA["d"]


def hb_of(h):
    return "1-3" if h <= 3 else ("4-6" if h <= 6 else ("7-10" if h <= 10 else "11-15"))


def logmean3(V, now):
    W = V[: now + 1]
    n = np.isfinite(W).astype(float)
    x = np.where(np.isfinite(W), W, 0.0)
    cs = np.vstack([np.zeros((1, W.shape[1])), np.cumsum(x, 0)])
    cn = np.vstack([np.zeros((1, W.shape[1])), np.cumsum(n, 0)])
    s = np.arange(W.shape[0])
    lo = np.clip(s - 2, 0, None)
    sm, nn = cs[s + 1] - cs[lo], cn[s + 1] - cn[lo]
    with np.errstate(all="ignore"):
        return np.where(nn >= 2, np.log(np.clip(sm / np.maximum(nn, 1), 0.5, None)), np.nan)


def dU(L, s1, s0):
    if s0 < 0 or s1 < 0:
        return np.nan
    v = [L[s1, ev.UI[c]] - L[s0, ev.UI[c]] for c in UP]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def phase_of(day, wd, t):
    P = ev.prayer_times(day)
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        hi = 75 if (p == "dhuhr" and wd.startswith("Fri")) else 60
        if P[p] + 10 <= t <= P[p] + hi:
            return "after"
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        if P[p] - 45 <= t <= P[p]:
            return "before"
    return "quiet"


def is_isha_now(day, now):
    a = ev.prayer_times(day)["isha"]
    return a + 10 <= now <= a + 60


def frame(view, holes):
    """S3 and phase for forecast rows `holes` (columns unit, minute_of_day, now_minute_of_day, horizon) of one view."""
    h = holes.copy()
    V = view.values
    S = np.full(len(h), np.nan)
    for now, g in h.groupby("now_minute_of_day"):
        now = int(now)
        L = logmean3(V, now)
        vals = {k: dU(L, now + min(0, int(k) - D), now - D) for k in np.unique(g.horizon.values)}
        S[h.index.get_indexer(g.index)] = [vals[k] for k in g.horizon.values]
    h["S3"] = np.nan_to_num(S)
    h["phase"] = [phase_of(view.day, view.weekday, int(t)) for t in h.minute_of_day]
    h["hb"] = [hb_of(int(x)) for x in h.horizon]
    return h


def predict(v2: pd.Series, recordings, gains=None, skip_nows=(), skip_isha=False, views=None) -> pd.Series:
    """F1 on the test forecast holes of `recordings`; returns a Series id -> prediction (only those rows)."""
    gains = F1_GAINS if gains is None else gains
    full, released, holes = data()
    views = views or released
    out = []
    for rec in recordings:
        h = holes[(holes.recording == rec) & (holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)]
        h = frame(views[rec], h.reset_index(drop=True))
        g = np.array([gains.get((u, p, b), 0.0) for u, p, b in zip(h.unit, h.phase, h.hb)])
        skip = h.now_minute_of_day.astype(int).isin(list(skip_nows)).values
        if skip_isha:
            skip |= np.array([is_isha_now(views[rec].day, int(n)) for n in h.now_minute_of_day])
        g = np.where(skip, 0.0, g)
        base = v2.reindex(h.id).values
        out.append(pd.Series(base * np.exp(g * h.S3.values), index=h.id.values))
    return pd.concat(out)


def audit(v2: pd.Series, recordings, **kw) -> float:
    """Rows after each `now` replaced by random values: the prediction of that cycle must not move."""
    full, released, holes = data()
    base = predict(v2, recordings, **kw)
    rng = np.random.default_rng(7)
    worst = 0.0
    for rec in recordings:
        R = released[rec]
        nows = sorted(holes[(holes.recording == rec) & (holes.kind == "forecast")].now_minute_of_day.unique().astype(int))
        for now in nows:
            V = R.values.copy()
            V[now + 1:] = rng.uniform(0, 500, V[now + 1:].shape)
            alt = predict(v2, [rec], views={rec: ev.Recording(rec, R.day, R.weekday, V)}, **kw)
            ids = holes.id[(holes.recording == rec) & (holes.kind == "forecast") & (holes.now_minute_of_day == now)]
            ids = [i for i in ids if i in alt.index]
            worst = max(worst, float(np.nanmax(np.abs(alt.reindex(ids).values - base.reindex(ids).values))) if ids else 0.0)
    return worst
