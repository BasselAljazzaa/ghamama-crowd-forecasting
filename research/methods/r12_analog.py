"""
Round 12, idea AN: analog (nearest-neighbour) forecasting. Reasons, settings and predicted directions:
reports/round_12_designs.md (written before scoring).

For one forecast group (target day, `now`, camera j), from the view truncated at `now` only:
  query      q(k) = log m3(now - k) - log m3(now), k = 1..20 (m3 = trailing 3-minute mean of released values)
  library    every allowed recording R that shows camera j: the fold's fully observed days and released views,
             EXCEPT recordings of the target day and of later days of the target's week (on the real test:
             Friday Sep 18 reads train.csv only; Saturday Sep 19 reads train.csv + released Sep 18)
  matching   in R, moments tau = now_R + delta, delta in [-8, +8], where now_R is `now` moved to R's day by the
             prayer-time warp (ev.prayer_warp); distance d = mean_k (q(k) - c_R,tau(k))^2 over >= 8 shared k,
             + 0.01 (delta / 8)^2 (timing prior) + 0.005 if R's weekday differs; inside the Jumu'ah window
             (Dhuhr -45..+75) Friday and Saturday never match each other. Best tau per R.
  future     f_R(h) = log s3_R(tau + h) - log m5_R(tau), h = 1..15 (s3 = centred 3-minute mean, m5 = trailing
             5-minute mean), >= 10 of 15 finite, gaps interpolated over h
  forecast   AN(h) = m5(now) x exp(sum_R w_R f_R(h) / sum_R w_R),  w_R = exp(-d_R / (median_R d + 1e-4))
Columns: AN (NaN where no library moment exists), an_n (library size used), an_d (best distance), an_delta
(weighted |delta|), an_sd (weighted std of the analogs' 15-minute level: their disagreement).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

K = np.arange(1, 21)
DELTAS = np.arange(-8, 9)
H = np.arange(1, 16)


def _trail(x, k):
    return pd.Series(x).rolling(k, min_periods=1).mean().values


def _cent(x, k):
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().values


class Lib:
    """Pre-computed log series of one library recording."""

    def __init__(self, rec: ev.Recording):
        self.name, self.day, self.wd = rec.name, rec.day, rec.weekday
        V = rec.values
        with np.errstate(all="ignore"):
            self.L3 = np.log(np.stack([_trail(V[:, j], 3) for j in range(8)], 1))
            self.S3 = np.log(np.stack([_cent(V[:, j], 3) for j in range(8)], 1))
            self.M5 = np.log(np.stack([_trail(V[:, j], 5) for j in range(8)], 1))
        ok = np.isfinite(V[:, :8])
        self.L3[~ok] = np.nan          # trailing means only where the minute itself is released
        self.S3[~ok] = np.nan
        self.M5[~ok] = np.nan


def library_for(train: ev.TrainSet, target_day: str):
    week = ev.week_of(target_day)
    out = []
    for r, rec in {**train.full, **train.released}.items():
        if rec.day == target_day or (ev.week_of(rec.day) == week and rec.day > target_day):
            continue
        out.append(Lib(rec))
    return out


def jumuah(day, wd, t):
    if wd != "Fri":
        return False
    d = t - ev.prayer_times(day)["dhuhr"]
    return -45 <= d <= 75


def analog_group(view: ev.Recording, now: int, j: int, libs) -> dict:
    V = view.values
    assert np.all(~np.isfinite(V[now + 1:])), "view not truncated"
    with np.errstate(all="ignore"):
        l3 = np.log(_trail(V[:now + 1, j], 3))
        l3[~np.isfinite(V[:now + 1, j])] = np.nan
        m5 = np.nanmean(V[max(now - 4, 0):now + 1, j])
    qk = now - K
    q = np.where(qk >= 0, l3[np.clip(qk, 0, None)], np.nan) - l3[now]
    res = dict(AN=np.full(15, np.nan), an_n=0, an_d=np.nan, an_delta=np.nan, an_sd=np.nan)
    if not np.isfinite(l3[now]) or np.isfinite(q).sum() < 8 or not np.isfinite(m5):
        return res
    jw = jumuah(view.day, view.weekday, now)
    cands = []
    for L in libs:
        if not np.isfinite(L.L3[:, j]).any():
            continue
        nR = int(round(float(ev.prayer_warp(view.day, L.day, now))))
        if (jw or jumuah(L.day, L.wd, nR)) and L.wd != view.weekday:
            continue
        best = None
        for dl in DELTAS:
            tau = nR + dl
            if tau - 20 < 0 or tau + 15 > 1439 or not np.isfinite(L.L3[tau, j]) or not np.isfinite(L.M5[tau, j]):
                continue
            c = L.L3[tau - K, j] - L.L3[tau, j]
            m = np.isfinite(c) & np.isfinite(q)
            if m.sum() < 8:
                continue
            f = L.S3[tau + H, j] - L.M5[tau, j]
            if np.isfinite(f).sum() < 10:
                continue
            d = float(np.mean((q[m] - c[m]) ** 2)) + 0.01 * (dl / 8) ** 2 + (0.005 if L.wd != view.weekday else 0)
            if best is None or d < best[0]:
                fi = f.copy()
                bad = ~np.isfinite(fi)
                if bad.any():
                    fi[bad] = np.interp(H[bad], H[~bad], fi[~bad])
                best = (d, dl, fi)
        if best is not None:
            cands.append(best)
    if not cands:
        return res
    d = np.array([c[0] for c in cands])
    w = np.exp(-d / (np.median(d) + 1e-4))
    F = np.stack([c[2] for c in cands])
    fbar = (w[:, None] * F).sum(0) / w.sum()
    lev = F.mean(1)
    res.update(AN=m5 * np.exp(fbar), an_n=len(cands), an_d=float(d.min()),
               an_delta=float(np.sum(w * np.abs([c[1] for c in cands])) / w.sum()),
               an_sd=float(np.sqrt(np.sum(w * (lev - np.sum(w * lev) / w.sum()) ** 2) / w.sum())))
    return res


def predict_holes(view_full: ev.Recording, holes: pd.DataFrame, libs, view_fn=None) -> pd.DataFrame:
    """Forecast holes of one target; each `now` sees view.truncated(now) (or view_fn(view, now) in audits)."""
    out = pd.DataFrame(index=holes.index, columns=["AN", "an_n", "an_d", "an_delta", "an_sd"], dtype=float)
    for now, g in holes.groupby("now_minute_of_day"):
        now = int(now)
        v = view_full.truncated(now) if view_fn is None else view_fn(view_full, now)
        if view_fn is not None:   # the audit view may hold scrambled rows after now: cut them, as the harness does
            v = v.truncated(now)
        for u, gu in g.groupby("unit"):
            r = analog_group(v, now, ev.UI[u], libs)
            hz = gu.horizon.astype(int).values
            out.loc[gu.index, "AN"] = r["AN"][hz - 1]
            for c in ("an_n", "an_d", "an_delta", "an_sd"):
                out.loc[gu.index, c] = r[c]
    return out


def run_one(args):
    design, fi, view_mode = args
    from methods.r12_models import folds_of
    fold = folds_of(design)[fi]
    rows = []
    rng = np.random.default_rng(0)
    for t in fold.targets:
        h = t.holes[(t.holes.kind == "forecast") & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if not len(h):
            continue
        libs = library_for(fold.train, t.view.day)
        fn = None
        if view_mode == "scrambled":
            def fn(view, now):
                vv = view.values.copy()
                tail = vv[now + 1:]
                tail *= rng.uniform(0.2, 5, tail.shape)
                tail[rng.random(tail.shape) < 0.1] = np.nan
                vv[now + 1:] = tail
                return ev.Recording(view.name, view.day, view.weekday, vv)
        P = predict_holes(t.view, h, libs, fn)
        h = pd.concat([h, P], axis=1)
        h["fold"] = fold.name
        h["lib"] = ",".join(sorted(L.name for L in libs))
        if "layout" not in h:
            h["layout"] = t.layout
        rows.append(h)
    return pd.concat(rows, ignore_index=True)


def run(design, workers=12, view_mode="truncated"):
    from methods.r12_models import folds_of
    n = len(folds_of(design))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_one, [(design, i, view_mode) for i in range(n)]))
    df = pd.concat(res, ignore_index=True)
    print(design, view_mode, len(df), f"{time.time() - t0:.0f}s", "coverage", float(np.isfinite(df.AN).mean()), flush=True)
    return df


if __name__ == "__main__":
    for d in sys.argv[1:]:
        mode = "truncated"
        if ":" in d:
            d, mode = d.split(":")
        df = run(d, view_mode=mode)
        suffix = "" if mode == "truncated" else "__" + mode
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r12_analog__{d}{suffix}.pkl"))
