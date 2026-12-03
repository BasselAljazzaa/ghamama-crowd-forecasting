"""
Round 12, idea SS (surge template) and the model-free timing / size oracles of designs section 6.
Reasons and settings: reports/round_12_designs.md (written before scoring).

Templates (fold's fully observed days only; train.csv on the real test):
  per camera j and prayer class (jumuah = Friday Dhuhr, dhuhr = Saturday Dhuhr, asr, maghrib, isha), the mean
  over full days of the onset-aligned log path g(tau) = log s3(on + tau) - log s3(on), tau in [-40, 70]
  (s3 = centred 3-minute mean; onset `on` as r12_models.surges: 20% of the rise from the trough to the peak
  within [E - 5, E + 40] of the expected prayer end E = adhan + table midpoint). A trailing-mean version
  (l3) is kept for matching.
  onset prior = median over full days of (on - E) for (class, camera); for Isha, Saturdays separately when a
  full Saturday exists in the fold.
At `now` (view truncated at `now`), in the exit window E - 30 <= now <= E + 40:
  onset o = argmin over o in [E - 15, E + 30] of
           mean_t [(l3(t) - l3(now)) - (T_l3(t - o) - T_l3(now - o))]^2  (t in now-10..now, released)
           + 0.01 ((o - (E + prior)) / 3)^2
  SS(h) = m5(now) x exp(T(now + h - o) - log mean_k exp T(now - k - o)), k = 0..4
Oracles (bench only): SS-Ot = SS with the TRUE onset of the target's camera; SS-Ots = the same with the
template's log changes scaled by (true rise / template rise), rise = log s3(peak) - log s3(onset).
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
from methods import r8_forecast as R8F  # noqa: E402
from methods import r12_models as M  # noqa: E402

TAU = np.arange(-40, 71)
T0 = 40                                  # index of tau = 0
SIGMA = 3.0                              # onset prior width (minutes); sensitivities only change it


def _cent(x, k):
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().values


def _trail(x, k):
    return pd.Series(x).rolling(k, min_periods=1).mean().values


def pclass(p, wd):
    return "jumuah" if (p == "dhuhr" and wd == "Fri") else p


def expected_ends(day, wd):
    P = ev.prayer_times(day)
    return {p: P[p] + R8F.EXP_END[pclass(p, wd)] for p in ev.DAY_PRAYERS}


class Templates:
    def __init__(self, full: dict):
        acc, acc_t, onsets = {}, {}, {}
        for r, rec in full.items():
            V = rec.values
            E = expected_ends(rec.day, rec.weekday)
            for j in range(8):
                x = V[:, j]
                if np.isfinite(x).sum() < 60:
                    continue
                with np.errstate(all="ignore"):
                    s3 = np.log(_cent(x, 3))
                    l3 = np.log(_trail(x, 3))
                s3[~np.isfinite(x)] = np.nan
                l3[~np.isfinite(x)] = np.nan
                for (Ee, on, tp, hi) in M.surges(V, rec.day, rec.weekday, j, ("tmpl", r)):
                    p = min(E, key=lambda q: abs(E[q] - Ee))
                    c = pclass(p, rec.weekday)
                    idx = on + TAU
                    if idx.min() < 0 or idx.max() > 1439 or not np.isfinite(s3[on]):
                        continue
                    acc.setdefault((c, j), []).append(s3[idx] - s3[on])
                    acc_t.setdefault((c, j), []).append(l3[idx] - s3[on])
                    onsets.setdefault((c, j, rec.weekday), []).append(on - Ee)
                    onsets.setdefault((c, j, "all"), []).append(on - Ee)
        with np.errstate(all="ignore"):
            self.T = {k: self._fill(np.nanmean(np.stack(v), 0)) for k, v in acc.items()}
            self.Tt = {k: self._fill(np.nanmean(np.stack(v), 0)) for k, v in acc_t.items()}
        self.prior = {k: float(np.median(v)) for k, v in onsets.items()}
        self.n = {k: len(v) for k, v in acc.items()}

    @staticmethod
    def _fill(a):
        ok = np.isfinite(a)
        if ok.sum() < 10:
            return None
        return np.interp(np.arange(len(a)), np.flatnonzero(ok), a[ok])

    def get(self, c, j, wd):
        T, Tt = self.T.get((c, j)), self.Tt.get((c, j))
        if T is None or Tt is None:
            return None
        pr = self.prior.get((c, j, wd)) if c == "isha" else None
        if pr is None:
            pr = self.prior.get((c, j, "all"), 0.0)
        return T, Tt, pr


def tval(T, tau):
    return T[np.clip(np.asarray(tau) + T0, 0, len(T) - 1)]


def ss_path(T, o, now, m5, scale=1.0):
    h = np.arange(1, 16)
    ref = np.log(np.mean(np.exp(tval(T, now - np.arange(5) - o))))
    return m5 * np.exp(scale * (tval(T, now + h - o) - ref))


def predict_holes(view_full, holes, tm: Templates, truth=None, key=None, view_fn=None):
    cols = ["SS", "SS-Ot", "SS-Ots", "ss_o", "ss_otrue", "ss_win"]
    out = pd.DataFrame(np.nan, index=holes.index, columns=cols)
    day, wd = view_full.day, view_full.weekday
    E = expected_ends(day, wd)
    for now, g in holes.groupby("now_minute_of_day"):
        now = int(now)
        v = view_full.truncated(now) if view_fn is None else view_fn(view_full, now).truncated(now)
        V = v.values
        p = min(E, key=lambda q: abs(E[q] - now))
        Ee = E[p]
        if not (Ee - 30 <= now <= Ee + 40):
            continue
        c = pclass(p, wd)
        for u, gu in g.groupby("unit"):
            j = ev.UI[u]
            got = tm.get(c, j, wd)
            x = V[:now + 1, j]
            with np.errstate(all="ignore"):
                m5 = np.nanmean(x[max(now - 4, 0):])
                l3 = np.log(_trail(x, 3))
            l3[~np.isfinite(x)] = np.nan
            if got is None or not np.isfinite(m5) or not np.isfinite(l3[now]):
                continue
            T, Tt, pr = got
            ts = np.arange(now - 10, now + 1)
            ts = ts[(ts >= 0) & np.isfinite(l3[np.clip(ts, 0, None)])]
            best = None
            for o in range(int(round(Ee)) - 15, int(round(Ee)) + 31):
                cost = np.mean(((l3[ts] - l3[now]) - (tval(Tt, ts - o) - tval(Tt, now - o))) ** 2) if len(ts) >= 3 else 0.0
                cost += 0.01 * ((o - (Ee + pr)) / SIGMA) ** 2
                if best is None or cost < best[0]:
                    best = (cost, o)
            o = best[1]
            hz = gu.horizon.astype(int).values
            out.loc[gu.index, "SS"] = ss_path(T, o, now, m5)[hz - 1]
            out.loc[gu.index, "ss_o"] = o - Ee
            out.loc[gu.index, "ss_win"] = 1.0
            if truth is not None:
                sv = [s for s in M.surges(truth, day, wd, j, key) if abs(s[0] - Ee) < 1]
                if sv:
                    _, on, tp, hi = sv[0]
                    out.loc[gu.index, "SS-Ot"] = ss_path(T, on, now, m5)[hz - 1]
                    out.loc[gu.index, "ss_otrue"] = on - Ee
                    with np.errstate(all="ignore"):
                        s3 = np.log(_cent(truth[:, j], 3))
                    rise_true = s3[tp] - s3[on]
                    rise_t = np.max(T[T0:T0 + 41])
                    k = rise_true / rise_t if rise_t > 0.02 and np.isfinite(rise_true) else 1.0
                    out.loc[gu.index, "SS-Ots"] = ss_path(T, on, now, m5, scale=float(np.clip(k, 0, 4)))[hz - 1]
    return out


def run_one(args):
    design, fi, view_mode = args[:3]
    global SIGMA
    if len(args) > 3:
        SIGMA = args[3]
    M._SURGE.clear()
    fold = M.folds_of(design)[fi]
    tm = Templates(fold.train.full)
    rows = []
    rng = np.random.default_rng(0)
    for t in fold.targets:
        h = t.holes[(t.holes.kind == "forecast") & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if not len(h):
            continue
        fn = None
        if view_mode == "scrambled":
            def fn(view, now):
                vv = view.values.copy()
                tail = vv[now + 1:]
                tail *= rng.uniform(0.2, 5, tail.shape)
                tail[rng.random(tail.shape) < 0.1] = np.nan
                vv[now + 1:] = tail
                return ev.Recording(view.name, view.day, view.weekday, vv)
        truth = t.truth.values if (t.truth is not None and view_mode == "truncated") else None
        P = predict_holes(t.view, h, tm, truth=truth, key=("bench", t.view.name), view_fn=fn)
        h = pd.concat([h, P], axis=1)
        h["fold"] = fold.name
        if "layout" not in h:
            h["layout"] = t.layout
        rows.append(h)
    out = pd.concat(rows, ignore_index=True)
    out.attrs["templates"] = {f"{k[0]}|{ev.UNITS[k[1]]}": n for k, n in tm.n.items()}
    out.attrs["prior"] = {f"{k[0]}|{ev.UNITS[k[1]]}|{k[2]}": v for k, v in tm.prior.items()}
    return out


def run(design, workers=8, view_mode="truncated"):
    n = len(M.folds_of(design))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_one, [(design, i, view_mode) for i in range(n)]))
    df = pd.concat(res, ignore_index=True)
    df.attrs["templates"] = [r.attrs["templates"] for r in res]
    df.attrs["prior"] = [r.attrs["prior"] for r in res]
    print(design, view_mode, len(df), f"{time.time() - t0:.0f}s", "window share", float(df.ss_win.notna().mean()),
          flush=True)
    return df


if __name__ == "__main__":
    for d in sys.argv[1:]:
        mode = "truncated"
        if ":" in d:
            d, mode = d.split(":")
        df = run(d, view_mode=mode)
        suffix = "" if mode == "truncated" else "__" + mode
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r12_surge__{d}{suffix}.pkl"))
