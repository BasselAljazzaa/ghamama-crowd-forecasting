"""
Round 15, task B: onset estimates at `now` and the surge path built on each (reports/round_15_designs.md, section 2).

For every forecast hole of cameras A-H whose `now` lies in an ORDINARY exit window (E-30 <= now <= E+40; Saturday
Dhuhr, Asr, Maghrib, Isha; Friday Asr, Maghrib, Isha; Jumu'ah never), on the view truncated at `now`:
  R12    round 12's per-camera matching onset (prior centre = E + prior(c, j));     must equal cache ss_o
  P0     E + prior(c, j)
  PD     P0 + w * dbar_today; dbar_today = mean deviation of the day's earlier ordinary exits (classes usable per task
         A3: dhuhr, maghrib, isha) measured by the template fit on released minutes <= now; w = tau2/(tau2 + sig2/n)
  R12PD  R12's matching with the prior centre moved by w * dbar_today
  CP     Bayesian single change point on the leaders' log mean (hinge model, BIC penalty) with the PD prior
  CP0    the same with the P0 prior
  CS     CUSUM (k = 0.02, h = 0.12) on the leaders' log mean; PD prior truncated when no alarm
CP / CP0 / CS give a leader onset; camera j = leader onset + lag(j) (fold's full days, ordinary exits).
Each estimator's onset (rounded to a minute) feeds round 12's surge path SS (r12_surge.ss_path); columns SS_<X>.
Truth columns (bench only): o_true (r12_models.surges on the truth grid, camera j).
Benches: dense (FBR+), both_weeks_jit (J), testweek (T), real (R), JL (Sep 11 targets of J, full days = every other
full day incl. Sep 12; labelled optimistic for the prior).
Output: cache/r15_onset__<bench>.pkl
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402,F401
import evaluation as ev  # noqa: E402
from methods import r12_models as M  # noqa: E402
from methods import r12_surge as SS  # noqa: E402
from methods import r15_delays as D  # noqa: E402

EST = ("R12", "P0", "PD", "R12PD", "CP", "CP0", "CS")
USABLE = ("dhuhr", "maghrib", "isha")       # task A3: classes whose released-block fit is within 4 min (asr 9.8)
TAU2, SIG2 = 7.14, 4.36                     # task A2 (leaders, method of moments)
S_PD, S_P0 = 2.9, 3.1                       # task A2: rms of the next-prayer error, updated / prior only
CS_K, CS_H = 0.02, 0.12
_SIGMA_L = {}


def leader_sigma(full):
    """Residual SD of the leaders' log mean around its 7-minute centred mean on the full days (fixed per fold)."""
    k = tuple(sorted(full))
    if k not in _SIGMA_L:
        res = []
        for rec in full.values():
            with np.errstate(all="ignore"):
                l = np.log(np.nanmean(rec.values[:, D.LEAD], 1))
            l = SS._trail(l, 3)
            m = pd.Series(l).rolling(7, center=True, min_periods=7).mean().values
            r = (l - m)[np.isfinite(l - m)]
            res.append(r)
        _SIGMA_L[k] = float(np.std(np.concatenate(res)))
    return _SIGMA_L[k]


class Ctx:
    """Per fold: templates, the leaders' onset prior per class, the camera lags."""

    def __init__(self, full):
        self.tm = SS.Templates(full)
        X = D.true_exits(full)
        G = D.group_table(X)
        L = G[G.grp == "AEF"].copy()
        E_rel = []
        for _, r in L.iterrows():
            E = D.E_of(r.day, r.wd)[r.prayer]
            E_rel.append(r.d_on + ev.prayer_times(r.day)[r.prayer] - E)
        L["o_rel"] = E_rel
        self.lead_prior = {}
        for c, q in L.groupby("c"):
            self.lead_prior[(c, "all")] = float(q.o_rel.median())
            for wd, qq in q.groupby("wd"):
                self.lead_prior[(c, wd)] = float(qq.o_rel.median())
        lag = X.merge(L[["day", "prayer", "d_on"]].rename(columns={"d_on": "lead"}), on=["day", "prayer"])
        lag = lag[lag.c != "jumuah"]
        self.lag = (lag.d_on - lag.lead).groupby(lag.unit).median().to_dict()
        self.sigma = leader_sigma(full)

    def lp(self, c, wd):
        if c == "isha" and (c, wd) in self.lead_prior:
            return self.lead_prior[(c, wd)]
        return self.lead_prior.get((c, "all"), 0.0)


def day_dev(V, now, wd, day, ctx: Ctx):
    """Mean deviation of today's earlier ordinary exits (usable classes, window closed before now) and their count."""
    E = D.E_of(day, wd)
    devs = []
    for p in ev.DAY_PRAYERS:
        c = D.cls(p, wd)
        if c not in USABLE or E[p] + 45 > now:
            continue
        f = D.fit_exit(V, E[p], c, ctx.tm, wd, upto=now)
        if f is None:
            continue
        devs.append(f[0] - (E[p] + ctx.lp(c, wd)))
    return (float(np.mean(devs)) if devs else 0.0), len(devs)


def r12_match(l3, now, Ee, Tt, centre):
    ts = np.arange(now - 10, now + 1)
    ts = ts[(ts >= 0) & np.isfinite(l3[np.clip(ts, 0, None)])]
    best = None
    for o in range(int(round(Ee)) - 15, int(round(Ee)) + 31):
        cost = np.mean(((l3[ts] - l3[now]) - (SS.tval(Tt, ts - o) - SS.tval(Tt, now - o))) ** 2) if len(ts) >= 3 else 0.0
        cost += 0.01 * ((o - centre) / SS.SIGMA) ** 2
        if best is None or cost < best[0]:
            best = (cost, o)
    return best[1]


def leader_series(V, now):
    with np.errstate(all="ignore"):
        l = np.log(np.nanmean(V[:now + 1, D.LEAD], 1))
    return SS._trail(l, 3)


def _lin_sse(t, y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), beta


def cp_onset(V, now, mu, s, sigma):
    """Posterior median of the leaders' change point (one change, hinge model) at `now`; prior N(mu, s^2)."""
    l = leader_series(V, now)
    t = np.arange(now - 14, now + 1)
    ok = (t >= 0) & np.isfinite(l[np.clip(t, 0, None)])
    t, y = t[ok], l[t[ok]]
    s = max(s, 2.0)
    grid = np.arange(int(np.floor(mu - 4 * s)), int(np.ceil(mu + 4 * s)) + 1)
    prior = np.exp(-0.5 * ((grid - mu) / s) ** 2)
    prior /= prior.sum()
    if len(t) < 6:
        post = prior.copy()
    else:
        n = len(t)
        sse0, b0 = _lin_sse(t, y, np.c_[np.ones(n), t - now])
        if b0[1] > 0:                              # "not yet" = flat or falling (designs section 2): slope <= 0
            sse0 = float(np.sum((y - y.mean()) ** 2))
        ll0 = -sse0 / (2 * sigma ** 2)
        ll = np.full(len(grid), ll0)            # tau >= now - 1: no rise seen yet -> flat/linear likelihood
        for i, tau in enumerate(grid):
            if not (now - 12 <= tau <= now - 2):
                continue
            X = np.c_[np.ones(n), t - tau, np.clip(t - tau, 0, None)]
            sse, beta = _lin_sse(t, y, X)
            if beta[2] <= 0 or beta[1] + beta[2] < 0.015:   # must be a rise after tau
                continue
            ll[i] = -sse / (2 * sigma ** 2) - 0.5 * np.log(n)   # BIC penalty for the extra slope
        # tau < now - 12: the rise would have started before the fitted stretch: treated like the earliest candidate
        early = grid < now - 12
        if early.any():
            j = np.flatnonzero(grid == now - 12)
            ll[early] = ll[j[0]] if len(j) else ll0
        w = np.log(prior + 1e-300) + ll
        post = np.exp(w - w.max())
        post /= post.sum()
    cdf = np.cumsum(post)
    return float(grid[np.searchsorted(cdf, 0.5)])


def cs_onset(V, now, mu, s):
    l = leader_series(V, now)
    t0 = now - 14
    S, last0, alarm = 0.0, None, None
    for t in range(max(t0, 1), now + 1):
        if not (np.isfinite(l[t]) and np.isfinite(l[t - 1])):
            continue
        S = max(0.0, S + (l[t] - l[t - 1]) - CS_K)
        if S == 0.0:
            last0 = t
        if S > CS_H and alarm is None:
            alarm = t
            break
    if alarm is not None:
        return float(last0 if last0 is not None else t0)
    # no alarm: prior truncated to > now - 2 (its conditional median)
    g = np.arange(int(mu - 5 * s), int(mu + 5 * s) + 1)
    p = np.exp(-0.5 * ((g - mu) / s) ** 2)
    p[g <= now - 2] = 0
    if p.sum() == 0:
        return float(now - 1)
    cdf = np.cumsum(p / p.sum())
    return float(g[np.searchsorted(cdf, 0.5)])


def predict_target(view, truth, holes, ctx: Ctx, key, view_fn=None):
    """Onsets (rel. to E) and SS paths per estimator for the forecast holes of one target."""
    day, wd = view.day, view.weekday
    E = D.E_of(day, wd)
    cols = [f"o_{x}" for x in EST] + [f"SS_{x}" for x in EST] + ["o_true", "win", "dbar", "n_prev", "cls"]
    out = pd.DataFrame(np.nan, index=holes.index, columns=cols)
    out["cls"] = None
    for now, g in holes.groupby("now_minute_of_day"):
        now = int(now)
        v = view.truncated(now) if view_fn is None else view_fn(view, now).truncated(now)
        V = v.values
        p = min(E, key=lambda q: abs(E[q] - now))
        Ee = E[p]
        c = D.cls(p, wd)
        if c == "jumuah" or not (Ee - 30 <= now <= Ee + 40):
            continue
        dbar, nprev = day_dev(V, now, wd, day, ctx)
        w = 0.0 if nprev == 0 else TAU2 / (TAU2 + SIG2 / nprev)
        shift = w * dbar
        lmu = Ee + ctx.lp(c, wd)
        lead = {"CP": cp_onset(V, now, lmu + shift, S_PD, ctx.sigma),
                "CP0": cp_onset(V, now, lmu, S_P0, ctx.sigma),
                "CS": cs_onset(V, now, lmu + shift, S_PD)}
        for u, gu in g.groupby("unit"):
            j = ev.UI[u]
            got = ctx.tm.get(c, j, wd)
            x = V[:now + 1, j]
            with np.errstate(all="ignore"):
                m5 = np.nanmean(x[max(now - 4, 0):])
                l3 = np.log(SS._trail(x, 3))
            l3[~np.isfinite(x)] = np.nan
            if got is None or not np.isfinite(m5) or not np.isfinite(l3[now]):
                continue
            T, Tt, pr = got
            o = {"R12": r12_match(l3, now, Ee, Tt, Ee + pr),
                 "P0": Ee + pr, "PD": Ee + pr + shift,
                 "R12PD": r12_match(l3, now, Ee, Tt, Ee + pr + shift)}
            lag = ctx.lag.get(u, 0.0)
            for k, lo in lead.items():
                o[k] = lo + lag
            hz = gu.horizon.astype(int).values
            for k in EST:
                oi = int(np.round(o[k]))
                out.loc[gu.index, f"o_{k}"] = oi - Ee
                out.loc[gu.index, f"SS_{k}"] = SS.ss_path(T, oi, now, m5)[hz - 1]
            out.loc[gu.index, "win"] = 1.0
            out.loc[gu.index, "dbar"] = dbar
            out.loc[gu.index, "n_prev"] = nprev
            out.loc[gu.index, "cls"] = c
            if truth is not None:
                sv = [s for s in M.surges(truth, day, wd, j, key) if abs(s[0] - Ee) < 1]
                if sv:
                    out.loc[gu.index, "o_true"] = sv[0][1] - Ee
    return out


def folds_for(design):
    if design == "JL":
        full_all = ev.load_data()[0]
        out = []
        for f in M.folds_of("both_weeks_jit"):
            ts = [t for t in f.targets if t.view.name.startswith("20260911_1100")]
            if ts:
                out.append((f.name + "|JL", {k: v for k, v in full_all.items() if k != "20260911_1100"}, ts))
        return out
    return [(f.name, f.train.full, f.targets) for f in M.folds_of(design)]


def run_one(args):
    design, fi, view_mode = args
    M._SURGE.clear()
    name, full, targets = folds_for(design)[fi]
    ctx = Ctx(full)
    rows = []
    rng = np.random.default_rng(0)
    for t in targets:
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
        truth = t.truth.values if (t.truth is not None and view_mode == "truncated" and design != "testweek") else None
        P = predict_target(t.view, truth, h, ctx, ("r15bench", t.view.name), view_fn=fn)
        h = pd.concat([h, P], axis=1)
        h["fold"] = name
        if "layout" not in h:
            h["layout"] = t.layout
        rows.append(h)
    out = pd.concat(rows, ignore_index=True)
    out.attrs["ctx"] = dict(lead_prior=ctx.lead_prior, lag=ctx.lag, sigma=ctx.sigma)
    return out


def run(design, workers=8, view_mode="truncated"):
    n = len(folds_for(design))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_one, [(design, i, view_mode) for i in range(n)]))
    df = pd.concat(res, ignore_index=True)
    df.attrs["ctx"] = [r.attrs["ctx"] for r in res]
    print(design, view_mode, len(df), f"{time.time() - t0:.0f}s", "window share", float(df.win.notna().mean()), flush=True)
    return df


if __name__ == "__main__":
    for d in sys.argv[1:]:
        mode = "truncated"
        if ":" in d:
            d, mode = d.split(":")
        df = run(d, view_mode=mode)
        suffix = "" if mode == "truncated" else "__" + mode
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r15_onset__{d}{suffix}.pkl"))
