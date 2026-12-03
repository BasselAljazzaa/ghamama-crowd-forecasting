"""
Round 14, task B: missing ideas (reports/round_14_designs.md, section 4).

KS   two-sided Kalman smoother with lagged partners. Inside a gap (a, b) of camera u (a, b = released ends):
       state      z_t = log(u_t / line_t), random walk with variance q_u per minute, z_a ~ N(0, q_u), and a
                  pseudo-observation z_b = 0 with variance q_u (the gap is pinned to the line at both ends);
       measures   for every other camera c in A-H released at t + l_c and at both shifted ends a + l_c, b + l_c:
                  m_c,t = beta_uc * log(c_{t+l} / line_c(t+l)), error variance s2_uc;
       estimate   RTS smoother; prediction = line_t * exp(z_hat_t).
     Fitted on simulated gaps of the allowed days (train.csv full days + the released test views, as group):
       l_uc   = argmax over -6..+6 of the correlation of 2-minute changes of the 3-minute smoothed log series;
       beta   = least squares of the smoothed true deviation on the partner deviation (clipped to >= 0);
       s2     = mean squared residual of that fit; q_u = mean squared 1-minute change of the smoothed true deviation.
LAG  group with lag-aware partners: partners = cameras with lagged change correlation >= 0.5 at their best lag; the
     partner ratio is read at t + l (its own straight line across the shifted ends); strength beta per pair fitted on
     simulated gaps (as group).
Both follow the harness interface; non-missing kinds return the reference.

Reads (rules): the released table of the day (missing holes may use the whole released table) and the allowed days.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import missing as M  # noqa: E402

CAMS = ev.SCORED_UNITS
LAGS = range(-6, 7)


def smooth_log(V):
    with np.errstate(divide="ignore", invalid="ignore"):
        S = pd.DataFrame(V, columns=ev.UNITS).rolling(3, center=True).mean()
        return np.log(S.where(S > 0)).values


def fit_lags(recs):
    """(u, c) -> (best lag, correlation): c at t + lag moves with u at t."""
    Ls = [smooth_log(r.values) for r in recs]
    out = {}
    for u in CAMS:
        for c in CAMS:
            if c == u:
                continue
            best = (0, -1.0)
            for lag in LAGS:
                xs, ys = [], []
                for L in Ls:
                    du = L[2:, ev.UI[u]] - L[:-2, ev.UI[u]]
                    dc = L[2:, ev.UI[c]] - L[:-2, ev.UI[c]]
                    if lag > 0:
                        du, dc = du[:-lag], dc[lag:]
                    elif lag < 0:
                        du, dc = du[-lag:], dc[:lag]
                    ok = np.isfinite(du) & np.isfinite(dc)
                    xs.append(du[ok]); ys.append(dc[ok])
                x, y = np.concatenate(xs), np.concatenate(ys)
                if len(x) < 200:
                    continue
                r = float(np.corrcoef(x, y)[0, 1])
                if r > best[1]:
                    best = (lag, r)
            if best[1] > -1:
                out[(u, c)] = best
    return out


def partner_dev(V, c, a, b, ts, lag):
    """log(c_{t+lag} / c's straight line across (a+lag, b+lag)) at minutes ts; nan where not available."""
    x = V[:, ev.UI[c]]
    aa, bb = a + lag, b + lag
    out = np.full(len(ts), np.nan)
    if aa < 0 or bb >= 1440 or not (np.isfinite(x[aa]) and np.isfinite(x[bb])) or x[aa] <= 0 or x[bb] <= 0:
        return out
    tt = np.asarray(ts, int) + lag
    ok = (tt >= 0) & (tt < 1440)
    ln = x[aa] + (x[bb] - x[aa]) * (tt - aa) / (bb - aa)
    xv = np.where(ok, x[np.clip(tt, 0, 1439)], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(ok & np.isfinite(xv) & (xv > 0) & (ln > 0), np.log(xv / ln), np.nan)
    return out


def own_line(V, u, a, b, ts):
    x = V[:, ev.UI[u]]
    return x[a] + (x[b] - x[a]) * (np.asarray(ts, float) - a) / (b - a)


def rts(meas, q):
    """meas: list over minutes of lists of (m, s2). Random walk z, z_a ~ N(0, q), pseudo-obs z_b = 0 (var q)."""
    n = len(meas)
    xf, Pf, xp, Pp = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    x, P = 0.0, q
    for i in range(n + 1):
        x, P = x, P + q
        xp[i], Pp[i] = x, P
        obs = meas[i] if i < n else [(0.0, q)]
        for m, s2 in obs:
            K = P / (P + s2)
            x += K * (m - x)
            P *= (1 - K)
        xf[i], Pf[i] = x, P
    xs = xf.copy()
    for i in range(n - 1, -1, -1):
        C = Pf[i] / Pp[i + 1]
        xs[i] = xf[i] + C * (xs[i + 1] - xp[i + 1])
    return xs[:n]


class KSMissing:
    def __init__(self, seed: int = 0, half_v2=None):
        self.seed = seed

    def fit(self, train):
        rng = np.random.default_rng(self.seed)
        recs = list(train.full.values()) + list(train.released.values())
        self.lags = fit_lags(recs)
        gaps = M.simulate_gaps(recs, rng, M.test_gap_lengths())
        rows = {}
        qrows = {}
        for r, u, a, b in gaps:
            if u not in CAMS:
                continue
            V = r.values
            ts = np.arange(a + 1, b)
            ln = own_line(V, u, a, b, ts)
            y = V[ts, ev.UI[u]]
            ys = pd.Series(V[a:b + 1, ev.UI[u]]).rolling(3, center=True, min_periods=1).mean().values[1:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where((ln > 0) & (ys > 0), np.log(ys / ln), np.nan)
            zz = np.r_[0.0, z, 0.0]
            dz = np.diff(zz)
            qrows.setdefault(u, []).append(dz[np.isfinite(dz)])
            Vm = V.copy()
            Vm[ts, ev.UI[u]] = np.nan
            for c in CAMS:
                if c == u or (u, c) not in self.lags:
                    continue
                s = partner_dev(Vm, c, a, b, ts, self.lags[(u, c)][0])
                ok = np.isfinite(s) & np.isfinite(z)
                if ok.any():
                    d = rows.setdefault((u, c), ([], []))
                    d[0].append(s[ok]); d[1].append(z[ok])
        self.q = {u: float(np.mean(np.concatenate(v) ** 2)) for u, v in qrows.items() if len(v)}
        self.par = {}
        for k, (s, z) in rows.items():
            s, z = np.concatenate(s), np.concatenate(z)
            if len(s) < 50:
                continue
            beta = max(0.0, float(np.sum(s * z) / np.sum(s * s))) if np.sum(s * s) > 0 else 0.0
            if beta <= 0:
                continue
            s2 = float(np.mean((z - beta * s) ** 2))
            self.par[k] = (beta, s2)
        return self

    def predict_gap(self, V, u, a, b, ts):
        base = own_line(V, u, a, b, ts)
        if u not in self.q:
            return base
        full_ts = np.arange(a + 1, b)
        meas = [[] for _ in full_ts]
        for c in CAMS:
            if (u, c) not in self.par:
                continue
            beta, s2 = self.par[(u, c)]
            s = partner_dev(V, c, a, b, full_ts, self.lags[(u, c)][0])
            for i in np.flatnonzero(np.isfinite(s)):
                meas[i].append((beta * s[i], s2))
        z = rts(meas, self.q[u])
        zt = z[np.asarray(ts, int) - (a + 1)]
        return np.where(base > 0, base * np.exp(zt), base)

    def predict(self, rec, holes):
        pred = holes["reference"].values.astype(float).copy()
        miss = np.flatnonzero((holes.kind == "missing").values)
        if not len(miss):
            return pred
        V = rec.values
        h = holes.iloc[miss]
        keys = []
        for x in h.itertuples(index=False):
            a, b = M.gap_bounds(V[:, ev.UI[x.unit]], int(x.minute_of_day))
            keys.append((x.unit, a, b))
        out = h.reference.values.astype(float).copy()
        t_all = h.minute_of_day.values.astype(int)
        for key in set(keys):
            u, a, b = key
            if u not in CAMS or a is None or b is None:
                continue
            idx = np.array([i for i, k in enumerate(keys) if k == key])
            out[idx] = self.predict_gap(V, u, a, b, t_all[idx])
        pred[miss] = np.clip(np.where(np.isfinite(out), out, h.reference.values), 0, None)
        return pred


class LagGroup(M.MissingAlgorithm):
    """group with lag-aware partners (designs section 4.1, LAG)."""

    def __init__(self, seed: int = 0):
        super().__init__("group", seed=seed)

    def fit(self, train):
        rng = np.random.default_rng(self.seed)
        recs = list(train.full.values()) + list(train.released.values())
        self.lags = fit_lags(recs)
        self.helpers = {u: [c for c, _ in sorted(((c, v[1]) for (uu, c), v in self.lags.items() if uu == u and v[1] >= 0.5),
                                                  key=lambda x: -x[1])][:M.MAX_HELPERS] for u in CAMS}
        for u in ev.UNITS:
            self.helpers.setdefault(u, [])
        gaps = M.simulate_gaps(recs, rng, M.test_gap_lengths())
        rows = {}
        for r, u, a, b in gaps:
            if u not in CAMS or not self.helpers[u]:
                continue
            V = r.values.copy()
            ts = np.arange(a + 1, b)
            y = V[ts, ev.UI[u]].copy()
            V[ts, ev.UI[u]] = np.nan
            ln = own_line(V, u, a, b, ts)
            for c in self.helpers[u]:
                s = partner_dev(V, c, a, b, ts, self.lags[(u, c)][0])
                ok = np.isfinite(s) & (ln > 0)
                if ok.any():
                    d = rows.setdefault((u, c), ([], [], []))
                    d[0].append(y[ok]); d[1].append(ln[ok]); d[2].append(s[ok])
        self.beta = {}
        for k, (y, ln, s) in rows.items():
            y, ln, s = map(np.concatenate, (y, ln, s))
            if len(y) < 50:
                continue
            err = [np.abs(y - ln * np.exp(bt * np.clip(s, np.log(.2), np.log(5)))).mean() for bt in M.BETAS]
            self.beta[k] = float(M.BETAS[int(np.argmin(err))])
        return self

    def _predict_gap(self, V, u, a, b, ts):
        base = own_line(V, u, a, b, ts) if (a is not None and b is not None) else M.line(V[:, ev.UI[u]], a, b, ts, 1)
        if a is None or b is None or u not in CAMS:
            return base
        out = base.copy()
        done = np.zeros(len(ts), bool)
        for c in self.helpers[u]:
            if (u, c) not in self.beta:
                continue
            s = partner_dev(V, c, a, b, ts, self.lags[(u, c)][0])
            use = ~done & np.isfinite(s)
            if use.any():
                out[use] = base[use] * np.exp(self.beta[(u, c)] * np.clip(s[use], np.log(.2), np.log(5)))
                done |= use
        return out
