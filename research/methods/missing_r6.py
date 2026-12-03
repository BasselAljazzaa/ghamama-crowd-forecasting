"""
Round 6: missing-value candidates for Saturday (reports/round_06_designs.md).

Both build on the round 2 "group" method (methods/missing.py): a straight line across the gap,
bent by how other cameras bent during the same minutes. A missing hole may use the whole released
table of its day ("Hidden and missing holes may use the whole released table").

"crowd"  (M2, group + crowd fallback)
    At each gap minute, if a strong partner (correlation of 5-minute changes >= 0.5) is released at
    that minute and at both gap ends, use it exactly as "group" does. Otherwise use the CROWD bend:
    the median, over every other camera A-H that is released at the minute and at both ends (not
    the camera itself and not its strong partners), of that camera's value / its own straight line.
    At least 2 cameras are needed. How much of the crowd bend to pass on (beta, per camera) is
    learned on simulated gaps of the allowed days, in people, like group's betas.
    Reason: at prayer times the whole plaza empties or fills together, so even cameras without a
    strong minute-to-minute partner (C, D, H), or with their partners out at the same time (A and E
    together at Asr+48 on Sep 19), move with the crowd.

"prayer" (M3, prayer-shape bend)
    line x (the camera's usual prayer curve inside the gap / the curve's own straight line between
    the gap ends) ** beta, beta per camera learned on simulated gaps. 1 outside the prayer windows.
    Curves: methods/prayer.py, fitted on the fold's allowed data (train.full + train.released).
    Reason: a gap that straddles a dip or a surge peak is bent the usual way even with no partner.
"""
from __future__ import annotations

import numpy as np

import evaluation as ev
from methods import missing as M
from methods.prayer import PrayerCurves

MIN_CROWD = 2


def crowd_ratio(V, u, exclude, a, b, ts):
    """Median over released cameras (A-H, not u, not in `exclude`) of value / own line at ts."""
    rs = []
    for c in ev.SCORED_UNITS:
        if c == u or c in exclude:
            continue
        x = V[:, ev.UI[c]]
        if not (np.isfinite(x[a]) and np.isfinite(x[b])):
            continue
        ln = M.line(x, a, b, ts, 1)
        xt = x[np.asarray(ts, int)]
        r = np.where(np.isfinite(xt) & (ln > 0), xt / np.where(ln > 0, ln, 1), np.nan)
        rs.append(r)
    if not rs:
        return np.full(len(ts), np.nan)
    R = np.vstack(rs)
    n = np.isfinite(R).sum(0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(R), R, np.nan), axis=0)
    return np.where(n >= MIN_CROWD, med, np.nan)


def fit_beta(y, line, ratio):
    lr = np.log(np.clip(ratio, .2, 5))
    err = [np.abs(y - line * np.exp(bt * lr)).mean() for bt in M.BETAS]
    return float(M.BETAS[int(np.argmin(err))])


class MissingR6(M.MissingAlgorithm):
    """method "crowd" (M2) or "prayer" (M3); "prayer_loo" (M3b, post-hoc bug fix, round 6 report):
    as "prayer", but the strength beta is learned with curves fitted WITHOUT the simulated gap's own
    day (M3 learned it in-sample: the curves had seen the gap's truth, so beta came out too high)."""
    METHODS = M.MissingAlgorithm.METHODS + ("crowd", "prayer", "prayer_loo")

    def fit(self, train):
        if self.method not in ("crowd", "prayer", "prayer_loo"):
            return super().fit(train)
        rng = np.random.default_rng(self.seed)
        recs = list(train.full.values()) + list(train.released.values())
        self.helpers, self.corr = M.choose_helpers(recs)
        gaps = M.simulate_gaps(recs, rng, M.test_gap_lengths())
        if self.method == "crowd":
            self._fit_group(gaps)
            self._fit_crowd(gaps)
        else:
            self.pc = PrayerCurves().fit_train(train)
            self._loo = {}
            if self.method == "prayer_loo":
                for d in {r.day for r in recs}:
                    self._loo[d] = PrayerCurves().fit([r for r in recs if r.day != d])
            self._fit_prayer(gaps)
        return self

    # ---- crowd ------------------------------------------------------------------------
    def _fit_crowd(self, gaps):
        rows = {}
        for r, u, a, b in gaps:
            V = r.values.copy()
            j = ev.UI[u]
            ts = np.arange(a + 1, b)
            y = V[ts, j].copy()
            V[ts, j] = np.nan
            ln = M.line(V[:, j], a, b, ts, 1)
            cr = crowd_ratio(V, u, self.helpers[u], a, b, ts)
            ok = np.isfinite(cr) & np.isfinite(ln) & (ln > 0)
            if ok.any():
                d = rows.setdefault(u, ([], [], []))
                d[0].append(y[ok]); d[1].append(ln[ok]); d[2].append(cr[ok])
        self.beta_crowd = {}
        for u, (y, ln, cr) in rows.items():
            y, ln, cr = map(np.concatenate, (y, ln, cr))
            if len(y) >= 50:
                self.beta_crowd[u] = fit_beta(y, ln, cr)

    # ---- prayer -----------------------------------------------------------------------
    def prayer_bend(self, rec_day, weekday, u, a, b, ts, pc=None):
        pc = pc or self.pc
        c = pc.change(u, rec_day, weekday, np.full(len(ts), a, float), np.asarray(ts, float))
        cb = float(pc.change(u, rec_day, weekday, np.array([float(a)]), np.array([float(b)]))[0])
        ln = 1 + (cb - 1) * (np.asarray(ts, float) - a) / (b - a)
        return np.where(ln > 0, c / np.where(ln > 0, ln, 1), 1.0)

    def _fit_prayer(self, gaps):
        rows = {}
        for r, u, a, b in gaps:
            V = r.values
            j = ev.UI[u]
            ts = np.arange(a + 1, b)
            y = V[ts, j]
            Vm = V.copy()
            Vm[ts, j] = np.nan
            ln = M.line(Vm[:, j], a, b, ts, 1)
            pb = self.prayer_bend(r.day, r.weekday, u, a, b, ts, self._loo.get(r.day))
            ok = np.isfinite(ln) & (ln > 0) & np.isfinite(pb)
            d = rows.setdefault(u, ([], [], []))
            d[0].append(y[ok]); d[1].append(ln[ok]); d[2].append(pb[ok])
        self.beta_prayer = {}
        for u, (y, ln, pb) in rows.items():
            y, ln, pb = map(np.concatenate, (y, ln, pb))
            if len(y) >= 50:
                self.beta_prayer[u] = fit_beta(y, ln, pb)

    # ---- predict ----------------------------------------------------------------------
    def predict(self, rec, holes):
        self._rec = rec
        return super().predict(rec, holes)

    def _predict_gap(self, V, u, a, b, ts):
        if self.method not in ("crowd", "prayer", "prayer_loo") or a is None or b is None:
            return super()._predict_gap(V, u, a, b, ts)
        j = ev.UI[u]
        base = M.line(V[:, j], a, b, ts, 1)
        if self.method in ("prayer", "prayer_loo"):
            bt = self.beta_prayer.get(u, 0.0)
            pb = self.prayer_bend(self._rec.day, self._rec.weekday, u, a, b, ts)
            return base * np.exp(bt * np.log(np.clip(pb, .2, 5)))
        out = base.copy()
        done = np.zeros(len(ts), bool)
        for c in self.helpers[u]:                    # strong partners first, as in group
            if (u, c) not in self.beta:
                continue
            hr = M.helper_ratio(V, [c], a, b, ts, 1)
            use = ~done & np.isfinite(hr)
            if use.any():
                out[use] = base[use] * np.exp(self.beta[(u, c)] * np.log(np.clip(hr[use], .2, 5)))
                done |= use
        if (~done).any() and u in self.beta_crowd:
            cr = crowd_ratio(V, u, self.helpers[u], a, b, ts)
            use = ~done & np.isfinite(cr)
            out[use] = base[use] * np.exp(self.beta_crowd[u] * np.log(np.clip(cr[use], .2, 5)))
        return out
