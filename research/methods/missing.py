"""
Methods for the `missing` kind (round 2).

A missing hole is a camera-minute left blank inside a released block: the same camera is
released a few minutes before and after (gaps of 1-19 minutes, median 9), and most other
cameras are released at the same minutes. Every method below may use the whole released table
of the day (allowed for this kind) and nothing else from the test.

Methods (all share the same building blocks):

* "interp"   linear interpolation between the last released value before the gap and the first
             one after it. This is the organizers' reference.
* "anchor"   the same straight line, but each end point is the average of up to 3 released
             minutes next to the gap instead of a single minute. The counter is noisy (about
             4-13% of the level per minute), so one end-point minute carries that noise into the
             whole gap; averaging three halves its effect.
* "group"    interpolation corrected by the camera's group. During the gap, look at how a
             partner camera (one whose minute-to-minute changes correlate strongly, >= 0.5, with
             this one on the training days) moved away from ITS own straight line, as a ratio,
             and apply that ratio to the missing camera's line. At each minute the best partner
             that is released at that minute and at both gap ends is used. How much of the ratio
             to pass on (an exponent beta per camera and partner, 0 = plain line, 1 = full
             ratio) is learned on simulated gaps of the training days. Cameras without a strong
             partner (C, D, H on the training days) keep the plain line.
             (A first version mixed up to 3 helpers down to correlation 0.25 with one beta per
             camera; it failed when the strong helper was absent, see the round 2 report.)
* "ls"       local least squares. Regress the camera on its helpers using the released minutes
             of the same day within 90 minutes of the gap (a straight-line fit y = a + b.x, with
             a little ridge shrinkage), predict inside the gap, then shift the prediction so that
             it meets the released values at both ends of the gap.
* "knn"      nearest neighbours. Each gap minute is described by the partner camera's ratio to
             its own line and by its position in the gap; the K most similar minutes of
             simulated training gaps (same camera and partner) vote (median) for the missing
             camera's ratio to its line.
* "v1"       v1's gradient-boosting missing model (benchmark), taken from v1's own predictions.

`MissingAlgorithm(method)` follows the harness interface (fit / predict). For the other three
kinds it returns the released-only reference, so its harness result is used for the missing
columns only; `splice` combines it with another algorithm's predictions for the other kinds.
`CombinedAlgorithm(base, missing)` is the real-submission version: base model for forecast,
hidden and hidden-future, the chosen method for missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluation as ev

N_ANCHOR = 3            # released minutes averaged at each end of the gap ("anchor")
MAX_HELPERS = 3         # helper cameras per camera
MIN_HELPER_CORR = 0.5   # minimal correlation of 5-minute changes to be a partner (helper)
LS_WINDOW = 90          # minutes around the gap used by the local least squares
LS_RIDGE = 1e-2         # ridge shrinkage (relative to the helper variance)
KNN_K = 25
BETAS = np.round(np.arange(0, 1.51, .05), 2)


# ---------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------
def gap_bounds(col: np.ndarray, t: int):
    """Last released minute before t and first released minute after t (or None)."""
    ix = np.flatnonzero(np.isfinite(col))
    lo, hi = ix[ix < t], ix[ix > t]
    return (int(lo[-1]) if len(lo) else None), (int(hi[0]) if len(hi) else None)


def anchor_value(col: np.ndarray, edge: int, step: int, n: int):
    """Mean value and mean minute of up to n consecutive released minutes starting at `edge`
    and moving away from the gap (step = -1 left, +1 right)."""
    ts = []
    t = edge
    while len(ts) < n and 0 <= t < len(col) and np.isfinite(col[t]):
        ts.append(t)
        t += step
    ts = np.array(ts)
    return float(col[ts].mean()), float(ts.mean())


def line(col: np.ndarray, a: int, b: int, ts, n_anchor: int = 1):
    """Straight line across the gap (a, b) evaluated at minutes ts, with end points averaged
    over n_anchor released minutes. One-sided gaps: constant."""
    ts = np.asarray(ts, float)
    if a is None and b is None:
        return np.full(len(ts), np.nan)
    if a is None or b is None:
        e = a if a is not None else b
        v, _ = anchor_value(col, e, -1 if a is not None else 1, n_anchor)
        return np.full(len(ts), v)
    va, ta = anchor_value(col, a, -1, n_anchor)
    vb, tb = anchor_value(col, b, +1, n_anchor)
    return va + (vb - va) * (ts - ta) / (tb - ta)


def helper_ratio(V: np.ndarray, helpers, a: int, b: int, ts, n_anchor: int):
    """Sum of the helpers' values over the sum of their own straight lines, at each minute ts.
    A helper is used only where it is released at the gap minute and at both anchors."""
    num = np.zeros(len(ts)); den = np.zeros(len(ts))
    for c in helpers:
        x = V[:, ev.UI[c]]
        if not (np.isfinite(x[a]) and np.isfinite(x[b])):
            continue
        ln = line(x, a, b, ts, n_anchor)
        xt = x[np.asarray(ts, int)]
        ok = np.isfinite(xt) & np.isfinite(ln) & (ln > 0)
        num[ok] += xt[ok]; den[ok] += ln[ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def choose_helpers(recs, units=ev.UNITS, lag: int = 5, k: int = MAX_HELPERS, min_corr: float = MIN_HELPER_CORR):
    """For every camera, the cameras whose 5-minute changes (3-minute smoothed) correlate best
    with its own on the training recordings (pairwise, on minutes where both are observed)."""
    frames = []
    for r in recs:
        S = pd.DataFrame(r.values, columns=ev.UNITS).rolling(3, center=True).mean()
        frames.append(S.shift(-lag) - S)
    D = pd.concat(frames, ignore_index=True)
    C = D.corr(min_periods=200)
    out = {}
    for u in units:
        c = C[u].drop(u).dropna().sort_values(ascending=False)
        out[u] = [x for x in c.index[:k] if c[x] >= min_corr]
    return out, C


def simulate_gaps(recs, rng, lengths, per_hour: float = 6.0):
    """Random gaps placed on training recordings where the camera is observed throughout and at
    both ends: list of (rec, unit, a, b). The gap is (a, b) exclusive; lengths ~ test gaps.
    For every camera of every recording, about `per_hour` gaps per hour of observed data are
    drawn, starting at observed minutes (attempts that hit an unobserved minute are dropped)."""
    out = []
    for r in recs:
        V = r.values
        for u in ev.UNITS:
            x = V[:, ev.UI[u]]
            obs = np.flatnonzero(np.isfinite(x))
            if len(obs) < 30:
                continue
            for _ in range(int(np.ceil(per_hour * len(obs) / 60))):
                L = int(rng.choice(lengths))
                a = int(rng.choice(obs)); b = a + L + 1
                if b < 1440 and np.isfinite(x[a:b + 1]).all():
                    out.append((r, u, a, b))
    return out


# ---------------------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------------------
TEST_GAP_LENGTHS = None


def test_gap_lengths():
    """Lengths of the real test gaps (from the hole layout only; no values)."""
    global TEST_GAP_LENGTHS
    if TEST_GAP_LENGTHS is None:
        _, _, holes = ev.load_data()
        m = holes[holes.kind == "missing"].sort_values(["recording", "unit", "minute_of_day"])
        run = (m.groupby(["recording", "unit"]).minute_of_day.diff() != 1).cumsum()
        TEST_GAP_LENGTHS = m.groupby(run).size().values
    return TEST_GAP_LENGTHS


class MissingAlgorithm:
    METHODS = ("interp", "anchor", "group", "ls", "knn", "blend")

    def __init__(self, method: str = "group", seed: int = 0, n_anchor: int | None = None,
                 blend: tuple | None = None):
        assert method in self.METHODS, method
        self.method, self.seed = method, seed
        # anchor smoothing is part of "anchor"; the other methods take it as an option
        self.n_anchor = n_anchor if n_anchor is not None else (N_ANCHOR if method == "anchor" else 1)
        self.blend = blend          # ("group", "ls", w): w * first + (1 - w) * second

    # -- fit ----------------------------------------------------------------------------
    def fit(self, train):
        rng = np.random.default_rng(self.seed)
        recs = list(train.full.values()) + list(train.released.values())
        self.helpers, self.corr = choose_helpers(recs)
        self.beta = {}
        if self.method in ("group", "knn", "blend"):
            gaps = simulate_gaps(recs, rng, test_gap_lengths())
            self._fit_group(gaps)
        if self.method in ("knn",):
            self._fit_knn(gaps)
        if self.method == "blend":
            self.parts = [MissingAlgorithm(m, self.seed, self.n_anchor) for m in self.blend[:2]]
            for p in self.parts:
                p.fit(train)
        return self

    def _gap_rows(self, gaps):
        """Per simulated gap minute and partner: unit, partner, partner ratio to its own line,
        true ratio to the line, position in the gap, line, truth."""
        rows = []
        for r, u, a, b in gaps:
            V = r.values.copy()
            j = ev.UI[u]
            ts = np.arange(a + 1, b)
            y = V[ts, j].copy()
            V[ts, j] = np.nan
            ln = line(V[:, j], a, b, ts, self.n_anchor)
            pos = (ts - a) / (b - a)
            for c in self.helpers[u]:
                hr = helper_ratio(V, [c], a, b, ts, self.n_anchor)
                for y_, l_, h_, p_ in zip(y, ln, hr, pos):
                    if np.isfinite(l_) and l_ > 0 and np.isfinite(h_):
                        rows.append((u, c, h_, y_ / l_, p_, l_, y_))
        return pd.DataFrame(rows, columns=["unit", "helper", "hr", "yr", "pos", "line", "y"])

    def _fit_group(self, gaps):
        """beta per camera: the exponent on the helper ratio that minimises the absolute error
        on the simulated gaps (in people, so busy minutes count more, like the metric)."""
        G = self._gap_rows(gaps)
        self.sim = G
        self.beta = {}
        for (u, c), g in G.groupby(["unit", "helper"]):
            if len(g) < 50:
                continue
            lr = np.log(np.clip(g.hr.values, .2, 5))
            err = [np.abs(g.y.values - g.line.values * np.exp(bt * lr)).mean() for bt in BETAS]
            self.beta[(u, c)] = float(BETAS[int(np.argmin(err))])

    def _fit_knn(self, gaps):
        G = self.sim
        self.knn = {}
        for (u, c), g in G.groupby(["unit", "helper"]):
            X = np.c_[np.log(np.clip(g.hr.values, .2, 5)), .1 * g.pos.values]
            self.knn[(u, c)] = (X, np.log(np.clip(g.yr.values, .2, 5)))

    # -- predict --------------------------------------------------------------------------
    def predict(self, rec, holes):
        pred = holes["reference"].values.astype(float).copy()
        miss = np.flatnonzero((holes.kind == "missing").values)
        if not len(miss):
            return pred
        if self.method == "blend":
            p1 = self.parts[0].predict(rec, holes)
            p2 = self.parts[1].predict(rec, holes)
            w = self.blend[2]
            pred[miss] = w * p1[miss] + (1 - w) * p2[miss]
            return pred
        V = rec.values
        h = holes.iloc[miss]
        # group the holes by gap: (unit, a, b)
        keys = []
        for x in h.itertuples(index=False):
            a, b = gap_bounds(V[:, ev.UI[x.unit]], int(x.minute_of_day))
            keys.append((x.unit, a, b))
        out = np.full(len(h), np.nan)
        ts_all = h.minute_of_day.values.astype(int)
        for key in set(keys):
            idx = np.array([i for i, k in enumerate(keys) if k == key])
            u, a, b = key
            out[idx] = self._predict_gap(V, u, a, b, ts_all[idx])
        bad = ~np.isfinite(out)
        out[bad] = h.reference.values[bad]          # e.g. a gap at the edge of the day
        pred[miss] = np.clip(out, 0, None)
        return pred

    def _predict_gap(self, V, u, a, b, ts):
        j = ev.UI[u]
        col = V[:, j]
        base = line(col, a, b, ts, self.n_anchor)
        if self.method in ("interp", "anchor") or a is None or b is None:
            return base
        if self.method in ("group", "knn"):
            out = base.copy()
            done = np.zeros(len(ts), bool)
            pos = (ts - a) / (b - a)
            for c in self.helpers[u]:                 # best partner first
                if (u, c) not in self.beta:
                    continue
                hr = helper_ratio(V, [c], a, b, ts, self.n_anchor)
                use = ~done & np.isfinite(hr)
                if not use.any():
                    continue
                lr = np.log(np.clip(hr[use], .2, 5))
                if self.method == "group":
                    out[use] = base[use] * np.exp(self.beta[(u, c)] * lr)
                else:
                    X, Y = self.knn[(u, c)]
                    vals = []
                    for q in np.c_[lr, .1 * pos[use]]:
                        d = np.abs(X - q).sum(1)
                        nn = np.argpartition(d, min(KNN_K, len(d) - 1))[:KNN_K]
                        vals.append(np.median(Y[nn]))
                    out[use] = base[use] * np.exp(np.array(vals))
                done |= use
            return out
        if self.method == "ls":
            return self._ls(V, u, a, b, ts, base)
        raise ValueError(self.method)

    def _ls(self, V, u, a, b, ts, base):
        j = ev.UI[u]
        hs = [c for c in self.helpers[u] if np.isfinite(V[ts, ev.UI[c]]).all()
              and np.isfinite(V[[a, b], ev.UI[c]]).all()]
        if not hs:
            return base
        win = np.arange(max(0, a - LS_WINDOW), min(1440, b + LS_WINDOW + 1))
        X = V[np.ix_(win, [ev.UI[c] for c in hs])]
        y = V[win, j]
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        if ok.sum() < 15:
            return base
        Xm, ym = X[ok].mean(0), y[ok].mean()
        Xc, yc = X[ok] - Xm, y[ok] - ym
        lam = LS_RIDGE * np.trace(Xc.T @ Xc) / len(hs)
        coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(len(hs)), Xc.T @ yc)

        def fit_at(tt):
            return ym + (V[np.ix_(np.atleast_1d(tt), [ev.UI[c] for c in hs])] - Xm) @ coef

        # shift so that the fit meets the released values at both ends (residual interpolated)
        ra, rb = V[a, j] - fit_at(a)[0], V[b, j] - fit_at(b)[0]
        res = ra + (rb - ra) * (ts - a) / (b - a)
        return fit_at(ts) + res


# ---------------------------------------------------------------------------------------
# Combining with other kinds
# ---------------------------------------------------------------------------------------
def splice(res_base: ev.Result, res_missing: ev.Result, name: str = "") -> ev.Result:
    """Harness result with res_base's predictions for forecast / hidden / hidden-future and
    res_missing's for missing. Valid because the kinds are predicted independently (v1 predicts
    each kind with its own model; the missing methods never look at other kinds' predictions)."""
    h = res_base.holes.copy()
    m = res_missing.holes.set_index("id").pred
    sel = (h.kind == "missing").values
    assert set(h.id[sel]) == set(m.index[res_missing.holes.set_index("id").kind == "missing"]), "different holes"
    h.loc[sel, "pred"] = m.reindex(h.id[sel]).values
    return ev.Result(ev.score_table(h), h, res_base.design, res_base.seed, res_base.ref_mode)


class CombinedAlgorithm:
    """Real-submission algorithm: `base` for forecast / hidden / hidden-future, `missing` (a
    MissingAlgorithm) for the missing holes."""

    def __init__(self, base, missing):
        self.base, self.missing = base, missing

    def fit(self, train):
        self.base.fit(train)
        self.missing.fit(train)
        return self

    def predict(self, rec, holes):
        p = np.asarray(self.base.predict(rec, holes), float)
        m = (holes.kind == "missing").values
        if m.any():
            p[m] = np.asarray(self.missing.predict(rec, holes), float)[m]
        return p


# ---------------------------------------------------------------------------------------
# Round 3: the FIRST version of "group" (round 2, before the two changes made after seeing
# harness failures), kept to measure what those changes did (round 3, hypothesis 3).
#   * helpers: up to 3 cameras with correlation of changes >= 0.25, combined as
#     sum(helper values) / sum(helper lines);
#   * one strength (beta) per camera;
#   * the original gap simulator (random camera and random position in the day; most draws
#     fall outside the recordings and are discarded).
# ---------------------------------------------------------------------------------------
def simulate_gaps_original(recs, rng, lengths, n_per_rec: int = 400):
    out = []
    for r in recs:
        V = r.values
        for _ in range(n_per_rec):
            u = ev.UNITS[rng.integers(len(ev.UNITS))]
            x = V[:, ev.UI[u]]
            L = int(rng.choice(lengths))
            a = int(rng.integers(0, 1440 - L - 1)); b = a + L + 1
            if np.isfinite(x[a:b + 1]).all():
                out.append((r, u, a, b))
    return out


class GroupV0:
    """Round 2's first 'group' version. options: fixed_sampler=True swaps in the corrected
    simulator (to separate the two changes)."""

    def __init__(self, seed: int = 0, fixed_sampler: bool = False):
        self.seed, self.fixed_sampler = seed, fixed_sampler

    def fit(self, train):
        rng = np.random.default_rng(self.seed)
        recs = list(train.full.values()) + list(train.released.values())
        self.helpers, _ = choose_helpers(recs, k=3, min_corr=0.25)
        gaps = (simulate_gaps if self.fixed_sampler else simulate_gaps_original)(recs, rng, test_gap_lengths())
        rows = []
        for r, u, a, b in gaps:
            V = r.values.copy(); j = ev.UI[u]; ts = np.arange(a + 1, b)
            y = V[ts, j].copy(); V[ts, j] = np.nan
            ln = line(V[:, j], a, b, ts, 1)
            hr = helper_ratio(V, self.helpers[u], a, b, ts, 1)
            for y_, l_, h_ in zip(y, ln, hr):
                if np.isfinite(l_) and l_ > 0 and np.isfinite(h_):
                    rows.append((u, h_, l_, y_))
        G = pd.DataFrame(rows, columns=["unit", "hr", "line", "y"])
        self.beta = {u: 1.0 for u in ev.UNITS}
        for u, g in G.groupby("unit"):
            if len(g) < 50:
                continue
            lr = np.log(np.clip(g.hr.values, .2, 5))
            err = [np.abs(g.y.values - g.line.values * np.exp(bt * lr)).mean() for bt in BETAS]
            self.beta[u] = float(BETAS[int(np.argmin(err))])
        return self

    def predict(self, rec, holes):
        pred = holes["reference"].values.astype(float).copy()
        V = rec.values
        for i in np.flatnonzero((holes.kind == "missing").values):
            x = holes.iloc[i]; u = x.unit; t = int(x.minute_of_day)
            a, b = gap_bounds(V[:, ev.UI[u]], t)
            if a is None or b is None:
                continue
            base = line(V[:, ev.UI[u]], a, b, [t], 1)[0]
            hr = helper_ratio(V, self.helpers[u], a, b, [t], 1)[0]
            lr = np.log(np.clip(hr if np.isfinite(hr) else 1.0, .2, 5))
            pred[i] = max(0.0, base * np.exp(self.beta[u] * lr))
        return pred
