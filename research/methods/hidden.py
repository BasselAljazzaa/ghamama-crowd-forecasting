"""
Methods for the `hidden` and `hidden-future` kinds (round 4).

A hidden camera is blank for the whole test day. On Saturday Sep 19 (private board) that is
cam_D, while its group partners cam_B and cam_G are visible. On Friday Sep 18 (public board)
cam_B and cam_G are hidden together and cam_D is visible.

Hidden holes may use the whole released table of the day. Hidden-future holes ("the hidden
camera at now + 1 ... now + 15") may use no row after `now`.

Building block: the smoothed camera level
    The counter is noisy (about 10% of the level per minute on B and D, 22% on G). Every method
    below therefore reads each visible camera as the mean of its released values in a short
    window around the minute: +-3 minutes for hidden holes ("centered"), the 5 minutes up to and
    including `now` for hidden-future holes ("trailing", nothing after `now`).

Hidden methods ("families"; the reference recipe is the organizers' one):
  pre-registered (reports/round_04_designs.md):
  "ref"         best single camera x constant scale, at the minute itself (the reference).
  "ref_smooth"  the same scale x the SMOOTHED source camera. Pure noise removal.
  "ls_group"    least squares in log space:
                    log(target) = a + b * friday + sum_c w_c * log(smoothed camera c)
                using the target's group partners (B, D, G) that are visible; only when none is
                visible, the other cameras (A, C, E, F, H). Fitted on the allowed days, weighted
                by the target's level (so busy minutes count more, as in the MAE).
  "ls_all"      the same with every visible camera among A-H.
  "prayer"      "ls_group" x a correction that depends on the minutes from the nearest adhan and
                on Friday/Saturday: the average log error of "ls_group" on the training days in
                10-minute bins, shrunk toward 0 where a bin has little data.
  "knn"         "ls_group" x the median log error of the 25 most similar training minutes (same
                target and cameras; similarity in minutes-from-adhan, weekday, camera levels).
  added after the first results (see the round 4 report, section 3):
  "ratio_prayer"    the target-to-partner RATIO as a function of prayer time: the reference's
                    own source camera (smoothed) x exp(a + b * friday) x the same prayer-time
                    correction as "prayer". The slope on the partner is fixed at 1, so when every
                    camera is 15% busier, the estimate is 15% higher too.
  "ratio_prayer_p"  the same, but the correction is learned per prayer (Dhuhr, Asr, ...): bins of
                    (weekday, prayer, 10 minutes), shrunk toward (prayer, 10 minutes) across both
                    weekdays, which is shrunk toward 0.

Hidden-future methods (variants, each for a hidden model family):
  "ref"         the hidden reference at `now`, held flat.
  "now_flat"    the hidden model applied to the trailing camera levels at `now`. For the families
                with a prayer correction, the correction is read at the target minute (a clock
                time, so nothing after `now` is used).
  "partner_fc"  the hidden model applied to the visible cameras' FORECASTS at now + h, made by
                v2's forecast model (our second-strongest kind) from the view truncated at `now`.
                In plain words: estimate the hidden camera now, then move it the way its visible
                partners are predicted to move.
  "partner_fc_half"  halfway (in log) between "now_flat" and "partner_fc".
The family "v2hid" uses v2's own hidden model (the best hidden method in round 4) instead of the
families above: "now_flat" = v2's hidden model on the view truncated at `now`, read at `now`;
"partner_fc" = v2's hidden model at now + h on the truncated view whose visible cameras are filled
after `now` with v2's forecasts (everything computed from rows up to `now`).

`HiddenAlgorithm` follows the harness interface. Forecast and missing holes get the reference,
so its harness results are used only for the hidden / hidden-future columns (see `splice`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluation as ev

GROUP = {"cam_B": ("cam_D", "cam_G"), "cam_D": ("cam_B", "cam_G"), "cam_G": ("cam_B", "cam_D")}
OTHERS = ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")
PRAYER_NAMES = ("fajr",) + ev.DAY_PRAYERS
HALF = 3                 # centered smoothing half-width (hidden)
TRAIL = 5                # trailing window length at `now` (hidden-future)
RIDGE = 1e-2             # ridge on the slopes (relative to the total weight)
MIN_ROWS = 200           # minimal training minutes for a camera set
BIN = 10                 # minutes per prayer-time bin
N0 = 30                  # shrinkage: a bin with n minutes keeps n / (n + N0) of its own mean error
KNN_K = 25
PRAYER_WIN = (-60, 90)   # minutes from the adhan covered by the prayer correction
PRE_REGISTERED = ("ref", "ref_smooth", "ls_group", "ls_all", "prayer", "knn")
POST_HOC = ("ratio_prayer", "ratio_prayer_p")
HIDDEN_METHODS = PRE_REGISTERED + POST_HOC
MODEL_FAMILIES = ("ls_group", "ls_all", "prayer", "knn") + POST_HOC
HF_VARIANTS = ("ref", "now_flat", "partner_fc", "partner_fc_half")


# ---------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------
def window_means(V: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Per minute t and camera: mean of the released values in [t + lo, t + hi] (NaN if none)."""
    ok = np.isfinite(V)
    cx = np.vstack([np.zeros(V.shape[1]), np.cumsum(np.where(ok, V, 0.0), 0)])
    cn = np.vstack([np.zeros(V.shape[1]), np.cumsum(ok, 0)])
    t = np.arange(V.shape[0])
    a, b = np.clip(t + lo, 0, V.shape[0]), np.clip(t + hi + 1, 0, V.shape[0])
    s, n = cx[b] - cx[a], cn[b] - cn[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def centered(V):
    return window_means(V, -HALF, HALF)


def trailing(V):
    return window_means(V, -(TRAIL - 1), 0)


def adhan_position(day: str, t):
    """(signed minutes from the adhan, prayer index into PRAYER_NAMES) for the adhan whose window
    [-60, +90] contains t (the closest if two do); (NaN, -1) outside every window."""
    P = ev.prayer_times(day)
    t = np.asarray(t, float)
    out, which = np.full(t.shape, np.nan), np.full(t.shape, -1)
    best = np.full(t.shape, np.inf)
    for i, p in enumerate(PRAYER_NAMES):
        m = t - P[p]
        ok = (m >= PRAYER_WIN[0]) & (m <= PRAYER_WIN[1]) & (np.abs(m) < best)
        out, which = np.where(ok, m, out), np.where(ok, i, which)
        best = np.where(ok, np.abs(m), best)
    return out, which


def minutes_from_adhan(day: str, t) -> np.ndarray:
    return adhan_position(day, t)[0]


def is_fri(weekday: str) -> float:
    return 1.0 if weekday.startswith("Fri") else 0.0


class LogLS:
    """Weighted ridge least squares: log y = a + b * fri + sum_c w_c * log x_c (+ offset)."""

    def fit(self, X: np.ndarray, fri: np.ndarray, logy: np.ndarray, w: np.ndarray):
        Z = np.column_stack([np.ones(len(logy)), fri, X])
        P = np.eye(Z.shape[1]) * RIDGE * w.sum()
        P[0, 0] = 0.0
        if np.ptp(fri) == 0:          # one weekday type only: the friday term cannot be learned
            P[1, 1] = 1e9
        W = w[:, None]
        self.beta = np.linalg.solve(Z.T @ (W * Z) + P, Z.T @ (w * logy))
        return self

    def predict_log(self, X, fri):
        Z = np.column_stack([np.ones(len(X)), fri, X])
        return Z @ self.beta


def shrunk_means(res, keys, n0=N0, parent=None):
    """dict key -> mean residual of that key, shrunk toward parent(key) (or 0): the result is
    parent + (mean - parent) * n / (n + n0)."""
    out = {}
    df = pd.DataFrame({"k": list(keys), "r": res})
    for k, g in df.groupby("k"):
        p = parent(k) if parent else 0.0
        n = len(g)
        out[k] = p + (g.r.mean() - p) * n / (n + n0)
    return out


# ---------------------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------------------
class HiddenAlgorithm:
    """Hidden and hidden-future predictions (other kinds: the reference).

    hidden     one of HIDDEN_METHODS
    hf_model   hidden model family used for hidden-future (one of MODEL_FAMILIES)
    hf         hidden-future variant (one of HF_VARIANTS)
    store      optional dict: if given, EVERY hidden variant and every hidden-future variant of
               every family in `hf_models` is computed and stored per hole id
               (store[id] = {name: value}), so one harness run scores them all.
    partner_fc compute the "partner_fc" variants (needs v2 fitted on the fold: slow). Always on
               when hf is one of them.
    """

    def __init__(self, seed: int = 0, hidden: str = "ratio_prayer_p", hf_model: str = "ratio_prayer_p",
                 hf: str = "now_flat", store: dict | None = None, partner_fc: bool = True,
                 hf_models=("ls_group", "ratio_prayer", "ratio_prayer_p", "v2hid")):
        self.seed, self.hidden, self.hf, self.hf_model, self.store = seed, hidden, hf, hf_model, store
        self.partner_fc = partner_fc or hf.startswith("partner_fc")
        self.hf_models = tuple(hf_models) if store is not None else (hf_model,)
        self._v2 = None
        self._filled = {}

    # ---- training -------------------------------------------------------------------
    def fit(self, train):
        self.train = train
        self.full = list(train.full.values())
        recs = self.full + list(train.released.values())
        self.data = []         # per training recording: raw, centered, weekday, adhan minutes, prayer
        for r in recs:
            m, p = adhan_position(r.day, np.arange(1440))
            self.data.append((r.values, centered(r.values), is_fri(r.weekday), m, p))
        self._models, self._supp, self._src = {}, {}, {}
        return self

    def _rows(self, u, cams):
        """Training rows for target u from camera set cams: X (logs), fri, y, minutes, prayer."""
        j = ev.UI[u]
        Xs, F, Y, M, Pr = [], [], [], [], []
        for V, S, fri, mins, pr in self.data:
            y = V[:, j]
            X = S[:, [ev.UI[c] for c in cams]] if cams else np.zeros((1440, 0))
            ok = np.isfinite(y) & (y > 0) & np.isfinite(X).all(1) & (X > 0).all(1)
            if ok.sum():
                Xs.append(np.log(X[ok])); Y.append(y[ok]); F.append(np.full(ok.sum(), fri))
                M.append(mins[ok]); Pr.append(pr[ok])
        if not Y:
            return None
        return np.vstack(Xs), np.concatenate(F), np.concatenate(Y), np.concatenate(M), np.concatenate(Pr)

    def _support(self, u, cams):
        """Drop cameras (the one with the fewest joint training minutes first) until the set has
        MIN_ROWS training minutes."""
        key0 = (u, tuple(cams))
        if key0 in self._supp:
            return self._supp[key0]
        cams = list(cams)
        while cams:
            d = self._rows(u, cams)
            if d is not None and len(d[2]) >= MIN_ROWS:
                break
            counts = []
            for c in cams:
                d1 = self._rows(u, [c])
                counts.append(0 if d1 is None else len(d1[2]))
            cams.pop(int(np.argmin(counts)))
        self._supp[key0] = tuple(cams)
        return self._supp[key0]

    def source(self, u, avail):
        """The reference recipe's source camera among `avail` (fitted on the full days)."""
        key = (u, tuple(avail))
        if key not in self._src:
            self._src[key] = ev.fit_hidden_source(self.full, u, list(avail))
        return self._src[key]

    def model(self, u, cams, ratio: bool = False):
        """Fitted pieces for (target, camera set): the log-linear model, the prayer corrections
        (pooled over prayers, and per prayer) and the KNN memory."""
        key = (u, cams, ratio)
        if key in self._models:
            return self._models[key]
        X, fri, y, mins, pr = self._rows(u, cams)
        if ratio:      # slope 1 on the single partner: log(y / x) = a + b * fri
            ls = LogLS().fit(np.zeros((len(y), 0)), fri, np.log(y) - X[:, 0], w=y)
            res = np.log(y) - X[:, 0] - ls.predict_log(np.zeros((len(y), 0)), fri)
        else:
            ls = LogLS().fit(X, fri, np.log(y), w=y)
            res = np.log(y) - ls.predict_log(X, fri)
        b = np.floor(mins / BIN)
        inside = np.isfinite(b)
        # pooled over prayers: (weekday, bin) shrunk toward 0
        corr = shrunk_means(res[inside], zip(fri[inside], b[inside]))
        # per prayer: (weekday, prayer, bin) -> (prayer, bin) -> 0
        cp = shrunk_means(res[inside], zip(pr[inside], b[inside]))
        corr_p = shrunk_means(res[inside], zip(fri[inside], pr[inside], b[inside]),
                              parent=lambda k: cp.get((k[1], k[2]), 0.0))
        mm = np.where(np.isfinite(mins), mins, 120.0) / 30.0
        Fk = np.column_stack([mm, 2 * fri, X])
        mu, sd = Fk.mean(0), Fk.std(0) + 1e-9
        mu[:2], sd[:2] = 0.0, 1.0
        m = dict(ls=ls, corr=corr, corr_p=corr_p, cp=cp, knn=((Fk - mu) / sd, res, mu, sd), ratio=ratio)
        self._models[key] = m
        return m

    def cams_for(self, u, avail, family):
        """Camera set used by a family for target u, given the cameras available at a minute."""
        avail = [c for c in avail if c not in ev.HIDDEN_PLACES[u]]
        if family in POST_HOC:
            if not avail:
                return ()
            return (self.source(u, avail)[0],)
        group = [c for c in GROUP[u] if c in avail]
        if family == "ls_all":
            cams = group + [c for c in OTHERS if c in avail]
        else:
            cams = group if group else [c for c in OTHERS if c in avail]
        return self._support(u, cams)

    def predict_family(self, family, u, cams, Xlog, fri, t, day):
        """Prediction (people) of target u at minutes t from log camera levels Xlog."""
        if not cams:
            return np.full(len(Xlog), np.nan)
        m = self.model(u, cams, ratio=family in POST_HOC)
        mins, pr = adhan_position(day, t)
        lp = m["ls"].predict_log(np.zeros((len(Xlog), 0)) if m["ratio"] else Xlog, np.full(len(Xlog), fri))
        if m["ratio"]:
            lp = lp + Xlog[:, 0]
        b = np.floor(mins / BIN)
        if family in ("prayer", "ratio_prayer"):
            lp = lp + np.array([m["corr"].get((fri, k), 0.0) if np.isfinite(k) else 0.0 for k in b])
        elif family == "ratio_prayer_p":
            lp = lp + np.array([m["corr_p"].get((fri, p, k), m["cp"].get((p, k), 0.0)) if np.isfinite(k) else 0.0
                                for p, k in zip(pr, b)])
        elif family == "knn":
            Fk, res, mu, sd = m["knn"]
            mm = np.where(np.isfinite(mins), mins, 120.0) / 30.0
            Q = (np.column_stack([mm, np.full(len(Xlog), 2 * fri), Xlog]) - mu) / sd
            add = []
            for q in Q:
                d = ((Fk - q) ** 2).sum(1)
                add.append(np.median(res[np.argpartition(d, KNN_K)[:KNN_K]]))
            lp = lp + np.array(add)
        return np.exp(lp)

    # ---- prediction -----------------------------------------------------------------
    def predict(self, rec, holes):
        pred = holes["reference"].values.astype(float).copy()
        variants = {}
        self._filled = {}          # per call only, so the scramble audit's runs never share it
        V = rec.values
        fri = is_fri(rec.weekday)
        hid = (holes.kind == "hidden").values
        if hid.any():
            S = centered(V)
            for u in holes.unit[hid].unique():
                idx = np.flatnonzero(hid & (holes.unit == u).values)
                t = holes.minute_of_day.values[idx].astype(int)
                out = {"ref": holes["reference"].values[idx].astype(float)}
                vis = [c for c in ev.UNITS if np.isfinite(V[:, ev.UI[c]]).any()]
                src, k = ev.fit_hidden_source(self.full, u, vis)
                sm = k * S[t, ev.UI[src]]
                out["ref_smooth"] = np.where(np.isfinite(sm), sm, out["ref"])
                fams = MODEL_FAMILIES if self.store is not None else (
                    (self.hidden,) if self.hidden in MODEL_FAMILIES else ())
                for fam in fams:
                    p = np.full(len(idx), np.nan)
                    for key, pos in self._camsets(S, u, t, fam).items():
                        if key:
                            X = np.log(S[np.ix_(t[pos], [ev.UI[c] for c in key])])
                            p[pos] = self.predict_family(fam, u, key, X, fri, t[pos], rec.day)
                    out[fam] = np.where(np.isfinite(p), p, out["ref_smooth"])
                for name, p in out.items():
                    variants.setdefault(name, {}).update(zip(idx, p))
                pred[idx] = out[self.hidden]
        hf = (holes.kind == "hidden-future").values
        if hf.any():
            Tr = None
            for (u, now), g in holes[hf].groupby(["unit", "now_minute_of_day"]):
                idx = holes.index.get_indexer(g.index)
                now = int(now)
                t = g.minute_of_day.values.astype(int)
                ref = g["reference"].values.astype(float)
                Tr = trailing(V[:now + 1])           # nothing after `now`
                avail = [c for c in ev.UNITS if np.isfinite(Tr[now, ev.UI[c]])
                         and np.isfinite(ev.last_value(V[:, ev.UI[c]], now, ev.FORECAST_MAX_AGE)[0])]
                out = {"hf:ref": ref}
                fc_cache = {}
                for fam in self.hf_models:
                    names = {v: f"hf:{fam}:{v}" if self.store is not None else f"hf:{v}" for v in HF_VARIANTS[1:]}
                    if fam == "v2hid":
                        flat = self._v2_hidden(rec, now, u, np.full(len(t), now), ref, filled=False)
                        out[names["now_flat"]] = flat
                        if self.partner_fc:
                            fc = self._v2_hidden(rec, now, u, t, ref, filled=True)
                            out[names["partner_fc"]] = fc
                            out[names["partner_fc_half"]] = np.exp(0.5 * (np.log(np.maximum(flat, 1e-3)) + np.log(np.maximum(fc, 1e-3))))
                        continue
                    cams = self.cams_for(u, avail, fam)
                    if cams:
                        X0 = np.log(np.tile(Tr[now, [ev.UI[c] for c in cams]], (len(t), 1)))
                        flat = self.predict_family(fam, u, cams, X0, fri, t, rec.day)
                        out[names["now_flat"]] = flat
                        if self.partner_fc:
                            need = [c for c in cams if c not in fc_cache]
                            if need:
                                fc_cache.update(zip(need, self._partner_forecasts(rec, now, need, g.horizon.values.astype(int)).T))
                            Fc = np.column_stack([fc_cache[c] for c in cams])
                            fc = self.predict_family(fam, u, cams, np.log(Fc), fri, t, rec.day)
                            fc = np.where(np.isfinite(fc), fc, flat)
                            out[names["partner_fc"]] = fc
                            out[names["partner_fc_half"]] = np.exp(0.5 * (np.log(flat) + np.log(fc)))
                    for n in names.values():
                        out.setdefault(n, ref)
                for name, p in out.items():
                    p = np.where(np.isfinite(p), p, ref)
                    variants.setdefault(name, {}).update(zip(idx, p))
                if self.store is None:
                    pred[idx] = [variants["hf:" + self.hf][i] for i in idx]
        if self.store is not None:
            ids = holes.id.values
            for name, d in variants.items():
                for i, v in d.items():
                    self.store.setdefault(ids[i], {})[name] = float(max(v, 0.0))
        return np.clip(pred, 0, None)

    def _camsets(self, S, u, t, family):
        """Group the minutes t by the camera set available there (smoothed value present)."""
        sets = {}
        for i, tt in enumerate(t):
            avail = [c for c in ev.UNITS if c != u and np.isfinite(S[tt, ev.UI[c]]) and S[tt, ev.UI[c]] > 0]
            sets.setdefault(self.cams_for(u, avail, family), []).append(i)
        return {k: np.array(v) for k, v in sets.items()}

    def _get_v2(self):
        if self._v2 is None:
            from baselines import V2Algorithm
            self._v2 = V2Algorithm(self.seed).fit(self.train)
        return self._v2

    def _v2_hidden(self, rec, now, u, t, ref, filled: bool):
        """v2's hidden model for camera u at minutes t, on the view truncated at `now`, or (filled)
        on that view with every camera that has a released value in the 5 minutes up to `now`
        filled at now+1..now+15 with v2's forecast. Only rows up to `now` are used."""
        view = rec if rec.now == now else rec.truncated(now)
        if filled:
            key = (rec.name, now)
            if key not in self._filled:
                cams = [c for c in ev.UNITS
                        if np.isfinite(ev.last_value(view.values[:, ev.UI[c]], now, ev.FORECAST_MAX_AGE)[0])]
                hs = np.arange(1, ev.TW_MAX_H + 1)
                F = self._partner_forecasts(view, now, cams, hs)
                Vf = view.values.copy()
                for j, c in enumerate(cams):
                    ok = now + hs < 1440
                    Vf[now + hs[ok], ev.UI[c]] = F[ok, j]
                self._filled[key] = ev.Recording(view.name, view.day, view.weekday, Vf)
            view = self._filled[key]
        q = pd.DataFrame(dict(id=[f"vh_{u}_{i}" for i in range(len(t))], recording=rec.name, day=rec.day,
                              weekday=rec.weekday, unit=u, minute_of_day=np.asarray(t, int), kind="hidden",
                              now_minute_of_day=np.nan, horizon=np.nan, reference=ref))[ev.HOLE_COLUMNS]
        return np.asarray(self._get_v2().predict(view, q), float)

    def _partner_forecasts(self, rec, now, cams, horizons):
        """v2's forecast of each camera in `cams` at now + h (len(horizons) x len(cams)), from the
        view truncated at `now`. v2 is fitted lazily on the same training set."""
        self._get_v2()
        rows = []
        for c in cams:
            last = ev.last_value(rec.values[:, ev.UI[c]], now, ev.FORECAST_MAX_AGE)[0]
            for h in horizons:
                rows.append(dict(id=f"pf_{c}_{h}", recording=rec.name, day=rec.day, weekday=rec.weekday,
                                 unit=c, minute_of_day=now + int(h), kind="forecast",
                                 now_minute_of_day=float(now), horizon=float(h), reference=last))
        q = pd.DataFrame(rows)[ev.HOLE_COLUMNS]
        view = rec if rec.now == now else rec.truncated(now)
        p = np.asarray(self._v2.predict(view, q), float)
        return p.reshape(len(cams), len(horizons)).T


# ---------------------------------------------------------------------------------------
# Results helpers
# ---------------------------------------------------------------------------------------
def results_from_store(res: ev.Result, store: dict) -> dict:
    """One harness Result per stored variant (hidden variants on hidden holes, 'hf:' variants on
    hidden-future holes; other kinds keep res's predictions, i.e. the reference)."""
    out = {}
    names = sorted({n for d in store.values() for n in d})
    for n in names:
        h = res.holes.copy()
        kind = "hidden-future" if n.startswith("hf:") else "hidden"
        sel = (h.kind == kind).values
        h.loc[sel, "pred"] = [store[i][n] for i in h.id[sel]]
        out[n] = ev.Result(ev.score_table(h), h, res.design, res.seed, res.ref_mode)
    return out


def splice(res_base: ev.Result, res_new: ev.Result, kinds=("hidden", "hidden-future")) -> ev.Result:
    """res_base's predictions, with res_new's for the given kinds (same holes)."""
    h = res_base.holes.copy()
    m = res_new.holes.set_index("id").pred
    sel = h.kind.isin(kinds).values
    h.loc[sel, "pred"] = m.reindex(h.id[sel]).values
    assert np.isfinite(h.pred).all(), "different holes"
    return ev.Result(ev.score_table(h), h, res_base.design, res_base.seed, res_base.ref_mode)


def blend(res_a: ev.Result, res_b: ev.Result, w: float = 0.5, kinds=("hidden", "hidden-future")) -> ev.Result:
    """w * a + (1 - w) * b on the given kinds (a's predictions elsewhere)."""
    h = res_a.holes.copy()
    b = res_b.holes.set_index("id").pred.reindex(h.id).values
    sel = h.kind.isin(kinds).values
    h.loc[sel, "pred"] = w * h.pred[sel].values + (1 - w) * b[sel]
    return ev.Result(ev.score_table(h), h, res_a.design, res_a.seed, res_a.ref_mode)


class SpliceAlgorithm:
    """Real-submission algorithm: `base` for forecast and missing, `new` for hidden and
    hidden-future, blended as w * new + (1 - w) * base per kind (w = 0 keeps base)."""

    def __init__(self, base, new, w_hidden: float = 1.0, w_hf: float = 1.0):
        self.base, self.new, self.w = base, new, {"hidden": w_hidden, "hidden-future": w_hf}

    def fit(self, train):
        self.base.fit(train)
        self.new.fit(train)
        return self

    def predict(self, rec, holes):
        p = np.asarray(self.base.predict(rec, holes), float)
        q = np.asarray(self.new.predict(rec, holes), float)
        for k, w in self.w.items():
            m = (holes.kind == k).values
            p[m] = w * q[m] + (1 - w) * p[m]
        return p
