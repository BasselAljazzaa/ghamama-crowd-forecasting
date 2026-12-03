"""
Round 7, Task A: time-series algorithms, run under the harness rules.

Forecasters (forecast holes; for hidden-future holes they forecast the hidden camera's reference
source camera, whose relative move is used as a shape). Each forecaster sees ONLY the view truncated
at `now` (the runner below passes `view.truncated(now)`, as ev.predict_target does).

  LL      local level state-space model = simple exponential smoothing (Kalman filter, log scale)
  LLT     local linear trend state-space model = Holt's linear trend (Kalman filter, log scale)
  ARIMA   ARIMA on log values; order chosen by AIC among ARIMA_ORDERS
  VAR     VAR(p) on minute-to-minute changes of log counts of the visible cameras of a group,
          estimated by least squares on the fold's training rows (full days + released views),
          p by BIC in 1..5; iterated 15 steps from the last p minutes before `now`
  CB_S    Chronos-Bolt-small, zero-shot median forecast (Apache-2.0)
  CB_B    Chronos-Bolt-base, zero-shot
  C2      Chronos-2, univariate, zero-shot
  C2G     Chronos-2, the camera's visible group in one multivariate context
  C2P     Chronos-2 with a prayer covariate: past and future values of log(last week's
          prayer-aligned profile of that camera), built only from the fold's allowed days

Context of every forecaster: the camera's released values on the target day, from the first
minute of the recording to `now`, gaps (the 30-minute blanks) as missing values.

Missing-value smoothers (whole released day allowed for missing holes):
  K1      local level Kalman smoother on the camera's released day (log scale)
  K2      local linear trend Kalman smoother

Nothing here reads sample_submission.csv. Hidden holes are not modelled (returned as the
reference): the hidden camera has no value on its day, so a filter has nothing to update.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

H_MAX = 15
GROUPS = (("cam_A", "cam_E", "cam_F"), ("cam_B", "cam_D", "cam_G"), ("cam_C", "cam_H"))
GROUP_OF = {u: g for g in GROUPS for u in g}
ARIMA_ORDERS = ((0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 1, 0), (1, 0, 0))
CHRONOS = {"CB_S": "amazon/chronos-bolt-small", "CB_B": "amazon/chronos-bolt-base",
           "C2": "amazon/chronos-2"}
# Hugging Face revisions used in round 7 (weights licence: Apache-2.0). Pinned so the files rebuild exactly.
REVISION = {"amazon/chronos-bolt-small": "772f3d25d38aec6d914c8949dab4462e2d46f5d8",
            "amazon/chronos-bolt-base": "5d9f166d69f47aef3401367a7b842e78fe97b121",
            "amazon/chronos-2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
            "google/timesfm-2.5-200m-pytorch": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"}
CLASSICAL = ("LL", "LLT", "ARIMA", "VAR")
FOUNDATION = ("CB_S", "CB_B", "C2", "C2G", "C2P")
ALL_FORECASTERS = CLASSICAL + FOUNDATION
SMOOTHERS = ("K1", "K2")

_PIPES: dict = {}


def chronos_pipeline(model_id: str):
    """Load a Chronos pipeline once per process (CPU, float32)."""
    if model_id not in _PIPES:
        import torch
        from chronos import BaseChronosPipeline
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        _PIPES[model_id] = BaseChronosPipeline.from_pretrained(model_id, revision=REVISION[model_id],
                                                                device_map="cpu", dtype=torch.float32)
    return _PIPES[model_id]


TIMESFM = "google/timesfm-2.5-200m-pytorch"     # optional forecaster "TFM" (Apache-2.0), run separately


def timesfm_model():
    """TimesFM 2.5 (200M), compiled once per process. It fills gaps by linear interpolation itself."""
    if TIMESFM not in _PIPES:
        import timesfm
        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM)
        m.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=64, normalize_inputs=True,
                                         use_continuous_quantile_head=True, infer_is_positive=True,
                                         fix_quantile_crossing=True))
        _PIPES[TIMESFM] = m
    return _PIPES[TIMESFM]


# ---------------------------------------------------------------------------------------
# Prayer-aligned profile (for C2P): built only from the recordings a fold allows
# ---------------------------------------------------------------------------------------
def _smooth5(V: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame(V).rolling(5, center=True, min_periods=2).mean().values


def profile_for_day(recs: list, day: str, weekday: str) -> np.ndarray:
    """1440 x 13 log profile on `day`'s clock: for each allowed recording, its 5-minute smoothed
    log counts read at the same position relative to the prayers (ev.prayer_warp); median over
    recordings of the same weekday, filled from all recordings where the weekday has none;
    then an 11-minute rolling median (as v2's profiles)."""
    t = np.arange(1440)
    stacks = {"same": [], "all": []}
    for r in recs:
        src = np.clip(np.rint(ev.prayer_warp(day, r.day, t)).astype(int), 0, 1439)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log(_smooth5(r.values))[src]
        stacks["all"].append(L)
        if r.weekday == weekday:
            stacks["same"].append(L)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, s in stacks.items():
            out[k] = np.nanmedian(np.stack(s), 0) if s else np.full((1440, 13), np.nan)
    P = np.where(np.isfinite(out["same"]), out["same"], out["all"])
    return pd.DataFrame(P).rolling(11, center=True, min_periods=3).median().values


# ---------------------------------------------------------------------------------------
# Classical forecasters (statsmodels, Kalman filter handles the gaps)
# ---------------------------------------------------------------------------------------
def _context(V: np.ndarray, j: int, now: int, start: int) -> np.ndarray:
    return V[start:now + 1, j]


def uc_forecast(y_log: np.ndarray, kind: str) -> np.ndarray:
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = UnobservedComponents(y_log, level=kind)
        r = m.fit(disp=False, maxiter=200)
        return np.asarray(r.forecast(H_MAX))


def arima_forecast(y_log: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.arima.model import ARIMA
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for o in ARIMA_ORDERS:
            try:
                r = ARIMA(y_log, order=o, trend="c" if o[1] == 0 else "n").fit()
            except Exception:
                continue
            if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
                best = (r.aic, r)
    return np.asarray(best[1].forecast(H_MAX)) if best else np.full(H_MAX, np.nan)


def uc_smooth(y_log: np.ndarray, kind: str) -> np.ndarray:
    """Smoothed level of a local level / local linear trend model (gaps are missing values)."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = UnobservedComponents(y_log, level=kind).fit(disp=False, maxiter=200)
        return np.asarray(r.smoothed_state[0])


class GroupVAR:
    """VAR(p) on minute changes of log counts, one per set of cameras, fitted on training rows."""

    def __init__(self, recs: list):
        self.L = [np.log(r.values) for r in recs]
        self.models: dict = {}

    def _design(self, cams, p):
        idx = [ev.UI[c] for c in cams]
        X, Y = [], []
        for L in self.L:
            D = np.diff(L[:, idx], axis=0)                 # row t = change from t to t+1
            ok = np.isfinite(D).all(1)
            for t in range(p, len(D)):
                if ok[t - p:t + 1].all():
                    Y.append(D[t]); X.append(np.concatenate([D[t - k] for k in range(1, p + 1)]))
        if not Y:
            return None, None
        return np.array(X), np.array(Y)

    def fit(self, cams: tuple):
        if cams in self.models:
            return self.models[cams]
        best = None
        for p in range(1, 6):
            X, Y = self._design(cams, p)
            if X is None or len(Y) < 50 * (1 + p * len(cams)):
                continue
            X1 = np.column_stack([np.ones(len(X)), X])
            B, *_ = np.linalg.lstsq(X1, Y, rcond=None)
            E = Y - X1 @ B
            S = np.atleast_2d(np.cov(E.T, bias=True))
            k = B.size
            bic = len(Y) * np.log(np.linalg.det(S)) + k * np.log(len(Y))
            if best is None or bic < best[0]:
                best = (bic, p, B)
        self.models[cams] = None if best is None else (best[1], best[2])
        return self.models[cams]

    def forecast(self, V: np.ndarray, now: int, cams: tuple, target: str) -> np.ndarray:
        """Path of log(target) at now+1..now+15, or NaN if the last minutes are incomplete."""
        m = self.fit(cams)
        idx = [ev.UI[c] for c in cams]
        if m is None:
            return np.full(H_MAX, np.nan)
        p, B = m
        L = np.log(V[now - p:now + 1, idx])
        if L.shape[0] < p + 1 or not np.isfinite(L).all():
            return np.full(H_MAX, np.nan)
        hist = list(np.diff(L, axis=0)[::-1])              # most recent change first
        x = L[-1].copy()
        out = []
        for _ in range(H_MAX):
            d = B[0] + np.concatenate(hist[:p]) @ B[1:]
            x = x + d
            out.append(x[cams.index(target)])
            hist.insert(0, d)
        return np.array(out)


# ---------------------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------------------
class TSAlgorithm:
    """Every forecaster in ALL_FORECASTERS and every smoother in SMOOTHERS at once, one column each.

    predict_forward(views, holes): `views` maps each `now` to the view truncated at `now`.
    predict_static(view, holes):   missing (K1, K2) and hidden (reference) holes, whole view.
    Columns: one per method; forecast holes get the camera's own forecast; hidden-future holes get
    the forecast of the hidden camera's reference source camera (a shape, rescaled later)."""

    def __init__(self, seed: int = 0, forecasters=ALL_FORECASTERS, smoothers=SMOOTHERS):
        self.forecasters = tuple(forecasters)
        self.smoothers = tuple(smoothers)
        self.timing: dict = {}

    def fit(self, train):
        self.train = train
        self.full = list(train.full.values())
        self.allowed_prof = self.full + [r for r in train.released.values() if r.week != train.target_week]
        self.var = GroupVAR(self.full + list(train.released.values())) if "VAR" in self.forecasters else None
        self._prof: dict = {}
        return self

    # --- helpers
    def _t(self, key, dt):
        self.timing[key] = self.timing.get(key, 0.0) + dt

    def profile(self, view):
        if view.day not in self._prof:
            self._prof[view.day] = profile_for_day(self.allowed_prof, view.day, view.weekday)
        return self._prof[view.day]

    def partner(self, view, u):
        vis = [c for c in ev.UNITS if np.isfinite(view.values[:, ev.UI[c]]).any()]
        return ev.fit_hidden_source(self.full, u, vis)[0]

    # --- forward holes
    def paths(self, views: dict, cams_by_now: dict) -> dict:
        """method -> {(now, cam): 15 forecasts in people}."""
        out = {m: {} for m in self.forecasters}
        reqs = [(now, c) for now, cams in cams_by_now.items() for c in cams]
        start = {}
        for now, v in views.items():
            ok = np.flatnonzero(np.isfinite(v.values).any(1))
            start[now] = int(ok[0]) if len(ok) else now
        # classical
        for now, c in reqs:
            V = views[now].values
            j = ev.UI[c]
            y = _context(V, j, now, start[now])
            with np.errstate(divide="ignore"):
                yl = np.log(y)
            if np.isfinite(yl).sum() < 5:
                continue
            for m, kind in (("LL", "llevel"), ("LLT", "lltrend")):
                if m in self.forecasters:
                    t0 = time.time(); out[m][(now, c)] = np.exp(uc_forecast(yl, kind)); self._t(m, time.time() - t0)
            if "ARIMA" in self.forecasters:
                t0 = time.time(); out["ARIMA"][(now, c)] = np.exp(arima_forecast(yl)); self._t("ARIMA", time.time() - t0)
            if "VAR" in self.forecasters:
                t0 = time.time()
                vis = tuple(g for g in GROUP_OF.get(c, (c,)) if np.isfinite(V[now - 5:now + 1, ev.UI[g]]).all())
                cams = vis if c in vis else (c,)
                p = self.var.forecast(V, now, cams, c)
                if not np.isfinite(p).all() and len(cams) > 1:
                    p = self.var.forecast(V, now, (c,), c)
                if np.isfinite(p).all():
                    out["VAR"][(now, c)] = np.exp(p)
                self._t("VAR", time.time() - t0)
        # foundation models, batched per target
        ctx = {(now, c): _context(views[now].values, ev.UI[c], now, start[now]) for now, c in reqs}
        ctx = {k: v for k, v in ctx.items() if np.isfinite(v).sum() >= 5}
        keys = list(ctx)
        for m in ("CB_S", "CB_B", "C2"):
            if m not in self.forecasters or not keys:
                continue
            t0 = time.time()
            pipe = chronos_pipeline(CHRONOS[m])
            import torch
            q, _ = pipe.predict_quantiles([torch.tensor(ctx[k], dtype=torch.float32) for k in keys],
                                          prediction_length=H_MAX, quantile_levels=[0.5])
            for k, qq in zip(keys, q):
                out[m][k] = np.asarray(qq).reshape(-1)[:H_MAX] if np.asarray(qq).ndim <= 2 else np.asarray(qq)[0, :, 0]
            self._t(m, time.time() - t0)
        if "TFM" in self.forecasters and keys:
            t0 = time.time()
            _, qf = timesfm_model().forecast(horizon=H_MAX, inputs=[ctx[k].astype(float) for k in keys])
            for k, qq in zip(keys, np.asarray(qf)):
                out["TFM"][k] = qq[:H_MAX, 5]          # quantile head: [mean, q10, ..., q90]; 5 = median
            self._t("TFM", time.time() - t0)
        if "C2G" in self.forecasters and keys:
            t0 = time.time()
            pipe = chronos_pipeline(CHRONOS["C2"])
            batch, owners = [], []
            for now in views:
                V = views[now].values
                done = set()
                for c in [k[1] for k in keys if k[0] == now]:
                    if c in done:
                        continue
                    grp = [g for g in GROUP_OF.get(c, (c,)) if (now, g) in ctx]
                    done.update(grp)
                    batch.append(np.stack([ctx[(now, g)] for g in grp]) if len(grp) > 1 else ctx[(now, c)])
                    owners.append([(now, g) for g in grp])
            q, _ = pipe.predict_quantiles(batch, prediction_length=H_MAX, quantile_levels=[0.5])
            for own, qq in zip(owners, q):
                qq = np.asarray(qq)                       # (n_variates, H, 1)
                for i, k in enumerate(own):
                    out["C2G"][k] = qq[i, :, 0]
            self._t("C2G", time.time() - t0)
        if "C2P" in self.forecasters and keys:
            t0 = time.time()
            pipe = chronos_pipeline(CHRONOS["C2"])
            batch, owners, plain, plain_keys = [], [], [], []
            for now, c in keys:
                P = self.profile(views[now])[:, ev.UI[c]]
                pc = P[start[now]:now + 1 + H_MAX]
                if np.isfinite(pc).sum() < 10:
                    plain.append(ctx[(now, c)]); plain_keys.append((now, c)); continue
                pc = pd.Series(pc).interpolate(limit_direction="both").values
                n = len(ctx[(now, c)])
                batch.append({"target": ctx[(now, c)], "past_covariates": {"prof": pc[:n]},
                              "future_covariates": {"prof": pc[n:n + H_MAX]}})
                owners.append((now, c))
            if batch:
                q, _ = pipe.predict_quantiles(batch, prediction_length=H_MAX, quantile_levels=[0.5])
                for k, qq in zip(owners, q):
                    out["C2P"][k] = np.asarray(qq)[0, :, 0]
            if plain:                                     # no profile coverage: univariate Chronos-2
                import torch
                q, _ = pipe.predict_quantiles([torch.tensor(x, dtype=torch.float32) for x in plain],
                                              prediction_length=H_MAX, quantile_levels=[0.5])
                for k, qq in zip(plain_keys, q):
                    out["C2P"][k] = np.asarray(qq)[0, :, 0]
            self._t("C2P", time.time() - t0)
        return out

    def predict_forward(self, views: dict, holes: pd.DataFrame) -> pd.DataFrame:
        any_view = next(iter(views.values()))
        hid = holes[holes.kind == "hidden-future"].unit.unique()
        part = {u: self.partner(any_view, u) for u in hid}
        cams_by_now = {}
        for now, g in holes.groupby("now_minute_of_day"):
            now = int(now)
            V = views[now].values
            cams = set(g.unit[g.kind == "forecast"])
            cams |= {part[u] for u in g.unit[g.kind == "hidden-future"].unique()}
            cams_by_now[now] = sorted(c for c in cams if np.isfinite(V[max(0, now - 5):now + 1, ev.UI[c]]).any())
        P = self.paths(views, cams_by_now)
        res = pd.DataFrame(index=holes.index, columns=list(self.forecasters), dtype=float)
        for i, x in holes.iterrows():
            cam = x.unit if x.kind == "forecast" else part[x.unit]
            k = (int(x.now_minute_of_day), cam)
            for m in self.forecasters:
                p = P[m].get(k)
                res.at[i, m] = p[int(x.horizon) - 1] if p is not None else np.nan
        return res

    # --- static holes
    def predict_static(self, view, holes: pd.DataFrame) -> pd.DataFrame:
        res = pd.DataFrame(index=holes.index, columns=list(self.smoothers), dtype=float)
        miss = holes[holes.kind == "missing"]
        for u, g in miss.groupby("unit"):
            col = view.values[:, ev.UI[u]]
            ok = np.flatnonzero(np.isfinite(col))
            if len(ok) < 5:
                continue
            a, b = ok[0], ok[-1]
            with np.errstate(divide="ignore"):
                yl = np.log(col[a:b + 1])
            for m, kind in (("K1", "llevel"), ("K2", "lltrend")):
                if m in self.smoothers:
                    t0 = time.time()
                    s = uc_smooth(yl, kind)
                    res.loc[g.index, m] = np.exp(s[g.minute_of_day.values.astype(int) - a])
                    self._t(m, time.time() - t0)
        return res


# ---------------------------------------------------------------------------------------
# Runner: several prediction columns at once, with the harness's leakage guard
# ---------------------------------------------------------------------------------------
def run_multi(factory, design: str, kinds=ev.KINDS, verbose: bool = True) -> pd.DataFrame:
    """Like ev.evaluate, but the algorithm returns one column per method. Forward holes are
    predicted from views truncated at their `now` (built here, never the full view)."""
    rows = []
    for fi, fold in enumerate(ev.build_folds(design)):
        t0 = time.time()
        algo = factory(0)
        algo.fit(fold.train)
        for t in fold.targets:
            h = t.holes[t.holes.kind.isin(kinds)].copy()
            fwd = h.kind.isin(ev.FORWARD_KINDS)
            parts = []
            if (~fwd).any():
                parts.append(algo.predict_static(t.view, h[~fwd][ev.HOLE_COLUMNS]))
            if fwd.any():
                views = {int(n): t.view.truncated(int(n)) for n in h.now_minute_of_day[fwd].unique()}
                parts.append(algo.predict_forward(views, h[fwd][ev.HOLE_COLUMNS]))
            P = pd.concat(parts).reindex(h.index)
            h = pd.concat([h, P], axis=1)
            h["fold"] = fold.name
            rows.append(h)
        if verbose:
            print(f"  fold {fi} {fold.name}: {time.time() - t0:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True)


def real_multi(factory, kinds=ev.KINDS, view_fn=None) -> pd.DataFrame:
    """The same protocol on the real test (ev.real_fold: all training days + released test rows).
    Returns the 4,457 holes (test.csv order) with one column per method. `view_fn(view, now)`
    replaces the truncated view (scramble audit only)."""
    fold = ev.real_fold()
    algo = factory(0)
    algo.fit(fold.train)
    rows = []
    for t in fold.targets:
        h = t.holes[t.holes.kind.isin(kinds)].copy()
        fwd = h.kind.isin(ev.FORWARD_KINDS)
        parts = []
        if (~fwd).any():
            parts.append(algo.predict_static(t.view, h[~fwd][ev.HOLE_COLUMNS]))
        if fwd.any():
            nows = [int(n) for n in h.now_minute_of_day[fwd].unique()]
            views = {n: (t.view.truncated(n) if view_fn is None else view_fn(t.view, n)) for n in nows}
            parts.append(algo.predict_forward(views, h[fwd][ev.HOLE_COLUMNS]))
        rows.append(pd.concat([h, pd.concat(parts).reindex(h.index)], axis=1))
    _, _, holes = ev.load_data()
    out = pd.concat(rows).set_index("id").reindex(holes.id[holes.kind.isin(kinds)])
    return out.reset_index()
