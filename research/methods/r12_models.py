"""
Round 12: forecast refits on v2's own training examples (oracles of step 2, and the LightGBM-based ideas of
step 3). Reasons and predicted directions: reports/round_12_designs.md (written before scoring).

One v2 fit per fold (identical examples, profiles and seeds as v2; only the forecast model is fitted) gives:
  v2        v2 itself (0.8 model + 0.2 last value); must equal the cached v2 bench runs
  O-*       ORACLES (bench only, never in a file): v2's LightGBM refitted with one extra block of TRUE
            information about the 15 minutes after `now`, computed from the target's truth. Training rows
            get the same columns from their own truth. See ORACLES below.
  extra models of step 3 (registered in IDEAS; each = extra causal columns and/or a training subset)

Oracle columns (Y = the truth grid of the recording, j = camera, b = v2's base = 5-minute mean at `now`):
  o_lev        log(mean Y[now+1..now+15, j] / b)                 the true level of the next 15 minutes
  o_end        log(mean Y[now+13..now+15, j] / b)                the true level at now+15
  o_dir        sign of o_end with a +-5% dead band                the true direction (up / flat / down)
  o_turn_h/_s  minute (1..14) and sign of an interior extreme of the 3-min smoothed path that exceeds both
               ends by 5% (0 / 0 if none)                         the true minute when the trend turns
  o_on, o_pkt  onset and peak minute of the coming / current exit surge of camera j, relative to `now`
               (surge = peak of the 5-min smoothed series within [E-5, E+40] of the expected prayer end E;
               onset = first minute after the preceding trough at 20% of the rise)   the true exit time
  o_pk         log(peak value / b)                               the true peak size of the surge
  o_grp        mean over the OTHER big cameras (A, E, F minus j) of log(mean next 15 min / 5-min mean at now)
                                                                 the true movement of the leaders

Only rows <= now of the target's released view feed v2's features (the harness truncation); the oracle columns
read the truth after `now` by design and are therefore never used outside the bench.
"""
from __future__ import annotations

import contextlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from baselines import V2Algorithm  # noqa: E402
from methods import r8_forecast as R8F  # noqa: E402

BLEND = 0.8
AEF = (ev.UI["cam_A"], ev.UI["cam_E"], ev.UI["cam_F"])
ORACLES = {
    "O-lev": ["o_lev"],
    "O-end": ["o_end"],
    "O-dir": ["o_dir"],
    "O-turn": ["o_turn_h", "o_turn_s"],
    "O-time": ["o_on", "o_pkt"],
    "O-size": ["o_pk"],
    "O-surge": ["o_on", "o_pkt", "o_pk"],
    "O-grp": ["o_grp"],
}
OCOLS = sorted({c for v in ORACLES.values() for c in v})
TRAIN_ONLY = ["y_sm3", "gid"]


# ---------------------------------------------------------------------------------------------
# Oracle columns from a truth grid
# ---------------------------------------------------------------------------------------------
def _smooth(y, k):
    s = pd.Series(y).rolling(k, center=True, min_periods=max(1, k // 2)).mean().values
    return s


_SURGE: dict = {}


def surges(Y, day, wd, j, key):
    """[(E, onset, peak_t, peak_value)] for each day prayer of camera j on this truth grid."""
    k = (key, j)
    if k in _SURGE:
        return _SURGE[k]
    s = _smooth(Y[:, j], 5)
    P = ev.prayer_times(day)
    out = []
    for p in ev.DAY_PRAYERS:
        e = R8F.EXP_END["jumuah" if (p == "dhuhr" and wd == "Fri") else p]
        E = int(round(P[p] + e))
        a, b = max(E - 5, 0), min(E + 40, 1439)
        seg = s[a:b + 1]
        if not np.isfinite(seg).sum() >= 20:
            continue
        tp = a + int(np.nanargmax(seg))
        a0 = max(E - 20, 0)
        pre = s[a0:tp + 1]
        if not np.isfinite(pre).any():
            continue
        t0 = a0 + int(np.nanargmin(pre))
        lo, hi = s[t0], s[tp]
        thr = lo + 0.2 * (hi - lo)
        on = next((t for t in range(t0, tp + 1) if np.isfinite(s[t]) and s[t] >= thr), tp)
        out.append((E, on, tp, hi))
    _SURGE[k] = out
    return out


def oracle_cols(Y, day, wd, X: pd.DataFrame, base, key) -> pd.DataFrame:
    """Oracle columns for rows with columns u, now, h; base = v2's base per row."""
    out = pd.DataFrame(np.nan, index=X.index, columns=OCOLS)
    base = np.asarray(base, float)
    pos = {i: p for p, i in enumerate(X.index)}
    s3 = {}
    with np.errstate(all="ignore"):
        for (now, u), g in X.groupby(["now", "u"], sort=False):
            now, u = int(now), int(u)
            b = base[pos[g.index[0]]]
            y = Y[:, u]
            fut = y[now + 1:now + 16]
            r = {}
            r["o_lev"] = np.log(np.nanmean(fut) / b) if np.isfinite(fut).any() else np.nan
            end = y[now + 13:now + 16]
            r["o_end"] = np.log(np.nanmean(end) / b) if np.isfinite(end).any() else np.nan
            r["o_dir"] = np.nan if not np.isfinite(r["o_end"]) else float(np.sign(r["o_end"]) * (abs(r["o_end"]) > 0.05))
            if u not in s3:
                s3[u] = _smooth(y, 3)
            p = s3[u][now:now + 16].copy()
            p[0] = b
            r["o_turn_h"], r["o_turn_s"] = 0.0, 0.0
            if len(p) == 16 and np.isfinite(p).sum() >= 12 and np.isfinite(p[[0, 15]]).all():
                inner = p[1:15]
                if np.nanmax(inner) > max(p[0], p[15]) * 1.05:
                    r["o_turn_h"], r["o_turn_s"] = float(1 + np.nanargmax(inner)), 1.0
                elif np.nanmin(inner) < min(p[0], p[15]) * 0.95:
                    r["o_turn_h"], r["o_turn_s"] = float(1 + np.nanargmin(inner)), -1.0
            else:
                r["o_turn_h"], r["o_turn_s"] = np.nan, np.nan
            sv = [x for x in surges(Y, day, wd, u, key) if x[0] - 35 <= now <= x[0] + 40]
            if sv:
                E, on, tp, hi = min(sv, key=lambda x: abs(x[0] - now))
                r["o_on"], r["o_pkt"], r["o_pk"] = on - now, tp - now, np.log(hi / b)
            gl = []
            for c in AEF:
                if c == u:
                    continue
                f = Y[now + 1:now + 16, c]
                m5 = Y[max(now - 4, 0):now + 1, c]
                if np.isfinite(f).any() and np.isfinite(m5).any():
                    gl.append(np.log(np.nanmean(f) / np.nanmean(m5)))
            r["o_grp"] = float(np.mean(gl)) if gl else np.nan
            for c, v in r.items():
                out.loc[g.index, c] = v
    return out


# ---------------------------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------------------------
@contextlib.contextmanager
def patched_build(build, extra_fn=None):
    """build.fc_examples also returns the oracle columns (from the example's truth) and any extra causal
    columns (extra_fn(m, X) -> DataFrame, from the masked view only)."""
    f0 = build.fc_examples
    counter = [0]

    def fc_examples(m, truth, nows, hid, prof):
        X = f0(m, truth, nows, hid, prof)
        if X is None or not len(X):
            return X
        O = oracle_cols(truth, m.day, m.wd, X, X.base.values, key=("train", m.name, id(truth)))
        X = pd.concat([X, O], axis=1)
        # training-only columns (from the example's truth): smoothed target (ST) and group id (LVM)
        counter[0] += 1
        t = X.t.values.astype(int)
        u = X.u.values.astype(int)
        with np.errstate(all="ignore"):
            nb = np.stack([truth[np.clip(t + k, 0, 1439), u] for k in (-1, 0, 1)])
            X["y_sm3"] = np.nanmean(nb, axis=0)
        X["gid"] = counter[0] * 100000 + X.now.values.astype(int) * 16 + u
        if extra_fn is not None:
            E = extra_fn(m, X)
            X = pd.concat([X, E], axis=1)
        return X

    build.fc_examples = fc_examples
    try:
        yield
    finally:
        build.fc_examples = f0


def _fit_f_only(s):
    feats, fit = s._models.feats, s._models.fit
    F = s.b["F"]
    s.fF = feats(F)
    s.mF = fit(F[s.fF], np.log(F.y / F.base), F.base.clip(2), s.r["F"])


class R12Algo(V2Algorithm):
    """v2's forecast + extra models. extras: name -> dict(cols=[...], train=fn(F)->bool mask or None)."""

    EXTRA_COLS: list = []          # extra causal columns produced by extra_fn
    extra_fn = None

    def __init__(self, seed=0, oracles=True, extras=None):
        super().__init__(seed)
        self.oracles = oracles
        self.extras = extras or {}

    def fit(self, train):
        t0 = time.time()
        _SURGE.clear()
        lib, build, models = self.v1["lib"], self.v1["build"], self.v1["models"]
        n0 = len(models.DROP)
        models.DROP.extend(OCOLS + TRAIN_ONLY + list(self.EXTRA_COLS))
        fit0 = models.Stack.fit
        models.Stack._models = models
        models.Stack.fit = _fit_f_only
        try:
            with patched_build(build, type(self).extra_fn):
                super().fit(train)
        finally:
            del models.DROP[n0:]
            models.Stack.fit = fit0
        st = self.stack
        assert not set(st.fF) & set(OCOLS + TRAIN_ONLY + list(self.EXTRA_COLS))
        self.fit_extra(train)
        F = st.b["F"]
        seeds = (1 + 2 * self.seed, 2 + 2 * self.seed)
        yF, wF = np.log(F.y / F.base), F.base.clip(2)
        self.m = {}
        if self.oracles:
            for name, cols in ORACLES.items():
                self.m[name] = (cols, models.fit(F[st.fF + cols], yF, wF, self.ROUNDS["F"], seeds=seeds), None)
        for name, spec in self.extras.items():
            cols = spec.get("cols", [])
            keep = spec["train"](F) if spec.get("train") else np.ones(len(F), bool)
            self.m[name] = (cols, models.fit(F[st.fF + cols][keep], yF[keep], wF[keep], self.ROUNDS["F"], seeds=seeds,
                                             params=spec.get("params")), spec)
        self.n_f = len(F)
        self.fit_seconds = time.time() - t0
        return self

    def fit_extra(self, train):
        """Hook for subclasses (models with their own targets)."""

    def predict_forecast(self, view, holes: pd.DataFrame, truth=None, key=None) -> pd.DataFrame:
        """Raw model columns for the forecast holes of one truncated view (one `now`)."""
        lib, models = self.v1["lib"], self.v1["models"]
        st = self.stack
        m = self._rec(view)
        h = holes.copy()
        h["j"] = h.unit.map(ev.UI)
        out = pd.DataFrame(index=h.index, dtype=float)
        groups = list(h.groupby(["now_minute_of_day", "j"], sort=False))
        items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in groups]
        X, base = lib.forecast_X(m, items, st.prof)
        order = pd.concat([g for _, g in groups]).index
        X.index = order
        if type(self).extra_fn is not None:
            X = pd.concat([X, type(self).extra_fn(m, X)], axis=1)
        if self.oracles and truth is not None:
            X = pd.concat([X, oracle_cols(truth, view.day, view.weekday, X, base, key=key)], axis=1)
        out.loc[order, "b"] = self._baseline(m, h.loc[order])
        out.loc[order, "base"] = base
        out.loc[order, "v2_raw"] = base * np.exp(models.pred(st.mF, X[st.fF]))
        for name, (cols, ms, spec) in self.m.items():
            if name.startswith("O-") and truth is None:
                continue
            out.loc[order, name + "_raw"] = base * np.exp(models.pred(ms, X[st.fF + cols]))
        for c in OCOLS + list(self.EXTRA_COLS):
            if c in X:
                out.loc[order, "x_" + c] = X[c].to_numpy()
        return out


EXIT_WIN = (-30, 40)
FXC = ["x_end_now", "x_end_t"]


def fx_cols(m, X):
    """Minutes of `now` and of the target minute from the expected end of the current prayer (table
    midpoints, R8F.EXP_END); causal: day, weekday and the two minutes only."""
    fri = m.wd == "Fri"
    cache = {}

    def xe(t):
        t = float(t)
        if t not in cache:
            cache[t] = R8F.x_end(m.day, fri, t)
        return cache[t]
    return pd.DataFrame({"x_end_now": [xe(n) for n in X.now], "x_end_t": [xe(t) for t in X.t]}, index=X.index)


class R12Idea(R12Algo):
    """Step 3 LightGBM candidates on v2's examples: ST (smoothed target), PP (post-prayer model), LVM (level
    model). reports/round_12_designs.md, section 4."""

    EXTRA_COLS = FXC
    extra_fn = staticmethod(fx_cols)

    def __init__(self, seed=0):
        super().__init__(seed, oracles=False)

    def fit_extra(self, train):
        models = self.v1["models"]
        st = self.stack
        F = st.b["F"]
        seeds = (1 + 2 * self.seed, 2 + 2 * self.seed)
        w = F.base.clip(2)
        ok = np.isfinite(F.y_sm3) & (F.y_sm3 > 0)
        self.m_st = models.fit(F[st.fF][ok], np.log(F.y_sm3[ok] / F.base[ok]), w[ok], self.ROUNDS["F"], seeds=seeds)
        keep = (F.x_end_now >= EXIT_WIN[0]) & (F.x_end_now <= EXIT_WIN[1])
        self.n_pp = int(keep.sum())
        self.m_pp = models.fit(F[st.fF + FXC][keep], np.log(F.y / F.base)[keep], w[keep], self.ROUNDS["F"], seeds=seeds)
        g = F.groupby("gid")
        cnt = g.y.transform("size")
        lev = np.log(g.y.transform("mean") / F.base)
        sel = (F.h == 8) & (cnt >= 12)
        self.n_lvm = int(sel.sum())
        self.m_lvm = models.fit(F[st.fF][sel], lev[sel], w[sel], self.ROUNDS["F"], seeds=seeds)

    def predict_forecast(self, view, holes, truth=None, key=None):
        lib, models = self.v1["lib"], self.v1["models"]
        st = self.stack
        out = super().predict_forecast(view, holes, truth=None, key=key)
        m = self._rec(view)
        h = holes.copy()
        h["j"] = h.unit.map(ev.UI)
        groups = list(h.groupby(["now_minute_of_day", "j"], sort=False))
        items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in groups]
        X, base = lib.forecast_X(m, items, st.prof)
        order = pd.concat([g for _, g in groups]).index
        X.index = order
        X = pd.concat([X, fx_cols(m, X)], axis=1)
        out.loc[order, "ST_raw"] = base * np.exp(models.pred(self.m_st, X[st.fF]))
        pp = base * np.exp(models.pred(self.m_pp, X[st.fF + FXC]))
        win = ((X.x_end_now >= EXIT_WIN[0]) & (X.x_end_now <= EXIT_WIN[1])).to_numpy()
        out.loc[order, "PP_raw"] = np.where(win, pp, out.loc[order, "v2_raw"].to_numpy())
        out.loc[order, "pp_win"] = win.astype(float)
        # LVM: the full 15-minute v2 path per group and the level model's row at h = 8
        items15 = [(int(n), int(j), list(range(1, 16))) for (n, j), _ in groups]
        X15, b15 = lib.forecast_X(m, items15, st.prof)
        p15 = b15 * np.exp(models.pred(st.mF, X15[st.fF]))
        L_v2 = np.log(p15.reshape(-1, 15).mean(1) / b15.reshape(-1, 15)[:, 0])
        X8 = X15[X15.h == 8]
        L_hat = models.pred(self.m_lvm, X8[st.fF])
        adj = dict(zip([(n, j) for (n, j), _ in groups], np.exp(0.5 * (L_hat - L_v2))))
        fac = np.concatenate([np.full(len(g), adj[(n, j)]) for (n, j), g in groups])
        out.loc[order, "LVM_raw"] = out.loc[order, "v2_raw"].to_numpy() * fac
        out.loc[order, "lvm_dL"] = np.log(fac) * 2
        return out


class R12Seed(R12Algo):
    """v2 alone with another seed (SEED3)."""

    def __init__(self, seed=0, use_seed=1):
        super().__init__(use_seed, oracles=False)


def finish(df: pd.DataFrame) -> pd.DataFrame:
    """Blended columns (v2's 0.8 / 0.2 blend with the last value, clipped at 0)."""
    df = df.copy()
    for c in [c for c in df.columns if c.endswith("_raw")]:
        name = c[:-4]
        df[name] = np.clip(BLEND * df[c] + (1 - BLEND) * df.b, 0, None)
        bad = ~np.isfinite(df[name])
        df.loc[bad, name] = df.reference[bad]
    return df


# ---------------------------------------------------------------------------------------------
# Benches (forecast holes only)
# ---------------------------------------------------------------------------------------------
def folds_of(design: str):
    from methods import r11_fm as R11
    if design == "dense":
        return [R11.dense_fold()]
    if design == "real":
        return [ev.real_fold()]
    fs = ev.build_folds(design)
    return [f for f in fs if any((t.holes.kind == "forecast").any() for t in f.targets)]


ALGO = R12Algo
ALGO_KW: dict = {}


def run_one(args):
    design, fi, view_mode, algo_name = args
    cls, kw = REGISTRY[algo_name]
    fold = folds_of(design)[fi]
    algo = cls(0, **kw)
    algo.fit(fold.train)
    rows = []
    rng = np.random.default_rng(0)
    for t in fold.targets:
        h = t.holes[t.holes.kind == "forecast"].copy()
        if not len(h):
            continue
        parts = []
        truth = t.truth.values if t.truth is not None else None
        for now, g in h.groupby("now_minute_of_day"):
            if view_mode == "truncated":
                v = t.view.truncated(int(now))
            elif view_mode == "full":
                v = t.view
            else:
                vv = t.view.values.copy()
                tail = vv[int(now) + 1:]
                tail *= rng.uniform(0.2, 5, tail.shape)
                tail[rng.random(tail.shape) < 0.1] = np.nan
                vv[int(now) + 1:] = tail
                v = ev.Recording(t.view.name, t.view.day, t.view.weekday, vv)
            parts.append(algo.predict_forecast(v, g[ev.HOLE_COLUMNS], truth=truth if view_mode == "truncated" else None,
                                               key=("bench", t.view.name)))
        P = pd.concat(parts).reindex(h.index)
        h = pd.concat([h, P], axis=1)
        h["fold"] = fold.name
        if "layout" not in h:
            h["layout"] = t.layout
        rows.append(h)
    out = pd.concat(rows, ignore_index=True)
    out.attrs["info"] = dict(fold=fold.name, fit_s=algo.fit_seconds, n_f=algo.n_f)
    return out


REGISTRY = {"oracle": (R12Algo, dict(oracles=True)), "idea": (R12Idea, {}),
            "seed1": (R12Seed, dict(use_seed=1)), "seed2": (R12Seed, dict(use_seed=2))}


def run(design: str, algo_name="oracle", workers: int = 12, view_mode: str = "truncated") -> pd.DataFrame:
    n = len(folds_of(design))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_one, [(design, i, view_mode, algo_name) for i in range(n)]))
    info = [r.attrs["info"] for r in res]
    df = finish(pd.concat(res, ignore_index=True))
    df.attrs["info"] = info
    print(design, algo_name, view_mode, len(df), f"{time.time() - t0:.0f}s", info, flush=True)
    return df


if __name__ == "__main__":
    algo_name = sys.argv[1]
    for d in sys.argv[2:]:
        mode = "truncated"
        if ":" in d:
            d, mode = d.split(":")
        df = run(d, algo_name, view_mode=mode)
        suffix = "" if mode == "truncated" else "__" + mode
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r12_{algo_name}__{d}{suffix}.pkl"))
