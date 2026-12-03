"""
Calibration algorithms for the evaluation harness (see evaluation.py for the interface).

* ReferenceAlgorithm  returns each hole's reference: must score exactly 1.000 on every kind.
* StarterAlgorithm    the organizers' starter notebook, rebuilt line by line: a
                      HistGradientBoosting forecast model, reference values for the other kinds.
* V1Algorithm         our v1 submission (reference/v1, public 0.900), wrapped unchanged. It only
                      sees what the fold allows: fully observed days of the fold (simulated
                      holes, time-of-day profiles, reference scales) and its released views.
* V2Algorithm         our v2 (reference/v2: v1 + prayer-aligned profiles, prayer and
                      reference-camera features, new blend weights), wrapped the same way.
"""
from __future__ import annotations

import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import evaluation as ev

V1_DIR = os.path.join(ev.ROOT, "reference", "v1")
V2_DIR = os.path.join(ev.ROOT, "reference", "v2")
_CODE_MODULES = ("prayer", "lib", "sim", "build", "models")
_CODE: dict = {}


class ReferenceAlgorithm:
    def __init__(self, seed: int = 0):
        pass

    def fit(self, train):
        pass

    def predict(self, rec, holes):
        return holes["reference"].values


# ----------------------------------------------------------------------------------------
# Organizers' starter notebook
# ----------------------------------------------------------------------------------------
def _starter_tables(df):
    """Verbatim from the starter: one minute x unit table per recording."""
    df = df[df["people"].notna()]
    out = {}
    for rec, g in df.groupby("recording"):
        t = g.pivot_table(index="minute_of_day", columns="unit", values="people")
        out[rec] = t.reindex(np.arange(t.index.min(), t.index.max() + 1))
    return out


def _starter_features(t, now, H):
    """Verbatim from the starter."""
    a = t.loc[now - 15:now].to_numpy(float)
    last = np.full(a.shape[1], np.nan)
    for row in a[-6:]:
        last = np.where(np.isfinite(row), row, last)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean15 = np.nanmean(a, 0)
        table = np.nanmean(np.log1p(a[-6:]))
    return pd.DataFrame({"log_last": np.log1p(last), "log_mean15": np.log1p(mean15),
                         "log_table": table, "horizon": float(H)}, index=t.columns)


class StarterAlgorithm:
    """Trains on the fold's fully observed days only (the starter trains on train.csv)."""

    def __init__(self, seed: int = 0):
        self.seed = 0          # the starter fixes random_state=0; HistGB is deterministic here

    def fit(self, train):
        T_train = _starter_tables(pd.concat([r.long() for r in train.full.values()], ignore_index=True))
        X, y = [], []
        for rec, t in T_train.items():
            for now in t.index[20:-5:3]:
                for H in (5, 15, 30):
                    if now + H not in t.index:
                        continue
                    f = _starter_features(t, now, H)
                    target = np.log1p(t.loc[now + H].to_numpy(float)) - f["log_last"].to_numpy()
                    ok = np.isfinite(target)
                    X.append(f[ok]); y.append(target[ok])
        X, y = pd.concat(X), np.concatenate(y)
        self.n_train = len(X)
        self.model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.05,
                                                   random_state=0)
        self.model.fit(X, y, sample_weight=np.maximum(np.expm1(X["log_last"]), 1.0))
        return self

    def predict(self, rec, holes):
        pred = pd.Series(holes["reference"].values, index=holes.index, dtype=float)
        fc = holes[holes["kind"] == "forecast"]
        if len(fc):
            t = _starter_tables(rec.long())[rec.name]
            for (now, H), g in fc.groupby(["now_minute_of_day", "horizon"]):
                f = _starter_features(t, int(now), int(H)).reindex(g["unit"])
                p = np.expm1(f["log_last"].to_numpy() + self.model.predict(f))
                for i, v in zip(g.index, p):
                    if np.isfinite(v):
                        pred[i] = max(0.0, float(v))
        return pred.values


# ----------------------------------------------------------------------------------------
# Our v1 (reference/v1), wrapped
# ----------------------------------------------------------------------------------------
def _import_code(folder: str) -> dict:
    """Import one reference code folder (lib, sim, build, models and, for v2, prayer).
    v1 and v2 use the same module names, so each folder is imported as an isolated set: other
    entries with those names are removed from sys.modules during the import and restored after.
    The imported modules keep references to each other, so the two sets never mix."""
    key = os.path.abspath(folder)
    if key in _CODE:
        return _CODE[key]
    saved = {n: sys.modules.pop(n) for n in _CODE_MODULES if n in sys.modules}
    sys.path.insert(0, key)
    try:
        mods = {n: importlib.import_module(n) for n in _CODE_MODULES
                if os.path.exists(os.path.join(key, n + ".py"))}
    finally:
        sys.path.remove(key)
        for n in _CODE_MODULES:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    for n, m in mods.items():
        assert os.path.dirname(os.path.abspath(m.__file__)) == key, n
    _CODE[key] = mods
    return mods


def _import_v1():
    return _import_code(V1_DIR)


V1_BLEND = dict(forecast=1.0, hidden=.8, missing=.85, **{"hidden-future": .8})   # from make_submission.py
V1_ROUNDS = dict(F=500, HF=150, HD=150, MS=400)


class V1Algorithm:
    """v1 exactly as in make_submission.py, but every learned piece comes from the fold:
    simulated training holes and profiles from the fold's full days, examples from its released
    views, and the blending baseline's hidden scales fitted on the fold's full days (v1's own
    quantile-grid L1 recipe). seed=0 reproduces v1; other seeds change the simulation RNG and the
    two LightGBM seeds."""

    CODE_DIR = V1_DIR
    BLEND = V1_BLEND
    ROUNDS = V1_ROUNDS

    def __init__(self, seed: int = 0, blend: dict | None = None, profile_parity: bool = True):
        self.seed = seed
        self.profile_parity = profile_parity
        self.blend = dict(self.BLEND, **(blend or {}))
        self.v1 = _import_code(self.CODE_DIR)
        self.n_fallback = 0

    def _before_build(self, train):
        """Hook for subclasses (v2 sets its fold-fitted reference sources here)."""

    def _after_build(self):
        """Hook for subclasses."""

    def _rec(self, r):
        return self.v1["lib"].Rec(r.name, r.day, r.weekday, np.array(r.values, float))

    def fit(self, train):
        lib, build, models = self.v1["lib"], self.v1["build"], self.v1["models"]
        days = sorted({r.day for r in train.full.values()})
        assert not ({r.day for r in train.released.values()} & set(days)), "released view on a full day"
        build.TRAIN_DAYS = days          # v1 decides "full" vs "released" by day
        # Profile parity: v1 builds time-of-day profiles from fully observed days. In the real
        # test those cover the whole day (Sep 11/12); inside a fold the full days may not (Sep 4/5
        # have nothing from 14:30 to 19:00). So profiles may also use released rows of weeks
        # other than the target week. In the real fold that set is empty: v1 is unchanged.
        prof_days = list(days)
        if self.profile_parity:
            prof_days += sorted({r.day for r in train.released.values() if r.week != train.target_week})
        lib.TRAIN_DAYS = prof_days
        recs = {n: self._rec(r) for n, r in {**train.full, **train.released}.items()}
        self.full = list(train.full.values())
        self._before_build(train)
        # Guard (round 3): the example builders return None when a released view has no room for
        # a simulated hole (only happens on the short test-week forward views). v1/v2 then crash
        # on None.assign(...). Turning "no examples" into an empty table changes nothing else; the
        # real-test files are still reproduced byte for byte.
        saved = {n: getattr(build, n) for n in ("fc_examples", "miss_examples", "hf_examples", "hid_examples")}
        for n, f in saved.items():
            setattr(build, n, lambda *a, _f=f, **k: (lambda x: pd.DataFrame() if x is None else x)(_f(*a, **k)))
        try:
            b = build.build(recs, None, seed=self.seed)
        finally:
            for n, f in saved.items():
                setattr(build, n, f)
        self._after_build()
        defaults = models.fit.__defaults__
        models.fit.__defaults__ = (defaults[0], (1 + 2 * self.seed, 2 + 2 * self.seed), defaults[2])
        try:
            self.stack = models.Stack(b, self.ROUNDS)
        finally:
            models.fit.__defaults__ = defaults
        self.src = {u: self._ref_source(self.full, u) for u in lib.PLACES}
        return self

    def _source(self, u, V):
        """v1's source for u; if that camera is absent from this view (only on the short Sep 4/5
        recordings, which lack cam_E), v1's recipe restricted to the visible cameras."""
        c = self.src[u]
        if not np.isfinite(V[:, ev.UI[c[0]]]).any():
            vis = [x for x in ev.UNITS if np.isfinite(V[:, ev.UI[x]]).any()]
            c = self._ref_source(self.full, u, vis)
        return c

    def _ref_source(self, full_recs, u, candidates=ev.UNITS):
        """v1 make_submission.ref_source on the fold's full days (quantile-grid L1 scale)."""
        lib = self.v1["lib"]
        V = np.vstack([r.values for r in full_recs])
        y = V[:, ev.UI[u]]
        best = (None, None, 1e18)
        for c in candidates:
            if c in lib.PLACES[u]:
                continue
            x = V[:, ev.UI[c]]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() == 0:
                continue
            ks = np.quantile(y[ok] / x[ok], np.linspace(.02, .98, 193))
            e = [np.abs(y[ok] - k * x[ok]).mean() for k in ks]
            i = int(np.argmin(e))
            if e[i] < best[2]:
                best = (c, ks[i], e[i])
        return best

    def _baseline(self, m, h):
        lib = self.v1["lib"]
        out = []
        V = m.V
        for x in h.itertuples():
            j, t = x.j, x.minute_of_day
            if x.kind == "forecast":
                r = lib.last_val(V, int(x.now_minute_of_day), j)[0]
            elif x.kind == "missing":
                ix = np.where(np.isfinite(V[:, j]))[0]
                r = np.interp(t, ix, V[ix, j])
            elif x.kind == "hidden":
                c, k, _ = self._source(x.unit, V); c = lib.UI[c]
                ix = np.where(np.isfinite(V[:, c]))[0]
                r = k * np.interp(t, ix, V[ix, c])
            else:
                c, k, _ = self._source(x.unit, V); c = lib.UI[c]
                n = int(x.now_minute_of_day)
                r = k * lib.last_val(V[:n + 1], n, c, maxback=120)[0]
            out.append(r)
        return np.array(out)

    def predict(self, rec, holes):
        m = self._rec(rec)
        h = holes.copy()
        h["j"] = h.unit.map(ev.UI)
        p = self.stack.predict(m, h)
        p["b"] = self._baseline(m, p)
        a = p.kind.map(self.blend)
        pred = (a * p.p + (1 - a) * p.b).clip(lower=0)
        bad = ~np.isfinite(pred)
        if bad.any():                      # never happened in v1's real run; counted if it does
            self.n_fallback += int(bad.sum())
            pred[bad] = holes.loc[bad[bad].index, "reference"]
        return pred.values


# ----------------------------------------------------------------------------------------
# Our v2 (reference/v2), wrapped like v1
# ----------------------------------------------------------------------------------------
V2_BLEND = dict(forecast=.8, hidden=.6, missing=.8, **{"hidden-future": .8})   # from v2 make_submission.py
V2_ROUNDS = dict(F=500, HF=150, HD=150, MS=400)


class V2Algorithm(V1Algorithm):
    """v2 exactly as in reference/v2/make_submission.py, with the same fold treatment as v1
    (full days, profile parity, seeds, blending baseline fitted on the fold's full days).

    v2 has two module-level caches that must follow the fold:
    * lib._SRC: v2's hidden reference source + scale, which v2 fits on train.csv. Here it is
      pre-filled with the same recipe (quantile-grid L1) fitted on the fold's full days. On the
      real test the fold's full days ARE train.csv, so v2 is unchanged.
    * lib._DP: prayer-shifted profiles cached by id(profile). It is cleared before and after the
      build so that no entry from an earlier fold (or a freed profile object) can be reused.
    v2 uses no fallback when its source camera is absent from a view (only the short Sep 4/5
    recordings lack cam_E): its reference features are then missing values, which LightGBM
    handles natively."""

    CODE_DIR = V2_DIR
    BLEND = V2_BLEND
    ROUNDS = V2_ROUNDS

    def _before_build(self, train):
        lib = self.v1["lib"]
        lib._DP.clear()
        lib._SRC.clear()
        for u in lib.PLACES:
            c, k, _ = self._ref_source(self.full, u)
            lib._SRC[u] = (lib.UI[c], k)

    def _after_build(self):
        self.v1["lib"]._DP.clear()
