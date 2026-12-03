"""
Round 7, Task A5 and Task B: v2's own training examples and features, with the learner swapped,
the prayer information removed, or one model per camera group.

Per fold, v2 is built exactly as in baselines.V2Algorithm (same simulated holes, same profiles,
same seeds). Its forecast examples (b["F"], features stack.fF) and missing examples (b["MS"],
features stack.fM) are then reused to fit:

  forecast  A5-LGB    v2's LightGBM itself (the shared model)            -> column "v2"
            A5-HGB    scikit-learn HistGradientBoosting, absolute-error loss
            A5-ET     ExtraTrees (300 trees, min leaf 20)
            A5-RIDGE  ridge regression (median imputation + missing flags, standardised)
            A5-KNN    50 nearest neighbours (same preprocessing)
            A5-MLP    neural network (64, 32), early stopping (same preprocessing)
            A5-NOPRAY LightGBM without the prayer-time and prayer-aligned profile features
            B-AEF     LightGBM trained only on A/E/F examples, used for A/E/F; shared model elsewhere
            B-ALL     one LightGBM per group {A,E,F}, {B,D,G}, {C,H}; shared model for I-M
  missing   MB-AEF, MB-ALL   the same two per-group variants for v2's missing model

Every learner predicts v2's target, log(truth / 5-minute mean) (missing: log(truth / its base)),
with v2's weights where the learner accepts weights, and the final prediction is v2's blend:
0.8 x model + 0.2 x reference (last value for forecast, interpolation for missing), clipped at 0.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from baselines import V2Algorithm  # noqa: E402

PRAYER_FEATURES = ("d_dhuhr", "d_asr", "d_maghrib", "d_isha", "ps_chg", "pa_chg", "ps_now", "pa_now",
                   "gp_chg", "gs_chg", "pa_t", "lev", "lev20", "lev_all", "lev20_all", "lev_gap")
GROUP_IDX = {"AEF": (0, 4, 5), "BDG": (1, 3, 6), "CH": (2, 7)}
FC_VARIANTS = ("A5-HGB", "A5-ET", "A5-RIDGE", "A5-KNN", "A5-MLP", "A5-NOPRAY", "B-AEF", "B-ALL")
MS_VARIANTS = ("MB-AEF", "MB-ALL")
BLEND = 0.8


def _pre():
    return [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler()]


class SkModel:
    """A scikit-learn learner on a fixed feature list; predicts the log ratio."""

    def __init__(self, est, feats, weighted=True):
        self.est, self.feats, self.weighted = est, list(feats), weighted

    def fit(self, X, y, w):
        Xf = X[self.feats].to_numpy(float)
        Xf = np.where(np.isfinite(Xf), Xf, np.nan)
        if self.weighted:
            last = self.est.steps[-1][0] if hasattr(self.est, "steps") else None
            kw = {f"{last}__sample_weight": w} if last else {"sample_weight": w}
            self.est.fit(Xf, y, **kw)
        else:
            self.est.fit(Xf, y)
        return self

    def predict(self, X):
        Xf = X[self.feats].to_numpy(float)
        return self.est.predict(np.where(np.isfinite(Xf), Xf, np.nan))


class LgbModel:
    """v2's LightGBM recipe (models.fit / models.pred) on a feature list and a row subset."""

    def __init__(self, models_mod, feats, rounds, seeds):
        self.m, self.feats, self.rounds, self.seeds = models_mod, list(feats), rounds, seeds

    def fit(self, X, y, w):
        self.ms = self.m.fit(X[self.feats], y, w, self.rounds, seeds=self.seeds)
        return self

    def predict(self, X):
        return self.m.pred(self.ms, X[self.feats])


class GroupModel:
    """One model per camera group (rows by the feature 'u'); `fallback` elsewhere."""

    def __init__(self, by_group: dict, fallback):
        self.by_group, self.fallback = by_group, fallback

    def predict(self, X):
        out = self.fallback.predict(X)
        for idx, mdl in self.by_group.values():
            sel = X["u"].isin(idx).values
            if sel.any():
                out[sel] = mdl.predict(X[sel])
        return out


class V2Variants(V2Algorithm):
    def __init__(self, seed: int = 0, fc_variants=FC_VARIANTS, ms_variants=MS_VARIANTS):
        super().__init__(seed)
        self.fc_variants, self.ms_variants = tuple(fc_variants), tuple(ms_variants)
        self.timing: dict = {}

    def fit(self, train):
        t0 = time.time()
        super().fit(train)
        self.timing["v2"] = time.time() - t0
        models = self.v1["models"]
        seeds = (1 + 2 * self.seed, 2 + 2 * self.seed)
        b, st = self.stack.b, self.stack
        F = b["F"]
        X, y, w = F[st.fF], np.log(F.y / F.base).values, F.base.clip(2).values
        self.fc: dict = {}
        builders = {
            "A5-HGB": lambda: SkModel(HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=0.03,
                                                                    max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=5,
                                                                    random_state=self.seed), st.fF),
            "A5-ET": lambda: SkModel(make_pipeline(*_pre(), ExtraTreesRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.6,
                                                                                 n_jobs=8, random_state=self.seed)), st.fF),
            "A5-RIDGE": lambda: SkModel(make_pipeline(*_pre(), Ridge(alpha=1.0)), st.fF),
            "A5-KNN": lambda: SkModel(make_pipeline(*_pre(), KNeighborsRegressor(n_neighbors=50)), st.fF, weighted=False),
            "A5-MLP": lambda: SkModel(make_pipeline(*_pre(), MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200,
                                                                           random_state=self.seed)), st.fF, weighted=False),
            "A5-NOPRAY": lambda: LgbModel(models, [c for c in st.fF if c not in PRAYER_FEATURES], self.ROUNDS["F"], seeds),
        }
        for name in self.fc_variants:
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if name in builders:
                    self.fc[name] = builders[name]().fit(X, y, w)
                elif name in ("B-AEF", "B-ALL"):
                    groups = ("AEF",) if name == "B-AEF" else tuple(GROUP_IDX)
                    shared = _Shared(models, st.mF, st.fF)
                    by = {}
                    for gname in groups:
                        sel = F.u.isin(GROUP_IDX[gname]).values
                        by[gname] = (GROUP_IDX[gname], LgbModel(models, st.fF, self.ROUNDS["F"], seeds).fit(X[sel], y[sel], w[sel]))
                    self.fc[name] = GroupModel(by, shared)
            self.timing[name] = time.time() - t0
        M = b["MS"]
        XM, yM, wM = M[st.fM], np.log(M.y / M.base).values, M.base.clip(2).values
        self.ms: dict = {}
        for name in self.ms_variants:
            t0 = time.time()
            groups = ("AEF",) if name == "MB-AEF" else tuple(GROUP_IDX)
            by = {}
            for gname in groups:
                sel = M.u.isin(GROUP_IDX[gname]).values
                by[gname] = (GROUP_IDX[gname], LgbModel(models, st.fM, self.ROUNDS["MS"], seeds).fit(XM[sel], yM[sel], wM[sel]))
            self.ms[name] = GroupModel(by, _Shared(models, st.mM, st.fM))
            self.timing[name] = time.time() - t0
        return self

    # --- predictions -------------------------------------------------------------------
    def _forecast_variants(self, view, holes):
        lib = self.v1["lib"]
        m = self._rec(view)
        f = holes.copy()
        f["j"] = f.unit.map(ev.UI)
        groups = list(f.groupby(["now_minute_of_day", "j"], sort=False))
        items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in groups]
        X, base = lib.forecast_X(m, items, self.stack.prof)
        order = pd.concat([g for _, g in groups]).index
        ref = pd.Series(self._baseline(m, f.loc[order]), index=order)
        out = pd.DataFrame(index=f.index, columns=list(self.fc), dtype=float)
        for name, mdl in self.fc.items():
            p = base * np.exp(mdl.predict(X))
            out.loc[order, name] = np.clip(BLEND * p + (1 - BLEND) * ref.values, 0, None)
        return out

    def _missing_variants(self, view, holes):
        lib = self.v1["lib"]
        m = self._rec(view)
        f = holes.copy()
        f["j"] = f.unit.map(ev.UI)
        X, base, itp = lib.missing_X(m, list(zip(f.minute_of_day.values, f.j.values)), self.stack.prof)
        ref = self._baseline(m, f)
        out = pd.DataFrame(index=f.index, columns=list(self.ms), dtype=float)
        for name, mdl in self.ms.items():
            p = base * np.exp(mdl.predict(X))
            out[name] = np.clip(BLEND * p + (1 - BLEND) * ref, 0, None)
        return out

    def predict_static(self, view, holes):
        res = pd.DataFrame({"v2": self.predict(view, holes)}, index=holes.index)
        miss = holes[holes.kind == "missing"]
        if len(miss) and self.ms:
            res = res.join(self._missing_variants(view, miss))
        return res

    def predict_forward(self, views, holes):
        parts = []
        for now, g in holes.groupby("now_minute_of_day"):
            v = views[int(now)]
            r = pd.DataFrame({"v2": self.predict(v, g)}, index=g.index)
            fc = g[g.kind == "forecast"]
            if len(fc) and self.fc:
                r = r.join(self._forecast_variants(v, fc))
            parts.append(r)
        return pd.concat(parts)


class _Shared:
    """v2's already-fitted shared model, as a predictor of the log ratio."""

    def __init__(self, models_mod, ms, feats):
        self.m, self.ms, self.feats = models_mod, ms, feats

    def predict(self, X):
        return self.m.pred(self.ms, X[self.feats])
