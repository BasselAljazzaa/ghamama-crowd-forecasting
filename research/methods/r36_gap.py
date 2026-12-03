"""
Round 36, candidate 2: a learned gap model for the forecast under (a). Target log(y / v2), L1, weight v2 (people scale),
LightGBM, leave-one-day-out over the J days. Features per hole (inputs <= now, the timestamp, and the per-recording
fitted curve's parameters): horizon h; distance from now to the next released block (nxt); v2's move log(v2 / last);
log(S / v2) and log(L / v2) (shaped and plain bridge vs v2); the right end vs the left end (log); camera; weekday.
    python methods/r36_gap.py   -> reports/figures/round36_gap.txt, cache/r36/j_gap.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

FEATS = ["h", "nxt", "mv", "dS", "dL", "ends", "ucode", "fri", "frac"]
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=80, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=4, seed=36)


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def feats(F):
    X = pd.DataFrame(index=F.index)
    X["h"] = F.horizon.astype(float)
    X["nxt"] = F.nxt.astype(float)
    X["mv"] = lg(F.v2) - lg(F.reference)
    X["dS"] = lg(F.S) - lg(F.v2)
    X["dL"] = lg(F.L) - lg(F.v2)
    X["ends"] = lg(F.L) - lg(F.reference)      # where the plain bridge sits vs the last value at this minute
    X["ucode"] = F.unit.map({u: i for i, u in enumerate(ev.UNITS)}).astype(float)
    X["fri"] = F.weekday.astype(str).str.startswith("Fri").astype(float)
    X["frac"] = X.h / X.nxt
    return X


def fit(X, y, w, rounds=400):
    import lightgbm as lgb
    return lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), rounds)


def main():
    F = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_forecast.pkl"))
    F = F[F.S.notna()].copy()
    X = feats(F)
    y = lg(F.y) - lg(F.v2)
    w = np.clip(F.v2.values, 2, None)
    F["gap"] = np.nan
    for d in sorted(F.day.unique()):
        tr, te = (F.day != d).values, (F.day == d).values
        m = fit(X[tr], y[tr], w[tr])
        F.loc[te, "gap"] = F.v2[te] * np.exp(m.predict(X[te]))
    full = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_forecast.pkl"))
    full = full.merge(F[["id", "fold", "gap"]], on=["id", "fold"], how="left")
    full["gap"] = full.gap.fillna(full.v2)
    def ratio(g, c): return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())
    L = ["# Round 36 candidate 2: learned gap model (leave-one-day-out on J). Forecast ratio per day (rows without a later block keep v2)"]
    for d, g in full.groupby("day"):
        L.append(f"   {d}: v2 {ratio(g, 'v2'):.3f} | v2 + shaped bridge {ratio(g, 'blend'):.3f} | gap model {ratio(g, 'gap'):.3f}"
                 f" | 50/50 gap & blend {ratio(g.assign(m=np.exp(0.5 * lg(g.gap) + 0.5 * lg(g.blend))), 'm'):.3f}")
    full.to_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_gap.pkl"))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round36_gap.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
