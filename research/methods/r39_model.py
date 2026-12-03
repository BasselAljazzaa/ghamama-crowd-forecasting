"""
Round 39, task 4: forecast from the flow (strict (b)), fitted on J, judged on T / TL / TW.
pred = v2 * exp(g[group, hb] * S_d(group)) on rows whose target minute is in the AFTER phase (adhan+10..+60, Jumu'ah +75);
v2 unchanged elsewhere. S_d = the A/E/F crowd move dU(now + min(0, h - d), now - d) (methods/r39_flow.py):
  groups and delays d: AEF (A, E, F: own crowd momentum, d = DAEF), DH (D, H: d = 4), BG (B, G: d = 5), C (d = 1).
  hb = horizon bucket 1-3 / 4-6 / 7-10 / 11-15. g on the grid 0, 0.1, ..., 3 minimising the summed |error| on the training
  rows (coordinate search per cell; cells are independent because each row belongs to one cell).
Scores: ratio = sum |pred - y| / sum |ref_score - y| (board recipe), per day; change vs v2's ratio. Cycle = (view, now).
    python methods/r39_model.py   -> reports/figures/round39_model.txt, cache/r39/model.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_flow as FL  # noqa: E402

GRID = np.round(np.arange(0, 3.0001, 0.1), 2)
GROUP = {"cam_A": "AEF", "cam_E": "AEF", "cam_F": "AEF", "cam_D": "DH", "cam_H": "DH", "cam_B": "BG", "cam_G": "BG",
         "cam_C": "C"}
HB = lambda h: "1-3" if h <= 3 else ("4-6" if h <= 6 else ("7-10" if h <= 10 else "11-15"))  # noqa: E731
OUT = os.path.join(ev.CACHE_DIR, "r39")
FIG = os.path.join(ev.ROOT, "reports", "figures")


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def prep(M, delays):
    M = M.copy()
    M["grp"] = M.unit.map(GROUP)
    M["hb"] = M.h.map(HB)
    d = M.grp.map(delays).astype(int).values
    Smat = M[[f"S{k}" for k in FL.DS]].values
    M["S"] = Smat[np.arange(len(M)), d - 1]
    M["S"] = M.S.fillna(0.0)
    M["day"] = M.day.astype(str)
    M["cyc"] = M.view.astype(str) + "@" + M.now.astype(str)
    return M


def fit(M, groups=("AEF", "DH", "BG", "C")):
    g = {}
    A = M[(M.phase == "after") & M.grp.isin(groups)]
    for key, q in A.groupby(["grp", "hb"]):
        v, s, y = q.v2.values, q.S.values, q.y.values
        e = [np.abs(v * np.exp(x * s) - y).sum() for x in GRID]
        g[key] = float(GRID[int(np.argmin(e))])
    return g


def apply(M, g):
    gg = np.array([g.get((a, b), 0.0) for a, b in zip(M.grp, M.hb)])
    gg = np.where(M.phase.values == "after", gg, 0.0)
    return M.v2.values * np.exp(gg * M.S.values)


def ratio(q, col):
    den = (q.ref_score - q.y).abs().sum()
    return float((q[col] - q.y).abs().sum() / den) if den > 0 else np.nan


def table_by(M, by, col="pred"):
    rows = []
    for k, q in M.groupby(by):
        r0, r1 = ratio(q, "v2"), ratio(q, col)
        rows.append(dict(key=k, n=len(q), v2=r0, new=r1, delta=r1 - r0))
    return pd.DataFrame(rows)


def cycle_share(M, col="pred"):
    e = M.assign(e0=(M.v2 - M.y).abs(), e1=(M[col] - M.y).abs()).groupby("cyc")[["e0", "e1"]].sum()
    ch = e[(e.e0 - e.e1).abs() > 1e-9]
    return len(ch), float((ch.e1 < ch.e0).mean()) if len(ch) else np.nan


def resample(M, col="pred", n=2000, seed=0):
    """80% range of the ratio change from resampling cycles (within each day)."""
    rng = np.random.default_rng(seed)
    e = M.assign(e0=(M.v2 - M.y).abs(), e1=(M[col] - M.y).abs(), er=(M.ref_score - M.y).abs()).groupby("cyc")[["e0", "e1", "er"]].sum()
    X = e.values
    k = rng.integers(0, len(X), (n, len(X)))
    S = X[k].sum(1)
    d = (S[:, 1] - S[:, 0]) / S[:, 2]
    return float(np.percentile(d, 10)), float(np.percentile(d, 90)), float((d > 0).mean())
