"""
Round 8: shared scoring helpers (ratios, phase weights for the fixed forecast bench FB, weighted
paired bootstrap over `now` cycles, the clear-harm rule).

The bootstrap follows ev._boot_draws: the unit is a `now` cycle of a base day (jitter copies and
test-week replicates of one cycle move together); cycles are resampled within each base day. Hole
weights (FB) multiply both the method's and the reference's absolute errors.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

NBOOT = 2000
PHASE_BINS = [-2, 0, 15, 30, 45, 60, 90, 400]


def after_adhan(day, now):
    """Minutes from the last day-prayer adhan at `now` (-1 before Dhuhr), as round 7's F1."""
    p = ev.prayer_times(day)
    after = [now - p[k] for k in ev.DAY_PRAYERS if now - p[k] >= 0]
    return min(after) if after else -1.0


def phase_bin(df: pd.DataFrame) -> pd.Series:
    key = df.day + "|" + df.now_minute_of_day.astype(int).astype(str)
    m = {k: after_adhan(k.split("|")[0], int(k.split("|")[1])) for k in key.unique()}
    return pd.cut(key.map(m), PHASE_BINS, right=True).astype(str)


def real_phase_shares() -> dict:
    """layout -> bin -> share of the real test's forecast holes (cameras A-H)."""
    _, _, holes = ev.load_data()
    f = holes[(holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)].copy()
    f["layout"] = f.recording.map({v: k for k, v in ev.LAYOUTS.items()})
    f["bin"] = phase_bin(f)
    return {lay: g.bin.value_counts(normalize=True).to_dict() for lay, g in f.groupby("layout")}


def fb_weights(df: pd.DataFrame) -> np.ndarray:
    """Post-stratification weights: share_real(bin) / share_bench(bin), per layout."""
    real = real_phase_shares()
    b = phase_bin(df)
    w = np.zeros(len(df))
    for lay in ("Fri", "Sat"):
        m = (df.layout == lay).values
        sh = b[m].value_counts(normalize=True)
        w[m] = [real[lay].get(x, 0.0) / sh[x] for x in b[m]]
    return w


def ratio(df, col, w=None):
    w = np.ones(len(df)) if w is None else np.asarray(w)
    return float(np.sum(w * np.abs(df.y - df[col])) / np.sum(w * np.abs(df.y - df.ref_score)))


def boot(df: pd.DataFrame, cols, w=None, n=NBOOT, seed=0) -> dict:
    """col -> array of n bootstrap ratios (single kind and layout in df)."""
    rng = np.random.default_rng(seed)
    w = np.ones(len(df)) if w is None else np.asarray(w, float)
    base = df.recording.str.replace(r"[+-]\d+$", "", regex=True).str.replace(r"#[SF]\+\d+$", "", regex=True).values
    rank = df.groupby("recording").cycle.rank(method="dense").astype(int).values
    key, uniq = pd.factorize(pd.Series(base) + "|" + pd.Series(rank).astype(str))
    base_of_key = np.array([u.split("|")[0] for u in uniq])
    R = np.bincount(key, w * np.abs(df.y - df.ref_score).values, len(uniq))
    P = {c: np.bincount(key, w * np.abs(df.y - df[c]).values, len(uniq)) for c in cols}
    groups = [np.flatnonzero(base_of_key == b) for b in np.unique(base_of_key)]
    W = np.zeros((n, len(uniq)))
    for i in range(n):
        for ks in groups:
            np.add.at(W[i], rng.choice(ks, len(ks)), 1)
    r = W @ R
    return {c: (W @ P[c]) / r for c in cols}


def paired(df, a, b, w=None, n=NBOOT, seed=0):
    """(ratio a, diff a - b, std of diff, P(a better)) on df (one kind, one layout)."""
    D = boot(df, [a, b], w, n, seed)
    d = D[a] - D[b]
    return ratio(df, a, w), ratio(df, a, w) - ratio(df, b, w), float(d.std()), float((d < 0).mean())


def harm(p) -> bool:
    """Clear harm: P(better) < 0.20 or worse by more than 2 std."""
    _, d, s, pb = p
    return pb < 0.20 or d > 2 * s


def fmt(p):
    r, d, s, pb = p
    return f"{r:6.3f} ({d:+.3f} ± {s:.3f}, P={pb:.2f})"
