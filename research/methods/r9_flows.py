"""
Round 9, idea 4: crowd flows instead of cameras, for the hidden kind.
Reasons, variants and predicted directions: reports/round_09_designs.md (written before scoring).

A few latent non-negative flows (k = 3: think "arriving", "leaving", "background") explain all
cameras: X[t, c] ~ sum_f W[t, f] H[f, c]. Each camera sees a fixed share H[., c] of each flow; the
flow sizes W[t, .] change minute by minute. A hidden camera = W[t, .] x its shares, so a camera
ratio such as D/B moves with the mix of flows (e.g. arrivals before a prayer, exits after it).

Channels: cameras A-H (3-minute centred means) + the leaders A, E, F shifted by 4 minutes
(A(t-4), E(t-4), F(t-4)), because B, D and G follow A/E/F by 4-5 minutes at prayer exits (round 9
fact L2). Each channel is divided by its median over the fitted rows.
Fit: masked NMF (multiplicative updates, squared error on the observed cells only), on every
allowed released or fully observed recording of the fold PLUS the target day's released view
(hidden holes may use the whole released table). The hidden camera's column is unobserved on the
target day, so its W comes from the visible cameras and its prediction is W x H.
Deterministic: fixed initialisation seed.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

CAMS = [f"cam_{c}" for c in "ABCDEFGH"]
LAGGED = ("cam_A", "cam_E", "cam_F")
LAG = 4


def channels(V: np.ndarray) -> np.ndarray:
    """1440 x (8 + 3): 3-minute centred means of A-H, then A, E, F at t - LAG."""
    S = pd.DataFrame(V[:, [ev.UI[c] for c in CAMS]]).rolling(3, center=True, min_periods=1).mean().values
    S[~np.isfinite(V[:, [ev.UI[c] for c in CAMS]])] = np.nan     # keep unobserved minutes unobserved
    L = np.full((1440, len(LAGGED)), np.nan)
    for i, c in enumerate(LAGGED):
        L[LAG:, i] = S[:-LAG, CAMS.index(c)]
    return np.hstack([S, L])


def masked_nmf(X: np.ndarray, k: int, iters: int = 500, seed: int = 0, eps: float = 1e-9):
    M = np.isfinite(X)
    X0 = np.where(M, X, 0.0)
    rng = np.random.default_rng(seed)
    n, p = X.shape
    scale = np.sqrt(np.nanmean(X) / k)
    W = np.abs(rng.normal(scale, scale / 2, (n, k))) + eps
    H = np.abs(rng.normal(scale, scale / 2, (k, p))) + eps
    for _ in range(iters):
        WH = W @ H
        H *= (W.T @ (M * X0)) / (W.T @ (M * WH) + eps)
        WH = W @ H
        W *= ((M * X0) @ H.T) / ((M * WH) @ H.T + eps)
    return W, H


class FlowsHidden:
    """Hidden holes only (other kinds: the reference)."""

    def __init__(self, seed: int = 0, k: int = 3, lagged: bool = True):
        self.seed, self.k, self.lagged = seed, k, lagged

    def fit(self, train):
        self.recs = list(train.full.values()) + list(train.released.values())
        return self

    def predict(self, rec, holes):
        pred = holes["reference"].to_numpy(float).copy()
        hid = holes.kind == "hidden"
        if not hid.any():
            return pred
        blocks, names = [], []
        for r in self.recs + [rec]:
            C = channels(r.values)
            keep = np.isfinite(C).any(1)
            blocks.append(C[keep])
            names.append((r.name, np.flatnonzero(keep)))
        X = np.vstack(blocks)
        if not self.lagged:
            X = X[:, :len(CAMS)]
        med = np.maximum(np.nan_to_num(np.nanmedian(X, 0), nan=1.0), 0.5)
        Xn = X / med
        W, H = masked_nmf(Xn, self.k, seed=self.seed)
        n_t = len(names[-1][1])
        Wt = W[-n_t:]
        rows = names[-1][1]
        P = (Wt @ H) * med                                    # target day, every channel
        full = np.full((1440, P.shape[1]), np.nan)
        full[rows] = P
        for i in np.flatnonzero(hid.values):
            u, t = holes.unit.iloc[i], int(holes.minute_of_day.iloc[i])
            v = full[t, CAMS.index(u)]
            if np.isfinite(v):
                pred[i] = max(float(v), 0.0)
        self.last = dict(H=H, med=med)
        return pred
