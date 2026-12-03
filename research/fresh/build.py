"""Round 20 fresh model: rebuild fresh/pred_fresh.csv from data/ only.

    python fresh/build.py          # build + causality audit
Reads: data/train.csv, data/test.csv only (ids in test.csv order; sample_submission.csv is not read).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import *          # noqa
from models import *        # noqa
from lad import lad_simplex

# ---------------------------------------------------------------- settings
FC_W = np.array([0.03, 0.24, 0.19, 0.54])        # pers, ratio1, ratio3, tau
HID_BETA = {"B": 0.3, "G": 0.3, "D": 0.0}
W_OWN = 0.5
LIN_ONLY_MISSING = {"B", "C", "D"}               # donors did not beat linear out of sample


def sources_for(v, days_avail):
    """Other days a hole on day v may use for profiles: all train days, plus
    an earlier test day (Friday's released rows for Saturday)."""
    s = {d: days_avail[d] for d in TRAIN_DAYS}
    if v == "2026-09-19":
        s["2026-09-18"] = days_avail["2026-09-18"]
    return s


def fit_missing_weights(days, seed=1, n=80, exclude=()):
    rng = np.random.default_rng(seed)
    Hs, Xs = [], []
    for v in TRAIN_DAYS:
        if v in exclude or v not in days:
            continue
        W = days[v]
        hid = HIDDEN[WEEKDAY[v]]
        G, _ = ref_profile(v, {d: days[d] for d in TRAIN_DAYS if d != v and d in days})
        vis = [c for c in SCORED if c not in hid]
        R = W.copy(); rows = []
        for c in vis:
            col = W[:, CI[c]]; used = []
            for _ in range(n):
                L = int(rng.integers(5, 21)); a = int(rng.integers(5, NM - L - 5)); b = a + L - 1
                if np.isnan(col[a - 3:b + 4]).any() or any(abs(a - u) < 45 for u in used):
                    continue
                used.append(a)
                rows += [(c, m, "missing", np.nan, col[m]) for m in range(a, b + 1)]
                R[a:b + 1, CI[c]] = np.nan
        H = pd.DataFrame(rows, columns=["cam", "m", "kind", "now_m", "y"])
        Hs.append(H); Xs.append(missing_candidates(R, H, G))
    H = pd.concat(Hs); X = np.vstack(Xs)
    Wt = {}
    for c in SCORED:
        if c in LIN_ONLY_MISSING:
            w = np.zeros(len(MISS_CANDS)); w[0] = 1; Wt[c] = w; continue
        ix = np.where(H.cam.values == c)[0]
        if len(ix) < 30:
            continue
        Xc = X[ix].copy()
        for q in range(Xc.shape[1]):
            Xc[:, q] = np.where(np.isnan(Xc[:, q]), Xc[:, 0], Xc[:, q])
        Wt[c] = lad_simplex(Xc, H.y.values[ix])
    return Wt


def predict_day(v, days_avail, H, miss_w, src=None, R=None):
    """Predictions for the holes H of test day v.  days_avail: wide arrays of
    released rows of every day (the audit passes scrambled copies)."""
    R = days_avail[v] if R is None else R
    src = sources_for(v, days_avail) if src is None else src
    pred = np.full(len(H), np.nan)
    kind = H.kind.values
    # forecast
    P = Profiles(v, src, w=9)
    G = combined_profile(P)
    fc, _ = fc_candidates(R, H, G, k=3, decay=0.6)
    tau, _ = fc_tau(R, H, G, lam=0.002, win=12)
    X = np.column_stack([fc["pers"], fc["ratio1"], fc["ratioK"], tau])
    for q in range(1, 4):
        X[:, q] = np.where(np.isnan(X[:, q]), X[:, 0], X[:, q])
    f = X @ FC_W
    isf = kind == "forecast"
    pred[isf] = f[isf]
    # hidden + hidden-future
    Gh, _ = ref_profile(v, src)
    hid = HIDDEN[WEEKDAY[v]]
    rho_all = relative_cam_factor(v, hid, days_avail, causal=False)
    rho_causal = relative_cam_factor(v, hid, days_avail, causal=True)
    ph = hidden_predict(R, H, Gh, own=rho_all, beta=HID_BETA, w_own=W_OWN)
    phf = hidden_future_predict(R, H, Gh, own=rho_causal, w_own=W_OWN)
    pred[kind == "hidden"] = ph[kind == "hidden"]
    pred[kind == "hidden-future"] = phf[kind == "hidden-future"]
    # missing
    Xm = missing_candidates(R, H, Gh)
    pm = missing_predict(Xm, H.cam.values, miss_w)
    ism = kind == "missing"
    pred[ism] = np.where(np.isnan(pm[ism]), Xm[ism, 0], pm[ism])
    # unscored cams / anything left: persistence or interpolation
    left = np.isnan(pred)
    if left.any():
        for i in np.where(left)[0]:
            r = H.iloc[i]
            col = R[:, CI[r.cam]]
            if r.kind in ("forecast", "hidden-future"):
                pred[i] = last_before(R, CI[r.cam], r.now_m)
            else:
                ok = np.where(np.isfinite(col))[0]
                pred[i] = np.interp(r.m, ok, col[ok]) if len(ok) else np.nan
    left = np.isnan(pred)
    pred[left] = np.nanmedian(R[:, :8])
    return np.maximum(pred, 0.0)


def build(audit=True):
    days, tr, te = load()
    miss_w = fit_missing_weights(days)
    out = []
    per_day = {}
    for v in TEST_DAYS:
        H = test_layout(te, v)
        H["pred"] = predict_day(v, days, H, miss_w)
        per_day[v] = H
        out.append(H[["id", "pred"]])
    sub = pd.concat(out)
    ids = te.loc[te.id.notna(), ["id"]].reset_index(drop=True)   # test.csv order; sample file never read
    sub = ids.merge(sub, on="id", how="left").rename(columns={"pred": "people"})
    assert sub.people.notna().all() and len(sub) == len(ids)
    sub["people"] = sub.people.round(3)
    p = HERE / "pred_fresh.csv"
    sub.to_csv(p, index=False, lineterminator="\n")
    print("wrote", p.relative_to(ROOT), len(sub))
    if audit:
        causality_audit(days, te, miss_w, per_day)
    return sub, per_day


def causality_audit(days, te, miss_w, per_day, seed=7):
    """Scramble every row after `now` (rest of that day and every later day) in
    the inputs of each forecast / hidden-future hole; its prediction must not change."""
    rng = np.random.default_rng(seed)
    worst = 0.0; n_holes = 0
    for v in TEST_DAYS:
        H = per_day[v]
        for n in sorted(H.now_m.dropna().unique()):
            n = int(n)
            sc = {d: W.copy() for d, W in days.items()}
            W = sc[v]
            fut = W[n + 1:]
            W[n + 1:] = np.where(np.isfinite(fut), rng.uniform(0, 2000, fut.shape), np.nan)
            for d in TEST_DAYS:
                if d > v:
                    X = sc[d]
                    sc[d] = np.where(np.isfinite(X), rng.uniform(0, 2000, X.shape), np.nan)
            p2 = predict_day(v, sc, H, miss_w)
            sel = (H.now_m.values == n) & H.kind.isin(["forecast", "hidden-future"]).values
            d = np.abs(p2[sel] - H.pred.values[sel]).max()
            worst = max(worst, d); n_holes += sel.sum()
    print(f"causality audit: {n_holes} forecast/hidden-future holes, max change {worst:.3g}")
    assert worst < 1e-9, "causality audit FAILED"
    print("causality audit PASSED")


if __name__ == "__main__":
    build(audit="--no-audit" not in sys.argv)
