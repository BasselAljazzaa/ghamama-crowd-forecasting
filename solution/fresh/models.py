"""Round 20 fresh model: per-kind predictors (independent of earlier rounds)."""
import numpy as np
import pandas as pd
from core import CAMS, CI, NM, SCORED, WEEKDAY, warp_map


# ---------------------------------------------------------------- profiles
def fill_short(x, maxgap=30):
    x = x.copy()
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    f = np.interp(idx, idx[ok], x[ok])
    # distance to nearest observed
    last = np.where(ok, idx, -10**6)
    last = np.maximum.accumulate(last)
    nxt = np.where(ok, idx, 10**6)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    gap = nxt - last
    f[(gap > maxgap) | (last < 0) | (nxt >= 10**6)] = np.nan
    f[ok] = x[ok]
    return f


def smooth(x, w=5):
    s = pd.Series(x)
    return s.rolling(w, center=True, min_periods=max(1, w // 2)).mean().values


class Profiles:
    """Warped, smoothed per-camera profiles of source days for one target day."""

    def __init__(self, target_day, sources: dict, w=5, maxgap=30, warp=True, extra_shift=0.0):
        self.t = target_day
        self.src = {}
        for d, W in sources.items():
            mp = warp_map(target_day, d) if warp else np.arange(NM, dtype=float)
            mp = mp + extra_shift
            P = np.full((NM, len(CAMS)), np.nan)
            for j in range(len(CAMS)):
                col = W[:, j]
                if np.isnan(col).all():
                    continue
                s = smooth(fill_short(col, maxgap), w)
                ok = ~np.isnan(s)
                if ok.sum() < 10:
                    continue
                v = np.interp(mp, np.arange(NM), np.where(ok, s, 0))
                bad = np.interp(mp, np.arange(NM), (~ok).astype(float)) > 0
                v[bad] = np.nan
                P[:, j] = v
            self.src[d] = P

    other_w = 0.35
    old_w = 0.6

    def weights(self, mode="same"):
        wt = {}
        for d in self.src:
            same = WEEKDAY[d] == WEEKDAY[self.t]
            gap = abs((pd.Timestamp(self.t) - pd.Timestamp(d)).days)
            w = (1.0 if same else Profiles.other_w) * (1.0 if gap <= 7 else Profiles.old_w)
            wt[d] = w
        return wt


# ---------------------------------------------------------------- forecast
def forecast(R, H, prof: Profiles, k=4, alpha=None, pw=None, cap=(0.4, 2.5)):
    """Level x profile-ratio forecast with per-horizon shrink to persistence.
    R: released wide of the target day (only rows <= now are read per hole)."""
    wt = prof.weights() if pw is None else pw
    pred = np.full(len(H), np.nan)
    persist = np.full(len(H), np.nan)
    cache = {}
    for i, r in enumerate(H.itertuples()):
        if r.kind not in ("forecast",):
            continue
        j = CI[r.cam]
        n = int(r.now_m)
        key = (j, n)
        if key not in cache:
            col = R[: n + 1, j]
            idx = np.where(~np.isnan(col))[0]
            if len(idx) == 0:
                cache[key] = None
            else:
                use = idx[-k:]
                use = use[use >= n - 15] if (use >= n - 15).any() else idx[-1:]
                cache[key] = (col[idx[-1]], col[use].mean(), use)
        c = cache[key]
        if c is None:
            continue
        last, lev, use = c
        persist[i] = last
        num, den = 0.0, 0.0
        for d, P in prof.src.items():
            p = P[:, j]
            base = np.nanmean(p[use]) if not np.isnan(p[use]).all() else np.nan
            fut = p[int(r.m)]
            if np.isnan(base) or np.isnan(fut) or base <= 0:
                continue
            ratio = np.clip(fut / base, *cap)
            num += wt[d] * np.log(ratio)
            den += wt[d]
        ratio = np.exp(num / den) if den > 0 else 1.0
        a = 1.0 if alpha is None else alpha[int(r.horizon)]
        pred[i] = lev * (ratio ** a)
    return pred, persist


def combined_profile(prof: Profiles, wt=None):
    """Weighted geometric mean of source profiles, each source rescaled to the
    common level on overlapping minutes (so coverage changes do not jump)."""
    wt = prof.weights() if wt is None else wt
    G = np.full((NM, len(CAMS)), np.nan)
    for j in range(len(CAMS)):
        cols = {d: P[:, j] for d, P in prof.src.items() if not np.isnan(P[:, j]).all()}
        if not cols:
            continue
        # reference = source with most coverage
        ref_d = max(cols, key=lambda d: (~np.isnan(cols[d])).sum())
        ref = cols[ref_d]
        num = np.zeros(NM); den = np.zeros(NM)
        for d, p in cols.items():
            ok = ~np.isnan(p) & ~np.isnan(ref) & (p > 0) & (ref > 0)
            if d != ref_d and ok.sum() < 30:
                continue
            sc = np.exp(np.median(np.log(ref[ok]) - np.log(p[ok]))) if d != ref_d else 1.0
            lp = np.log(np.maximum(p * sc, 0.3))
            g = ~np.isnan(lp)
            num[g] += wt[d] * lp[g]; den[g] += wt[d]
        G[den > 0, j] = np.exp(num[den > 0] / den[den > 0])
    return G


def fc_candidates(R, H, G, k=6, decay=0.6, tau_range=0, cams_for_tau=("A", "E", "F")):
    """Candidate forecasts for forecast-kind rows.  Only R[:now+1] is read.
    Returns dict name -> array."""
    n_rows = len(H)
    out = {nm: np.full(n_rows, np.nan) for nm in ["pers", "ratio1", "ratioK", "tau"]}
    feats = {nm: np.full(n_rows, np.nan) for nm in ["lgP", "slope_y", "slope_p", "lev_noise"]}
    cache = {}
    for i, r in enumerate(H.itertuples()):
        if r.kind != "forecast":
            continue
        j = CI[r.cam]; n = int(r.now_m); m = int(r.m)
        key = (j, n)
        if key not in cache:
            col = R[: n + 1, j]
            idx = np.where(~np.isnan(col))[0]
            idx = idx[idx >= n - 25]
            if len(idx) == 0:
                idx = np.where(~np.isnan(col))[0][-1:]
            cache[key] = idx
        idx = cache[key]
        if len(idx) == 0:
            continue
        col = R[:, j]
        p = G[:, j]
        last = idx[-1]
        out["pers"][i] = col[last]
        if np.isnan(p[m]) or np.isnan(p[last]):
            out["ratio1"][i] = out["ratioK"][i] = out["tau"][i] = col[last]
            continue
        out["ratio1"][i] = col[last] * p[m] / p[last]
        use = idx[-k:]
        w = decay ** (last - use)
        okp = ~np.isnan(p[use]) & (p[use] > 0)
        lr = np.log(np.maximum(col[use][okp], 0.5)) - np.log(p[use][okp])
        lev = np.exp(np.sum(w[okp] * lr) / np.sum(w[okp]))
        out["ratioK"][i] = lev * p[m]
        feats["lgP"][i] = np.log(p[m] / p[last])
        feats["lev_noise"][i] = np.std(lr) if len(lr) > 1 else 0
        out["tau"][i] = out["ratioK"][i]
    return out, feats


def estimate_tau(R, G, n, cams=("A", "E", "F"), win=20, taus=range(-8, 9), lam=0.0):
    """Causal timing offset: shift of the profile that best matches the shape
    of the last `win` released minutes (<= now) of the big cameras."""
    best, bt = None, 0
    cost0 = None
    for t in taus:
        c = 0.0; nn = 0
        for cam in cams:
            j = CI[cam]
            col = R[max(0, n - win): n + 1, j]
            mi = np.arange(max(0, n - win), n + 1)
            ok = ~np.isnan(col)
            if ok.sum() < 6:
                continue
            pi = mi[ok] + t
            if pi.max() >= NM or pi.min() < 0:
                continue
            p = G[pi, j]
            if np.isnan(p).any() or (p <= 0).any():
                continue
            d = np.log(np.maximum(col[ok], 0.5)) - np.log(p)
            c += np.sum((d - d.mean()) ** 2); nn += len(d)
        if nn == 0:
            continue
        c = c / nn + lam * abs(t)
        if best is None or c < best:
            best, bt = c, t
    return bt


def fc_tau(R, H, G, k=1, lam=0.002, win=20, taus=range(-8, 9), cams=("A", "E", "F")):
    pred = np.full(len(H), np.nan)
    tcache = {}
    for i, r in enumerate(H.itertuples()):
        if r.kind != "forecast":
            continue
        j = CI[r.cam]; n = int(r.now_m); m = int(r.m)
        if n not in tcache:
            tcache[n] = estimate_tau(R, G, n, cams, win, taus, lam)
        t = tcache[n]
        col = R[: n + 1, j]
        idx = np.where(~np.isnan(col))[0]
        if len(idx) == 0:
            continue
        last = idx[-1]
        p = G[:, j]
        a, b = min(max(m + t, 0), NM - 1), min(max(last + t, 0), NM - 1)
        if np.isnan(p[a]) or np.isnan(p[b]) or p[b] <= 0:
            pred[i] = col[last]
        else:
            pred[i] = col[last] * p[a] / p[b]
    return pred, tcache


# ---------------------------------------------------------------- hidden
def ref_profile(target_day, sources: dict, w=9, wt_other=0.35):
    """Combined warped profile whose level is that of the most recent
    same-weekday full source (falls back to largest coverage)."""
    P = Profiles(target_day, sources, w=w)
    G = combined_profile(P)
    cov = {d: np.isfinite(P.src[d][:, :8]).sum() for d in sources}
    same = [d for d in sources if WEEKDAY[d] == WEEKDAY[target_day] and cov[d] > 8 * 400]
    same.sort(key=lambda d: (cov[d], d))
    pick = same[-1] if same else max(cov, key=cov.get)
    if True:
        R0 = P.src[pick]
        for j in range(len(CAMS)):
            ok = ~np.isnan(R0[:, j]) & ~np.isnan(G[:, j]) & (G[:, j] > 0) & (R0[:, j] > 0)
            if ok.sum() > 60:
                G[:, j] *= np.exp(np.median(np.log(R0[ok, j]) - np.log(G[ok, j])))
    # hidden-kind use: no holes allowed (warping can step past the ends of a
    # source recording) -> interpolate inside, hold the edge values outside
    for j in range(len(CAMS)):
        col = G[:, j]
        okk = np.isfinite(col)
        if okk.sum() > 10:
            G[:, j] = np.interp(np.arange(NM), np.where(okk)[0], col[okk])
    return G, P


def level_factor(W, Gw, cam, mask=None):
    """exp(median log(W/Gw)) for one cam over observed minutes."""
    j = CI[cam]
    ok = ~np.isnan(W[:, j]) & ~np.isnan(Gw[:, j]) & (Gw[:, j] > 0)
    if mask is not None:
        ok &= mask
    if ok.sum() < 60:
        return np.nan
    return float(np.exp(np.median(np.log(np.maximum(W[ok, j], 0.5)) - np.log(Gw[ok, j]))))


def local_dev(R, G, cams, fac, win=31):
    """Smoothed (two-sided) log deviation of visible cams from profile*factor."""
    out = {}
    for c in cams:
        j = CI[c]
        d = np.log(np.maximum(R[:, j], 0.5)) - np.log(G[:, j] * fac.get(c, 1.0))
        s = pd.Series(d).rolling(win, center=True, min_periods=3).mean().values
        out[c] = s
    return out


def gen_factor(R, G, cams, upto=None, recent=None):
    """Median over cams of each cam's level factor vs profile, using minutes
    <= upto (causal) and optionally only the last `recent` minutes."""
    fs = []
    for c in cams:
        j = CI[c]
        ok = ~np.isnan(R[:, j]) & ~np.isnan(G[:, j]) & (G[:, j] > 0)
        if upto is not None:
            ok[int(upto) + 1:] = False
            if recent is not None:
                ok[: max(0, int(upto) - recent)] = False
        if ok.sum() < 5:
            continue
        fs.append(np.median(np.log(np.maximum(R[ok, j], 0.5)) - np.log(G[ok, j])))
    return float(np.exp(np.median(fs))) if fs else 1.0


def hidden_predict(R, H, G, own=None, beta=None, win=31, w_own=0.5):
    """Hidden-kind rows: profile x level factor x local deviation of visible cams.
    May use the whole released table of the day (R) and other days (via own)."""
    pred = np.full(len(H), np.nan)
    hid = sorted(H[H.kind == "hidden"].cam.unique())
    if not hid:
        return pred
    vis = [c for c in SCORED if c not in hid and np.isfinite(R[:, CI[c]]).sum() > 30]
    gen = gen_factor(R, G, vis)
    fac = {c: level_factor(R, G, c) for c in vis}
    dev = local_dev(R, G, vis, {c: (f if np.isfinite(f) else 1.0) for c, f in fac.items()}, win)
    Dm = np.nanmean(np.vstack([dev[c] for c in vis]), 0)
    Dm = np.nan_to_num(Dm)
    for h in hid:
        j = CI[h]
        fo = gen
        if own is not None and np.isfinite(own.get(h, np.nan)):
            fo = gen * own[h] ** w_own   # own = cam factor / general factor on the paired day
        b = (beta or {}).get(h, 0.0)
        ix = np.where((H.kind.values == "hidden") & (H.cam.values == h))[0]
        mm = H.m.values[ix].astype(int)
        pred[ix] = G[mm, j] * fo * np.exp(b * Dm[mm])
    return pred


def hidden_future_predict(R, H, G, own=None, beta=None, recent=25, w_rec=0.5, w_own=0.5, alpha=1.0):
    """Hidden-future rows: only R[:now+1] is read for each row."""
    pred = np.full(len(H), np.nan)
    hid = sorted(H[H.kind == "hidden-future"].cam.unique())
    vis = [c for c in SCORED if c not in hid]
    cache = {}
    for i, r in enumerate(H.itertuples()):
        if r.kind != "hidden-future":
            continue
        n = int(r.now_m)
        if n not in cache:
            Rn = R[: n + 1]
            vv = [c for c in vis if np.isfinite(Rn[:, CI[c]]).sum() >= 5]
            g_all = gen_factor(R, G, vv, upto=n)
            g_rec = gen_factor(R, G, vv, upto=n, recent=recent)
            cache[n] = np.exp(w_rec * np.log(g_rec) + (1 - w_rec) * np.log(g_all))
        f = cache[n]
        h = r.cam
        if own is not None and np.isfinite(own.get(h, np.nan)):
            f = f * own[h] ** w_own
        j = CI[h]
        p = G[int(r.m), j]
        # shrink the profile shape toward its value at now
        p0 = G[n, j]
        if np.isfinite(p0) and p0 > 0 and np.isfinite(p):
            p = p0 * (p / p0) ** alpha
        pred[i] = p * f
    return pred


PREV = {"2026-09-11": "2026-09-04", "2026-09-12": "2026-09-05", "2026-09-18": "2026-09-11", "2026-09-19": "2026-09-12"}
PAIR = {"2026-09-11": "2026-09-12", "2026-09-12": "2026-09-11", "2026-09-18": "2026-09-19", "2026-09-19": "2026-09-18"}


def relative_cam_factor(v, cams, days_avail: dict, causal: bool):
    """rho_h = (h's level on the paired day of the same week vs its previous
    week) / (general level of the cams visible on both).  For causal use
    (hidden-future) the paired day must be earlier than v."""
    o = {}
    pdy = PAIR.get(v)
    if pdy is None or pdy not in days_avail or PREV.get(pdy) not in days_avail:
        return o
    if causal and pdy > v:
        return o
    Gp, _ = ref_profile(pdy, {PREV[pdy]: days_avail[PREV[pdy]]})
    W = days_avail[pdy]
    vis = [c for c in SCORED if c not in cams and np.isfinite(W[:, CI[c]]).sum() > 60]
    gp = gen_factor(W, Gp, vis)
    for h in cams:
        f = level_factor(W, Gp, h)
        if np.isfinite(f):
            o[h] = f / gp
    return o


# ---------------------------------------------------------------- missing
def gaps_of(H):
    """Contiguous missing runs per cam: list of (cam, a, b) inclusive."""
    out = []
    g = H[H.kind == "missing"].sort_values(["cam", "m"])
    for c, x in g.groupby("cam"):
        ms = x.m.values.astype(int)
        st = ms[0]
        for p, q in zip(ms[:-1], ms[1:]):
            if q != p + 1:
                out.append((c, st, p)); st = q
        out.append((c, st, ms[-1]))
    return out


def donor_pred(R, c, k, a, b, e=3, max_nan=0.5):
    """Ratio-to-donor prediction for gap a..b of cam c using donor k."""
    jc, jk = CI[c], CI[k]
    yc, yk = R[:, jc], R[:, jk].copy()
    seg = yk[a:b + 1]
    if np.isnan(seg).mean() > max_nan:
        return None
    if np.isnan(seg).any():
        # fill the donor's own short dropouts by interpolation
        yk = fill_short(yk, 30)
        if np.isnan(yk[a:b + 1]).any():
            return None
    L = [m for m in range(a - 1, max(-1, a - 15), -1) if np.isfinite(yc[m]) and np.isfinite(yk[m])][:e]
    Rr = [m for m in range(b + 1, min(NM, b + 15)) if np.isfinite(yc[m]) and np.isfinite(yk[m])][:e]
    if not L and not Rr:
        return None
    lr = lambda ms: np.mean(np.log(np.maximum(yc[ms], 0.5)) - np.log(np.maximum(yk[ms], 0.5)))
    t = np.arange(a, b + 1)
    if L and Rr:
        xl, xr = np.mean(L), np.mean(Rr)
        r = np.interp(t, [xl, xr], [lr(L), lr(Rr)])
    else:
        r = np.full(len(t), lr(L or Rr))
    return np.maximum(yk[a:b + 1], 0.5) * np.exp(r)


def lin_pred(R, c, a, b):
    y = R[:, CI[c]]
    lo = [m for m in range(a - 1, -1, -1) if np.isfinite(y[m])][:1]
    hi = [m for m in range(b + 1, NM) if np.isfinite(y[m])][:1]
    t = np.arange(a, b + 1)
    if lo and hi:
        return np.interp(t, [lo[0], hi[0]], [y[lo[0]], y[hi[0]]])
    return np.full(len(t), y[lo[0]] if lo else y[hi[0]])


def profile_interp(R, G, c, a, b, e=3):
    j = CI[c]; y = R[:, j]; p = G[:, j]
    L = [m for m in range(a - 1, max(-1, a - 15), -1) if np.isfinite(y[m]) and np.isfinite(p[m])][:e]
    Rr = [m for m in range(b + 1, min(NM, b + 15)) if np.isfinite(y[m]) and np.isfinite(p[m])][:e]
    if not L or not Rr or np.isnan(p[a:b + 1]).any():
        return None
    lr = lambda ms: np.mean(np.log(np.maximum(y[ms], 0.5)) - np.log(p[ms]))
    t = np.arange(a, b + 1)
    r = np.interp(t, [np.mean(L), np.mean(Rr)], [lr(L), lr(Rr)])
    return p[a:b + 1] * np.exp(r)


MISS_CANDS = ["lin", "prof"] + [f"d{c}" for c in SCORED]


def missing_candidates(R, H, G, e=3):
    """Candidate matrix (rows of H x MISS_CANDS) for missing-kind rows.
    Unavailable candidates fall back to linear interpolation."""
    X = np.full((len(H), len(MISS_CANDS)), np.nan)
    pos = {(c, m): i for i, (c, m, k) in enumerate(zip(H.cam.values, H.m.values.astype(int), H.kind.values)) if k == "missing"}
    for c, a, b in gaps_of(H):
        ii = [pos[(c, m)] for m in range(a, b + 1)]
        lin = lin_pred(R, c, a, b)
        X[ii, 0] = lin
        p = profile_interp(R, G, c, a, b, e)
        X[ii, 1] = np.nan if p is None else p
        for q, k in enumerate(SCORED):
            if k == c:
                continue
            d = donor_pred(R, c, k, a, b, e)
            X[ii, 2 + q] = np.nan if d is None else d
    return X


def missing_predict(X, cams, weights: dict):
    pred = np.full(len(cams), np.nan)
    for c, w in weights.items():
        ix = np.where(cams == c)[0]
        for i in ix:
            x = X[i]
            ok = np.isfinite(x)
            ww = np.where(ok, w, 0.0)
            if ww.sum() < 0.05:
                pred[i] = x[0]
            else:
                pred[i] = np.nansum(ww * np.nan_to_num(x)) / ww.sum()
    return pred
