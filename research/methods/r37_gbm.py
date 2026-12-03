"""
Round 37, tasks 3.1 + 3.2 (one model) and 3.4 (proxy): a learned endpoint model for the forecast window under (a).
Synthetic windows are cut from the full train.csv days at EVERY minute k (camera u, horizon h):
  inputs (<= k): last = mean log over k-2..k; slope = (last - mean log over k-9..k-7) / 7; the profile change P(t) - P(k)
                 (prayer-aligned log profile of u from OTHER days); minutes of the target t from each adhan (clipped +-120);
                 camera; weekday; horizon
  fitted endpoint (a): end = log median of u over k+D+lo .. k+D+hi (the next block's minutes 3-8 for the real geometry,
                 D = 31, lo = 2, hi = 7); end_slope = its own slope; end - last; P(end) - P(k)
  target: log y(t) - last;  LightGBM L1, weight exp(last) (people scale).
Geometries: REAL (D 31, minutes 3-8, h 1..15) and PROXY (endpoint k+15..k+17, h 1..7; inside real released blocks).
Evaluation: J leave-one-day-out (model trained on the other full days; features from the J view: last from rows <= now,
endpoint from the view's next released block); blend with v2 per horizon learned leave-one-day-out.
Proxy: trained on the other days, scored inside released blocks of (i) the train days, (ii) Fri 18 and Sat 19.
    python methods/r37_gbm.py   -> reports/figures/round37_gbm.txt, cache/r37/j_gbm.pkl
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r36_bridge as B  # noqa: E402

PRAY = ("dhuhr", "asr", "maghrib", "isha")
UNITS8 = ev.SCORED_UNITS
PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8, seed=37)
FEATS = ["h", "slope", "dP", "end_rel", "end_slope", "dPend", "ucode", "fri"] + [f"t_{p}" for p in PRAY]
_PROF = {}


def prof(day, wd, u, sources_key, sources):
    k = (day, u, sources_key)
    if k not in _PROF:
        _PROF[k] = B.profile(day, wd, u, sources)
    return _PROF[k]


def logv(x):
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(x) & (x > 0), np.log(np.clip(x, 0.5, None)), np.nan)


def feats_at(V, day, wd, u, P, k, hs, D, lo, hi):
    """feature rows for camera u at now = k (V: values with NaN where not released). None if inputs missing."""
    x = logv(V[:, ev.UI[u]])
    if k - 9 < 0 or k + D + hi >= 1440:
        return None
    last = np.nanmean(x[k - 2:k + 1])
    old = np.nanmean(x[k - 9:k - 6])
    e = x[k + D + lo:k + D + hi + 1]
    if not np.isfinite(last) or np.isfinite(e).sum() < 2:
        return None
    end = float(np.nanmedian(e))
    tt = np.arange(len(e))
    ok = np.isfinite(e)
    es = float(np.polyfit(tt[ok], e[ok], 1)[0]) if ok.sum() >= 3 else 0.0
    pa = ev.prayer_times(day)
    ts = k + np.asarray(hs)
    rows = pd.DataFrame({"h": np.asarray(hs, float), "t": ts})
    rows["last"] = last
    rows["slope"] = (last - old) / 7 if np.isfinite(old) else 0.0
    Pk = P[k] if np.isfinite(P[k]) else np.nan
    rows["dP"] = P[ts] - Pk
    rows["end_rel"] = end - last
    rows["end_slope"] = es
    emid = k + D + (lo + hi) // 2
    rows["dPend"] = P[emid] - Pk
    rows["ucode"] = float(ev.UI[u])
    rows["fri"] = float(wd.startswith("Fri"))
    for p in PRAY:
        rows[f"t_{p}"] = np.clip(ts - pa[p], -120, 120)
    return rows


def synth(recs, sources_all, D, lo, hi, H, step=1):
    out = []
    for r in recs:
        V = r.values
        src = [s for s in sources_all if s.day != r.day]
        for u in UNITS8:
            if np.isfinite(V[:, ev.UI[u]]).sum() < 100:
                continue
            P = prof(r.day, r.weekday, u, "x" + r.day, src)
            x = logv(V[:, ev.UI[u]])
            for k in range(10, 1440 - D - hi - 1, step):
                if not np.isfinite(x[k]):
                    continue
                f = feats_at(V, r.day, r.weekday, u, P, k, range(1, H + 1), D, lo, hi)
                if f is None:
                    continue
                f["y"] = x[f.t.values.astype(int)] - f["last"]
                f["day"] = r.day
                out.append(f[np.isfinite(f.y)])
    return pd.concat(out, ignore_index=True)


def fit(T):
    import lightgbm as lgb
    T = T.dropna(subset=["y"])
    return lgb.train(PARAMS, lgb.Dataset(T[FEATS], T.y, weight=np.exp(T["last"]).clip(2)), 400)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def main():
    full, rel, holes = ev.load_data()
    recs = list(full.values())
    sources_all = recs + list(rel.values())
    L = ["# Round 37: learned endpoint model (tasks 3.1 + 3.2) and the proxy (task 3.4)"]
    # ---------------- J, real geometry
    S = synth(recs, sources_all, 31, 2, 7, 15, step=2)
    L.append(f"synthetic windows (real geometry, every 2nd minute): {len(S)} rows from {S.day.nunique()} days")
    F = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_forecast.pkl"))
    folds = ev.build_folds("both_weeks_jit")
    F["gbm"] = np.nan
    for i, f in enumerate(folds):
        for t in f.targets:
            q = F[(F.target == t.view.name) & (F.fold == f.name)]
            if not len(q):
                continue
            day = t.view.day
            mdl = _MODELS.get(day)
            if mdl is None:
                mdl = _MODELS[day] = fit(S[S.day != day])
            src = [s for s in list(f.train.full.values()) + list(f.train.released.values()) if s.name != t.view.name]
            V = t.view.values
            for (u, now), g in q.groupby(["unit", "now_minute_of_day"]):
                P = prof(day, t.view.weekday, u, "J" + t.view.name, src)
                fr = feats_at(V, day, t.view.weekday, u, P, int(now), g.horizon.astype(int).values, 31, 2, 7)
                if fr is None:
                    continue
                F.loc[g.index, "gbm"] = np.exp(fr["last"].values + mdl.predict(fr[FEATS]))
    F["gbm_f"] = F.gbm.fillna(F.v2)
    # blend with v2 per horizon, learned leave-one-day-out
    F["gblend"] = np.nan
    for d in F.day.unique():
        tr = F[(F.day != d) & F.gbm.notna()]
        w = B.learn_w(tr, "gbm")
        te = F.day == d
        F.loc[te, "gblend"] = B.apply_w(F[te], w, "gbm")
    P_all = {d: ev.prayer_times(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in F.day.unique()}
    F["prayer"] = [any(n - 10 < P_all[d][p] < n + 31 for p in PRAY) for d, n in zip(F.day, F.now_minute_of_day)]
    L.append("\n## J leave-one-day-out, forecast ratio (all rows | prayer cycles | other cycles)")
    for d, g in F.groupby("day"):
        s = f"   {d}:"
        for c in ("v2", "blend", "gbm_f", "gblend"):
            s += f" {c} {ratio(g, c):.3f} ({ratio(g[g.prayer], c):.3f} | {ratio(g[~g.prayer], c):.3f})"
        cyc = g.groupby(["fold", "now_minute_of_day"]).apply(lambda q: ratio(q, "gblend") - ratio(q, "v2"), include_groups=False)
        s += f" | cycles improved (gblend) {(cyc < 0).mean():.0%}"
        L.append(s)
    # 10-cycle resampling of the Friday change (gblend vs v2)
    rng = np.random.default_rng(37)
    for d in ("20260904", "20260911"):
        g = F[F.day == d]
        keys = list(g.groupby(["fold", "now_minute_of_day"]).groups.values())
        bs = []
        for _ in range(2000):
            pick = rng.choice(len(keys), 10)
            q = g.loc[np.concatenate([keys[i] for i in pick])]
            bs.append(ratio(q, "gblend") - ratio(q, "v2"))
        bs = np.array(bs)
        L.append(f"   {d}: 10-cycle resampling of gblend - v2: mean {bs.mean():+.3f}, 80% [{np.quantile(bs, .1):+.3f}, {np.quantile(bs, .9):+.3f}], P(worse) {(bs > 0).mean():.0%}")
    F.to_pickle(os.path.join(ev.CACHE_DIR, "r37", "j_gbm.pkl"))
    # ---------------- proxy: scaled geometry inside released blocks
    L.append("\n## proxy (now = k, forecast k+1..k+7, endpoint k+15..k+17, inside released blocks): ratio vs the last value")
    Sp = synth(recs, sources_all, 15, 0, 2, 7, step=1)
    def proxy_rows(rec, src, blocks):
        out = []
        V = rec.values
        for s0, e0 in blocks:
            for k in range(s0 + 9, e0 - 17 + 1):
                for u in UNITS8:
                    P = prof(rec.day, rec.weekday, u, "p" + rec.name, src)
                    fr = feats_at(V, rec.day, rec.weekday, u, P, k, range(1, 8), 15, 0, 2)
                    if fr is None:
                        continue
                    x = logv(V[:, ev.UI[u]])
                    fr["y"] = np.exp(x[fr.t.values.astype(int)])
                    fr["ref_score"] = np.exp(x[k])
                    fr["unit"], fr["now"], fr["dayname"] = u, k, rec.day
                    out.append(fr[np.isfinite(fr.y)])
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    res = []
    for day_rec in recs + list(rel.values()):
        is_test = day_rec.name in rel
        src = [s for s in sources_all if s.day != day_rec.day]
        if is_test:
            blocks = [(int(b[0]), int(b[-1])) for b in ev.released_blocks(day_rec)]
        else:   # train day: windows at the test layout's block positions (same weekday), prayer-aligned
            lay = rel[ev.LAYOUTS["Fri" if day_rec.weekday == "Fri" else "Sat"]]
            tday = lay.day
            blocks = []
            for b in ev.released_blocks(lay):
                s0, e0 = (int(round(ev.prayer_warp(tday, day_rec.day, np.array([float(v)]))[0])) for v in (b[0], b[-1]))
                if np.isfinite(day_rec.values[s0:e0 + 1, ev.UI["cam_A"]]).sum() > (e0 - s0) * 0.8:
                    blocks.append((s0, e0))
        R = proxy_rows(day_rec, src, blocks)
        if not len(R):
            continue
        mdl = fit(Sp[Sp.day != day_rec.day])
        R["gbm"] = np.exp(R["last"] + mdl.predict(R[FEATS]))
        R["line"] = np.exp(R["last"] + R.end_rel * R.h / 16.0)
        R["last_v"] = np.exp(R["last"])
        res.append((day_rec.day, "test" if is_test else "train", len(R), ratio(R, "gbm"), ratio(R, "line"), ratio(R, "last_v")))
    for d, kind, n, a, b_, c in res:
        L.append(f"   {d} ({kind}): n {n:5d} | gbm {a:.3f} | straight line to the endpoint {b_:.3f} | mean of last 3 min {c:.3f} (reference = last value = 1)")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round37_gbm.txt"), "w", encoding="utf-8").write(txt + "\n")


_MODELS: dict = {}

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
