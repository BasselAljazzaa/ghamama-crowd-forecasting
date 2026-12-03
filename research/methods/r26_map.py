"""
Round 26: patterns, deviations and the co-movement map (reports/round_26_designs.md, sections 1-2).

PATTERN (my method). For camera u on day d: every OTHER day of the same weekday on which u is visible is a source.
Each source's series is moved to day d's prayer clock (ev.prayer_warp: Dhuhr, Asr, Maghrib, Isha line up), smoothed by a
9-minute centred median, and scaled to day d by the median of y_d / source over their common minutes (proportional
day level, robust to outlier windows). The pattern is the per-minute median over the scaled sources.
DEVIATION dev(u, d, t) = log(y / pattern) minus its median over the day (so a day-level offset is not a deviation).
Leave-one-day-out by construction: day d's own counts never enter its pattern. Where no same-weekday source covers a
minute, the deviation is missing (Friday evening B and G: only Sep 11 has them; cameras I-M exist only on Sep 18/19, one
day per weekday, so they get a cross-weekday pattern, flagged).

MAP. For each day and pair (u, v): correlation of dev_u(t) with dev_v(t + lag), lag -10..+10, on the minute scale and
on centred moving averages of 5, 10, 15 minutes (inside runs of consecutive minutes), at least 60 common minutes; by
prayer phase: "before" (the 45 minutes before an adhan), "exit" (0-40 minutes after it), "after" (the rest).
Output: reports/figures/round26_map.txt, cache/r26/dev.pkl (deviations), cache/r26/map.pkl (all correlations).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402

ev = C.ev
UI = ev.UI
OUT = os.path.join(ev.ROOT, "reports", "figures", "round26_map.txt")
CDIR = os.path.join(ev.CACHE_DIR, "r26")
CAMS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
SC = CAMS[:8]
LAGS = range(-10, 11)
SCALES = (1, 5, 10, 15)
MIN_COMMON = 60


def days():
    full, rel, _ = ev.load_data()
    V05 = np.full((1440, 13), np.nan)
    for r in full.values():
        if r.day == "2026-09-05":
            V05 = np.where(np.isfinite(r.values), r.values, V05)
    return {"F04": ("2026-09-04", "Fri", full["20260904_1105"].values), "S05": ("2026-09-05", "Sat", V05),
            "F11": ("2026-09-11", "Fri", full["20260911_1100"].values), "S12": ("2026-09-12", "Sat", full["20260912_1100"].values),
            "F18": ("2026-09-18", "Fri", rel[C.FRI].values), "S19": ("2026-09-19", "Sat", rel[C.SAT].values)}


def runs(t):
    t = np.asarray(t)
    return np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) != 1) + 1)


def nan_median_filter(x, w=9):
    """centred nan-aware median over w minutes"""
    h = w // 2
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    for i in np.flatnonzero(ok):
        s = x[max(0, i - h): i + h + 1]
        s = s[np.isfinite(s)]
        if len(s) >= 3:
            out[i] = np.median(s)
    return out


def warped(src_day, src_V, to_day, u, smooth=9):
    """source camera u on to_day's prayer clock (minute index of to_day -> value), smoothed"""
    s = nan_median_filter(src_V[:, UI[u]], smooth) if smooth else src_V[:, UI[u]]
    tp = np.rint(ev.prayer_warp(to_day, src_day, np.arange(1440))).astype(int)
    ok = (tp >= 0) & (tp < 1440)
    out = np.full(1440, np.nan)
    out[ok] = s[tp[ok]]
    return out


def pattern(D, d, u, cross=False, exclude=(), target=None):
    """per-minute pattern of camera u on day d from the other same-weekday days (cross=True: the other weekday).
    target: the series the sources are scaled to (default: day d's own counts of u)."""
    day, wd, V = D[d]
    y = V[:, UI[u]] if target is None else target
    scaled = []
    for k, (dd, wk, W) in D.items():
        if k == d or k in exclude or (wk == wd) == cross or not np.isfinite(W[:, UI[u]]).any():
            continue
        x = warped(dd, W, day, u)
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() < 20:
            continue
        scaled.append(x * np.median(y[ok] / x[ok]))
    if not scaled:
        return np.full(1440, np.nan), 0
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        return np.nanmedian(np.vstack(scaled), axis=0), len(scaled)


def phase_of(day, t):
    P = ev.prayer_times(day)
    ad = np.array([P[k] for k in ev.DAY_PRAYERS])
    t = np.asarray(t, float)
    since = t[:, None] - ad[None, :]
    nxt = np.where(since < 0, -since, np.inf).min(1)
    last = np.where(since >= 0, since, np.inf).min(1)
    return np.where(last < 40, "exit", np.where(nxt <= 45, "before", "after"))


def deviations(D):
    rows = []
    for d, (day, wd, V) in D.items():
        for u in CAMS:
            y = V[:, UI[u]]
            if not np.isfinite(y).any():
                continue
            cross = u not in SC
            p, n = pattern(D, d, u, cross=cross)
            ok = np.isfinite(y) & np.isfinite(p) & (p > 0)
            if ok.sum() < 30:
                continue
            t = np.flatnonzero(ok)
            dv = np.log(np.maximum(y[t], 0.5)) - np.log(p[t])
            dv = dv - np.median(dv)
            rows.append(pd.DataFrame(dict(d=d, wd=wd, u=u, t=t, y=y[t], pat=p[t], dev=dv, n_src=n, cross=cross,
                                          phase=phase_of(day, t))))
    return pd.concat(rows, ignore_index=True)


def smooth_series(t, x, s):
    if s == 1:
        return x
    out = np.full(len(x), np.nan)
    for r in runs(t):
        v = x[r]
        h = s // 2
        out[r] = [np.mean(v[max(0, j - h): j + h + 1]) for j in range(len(v))]
    return out


def series(Dv, d, u, s=1):
    z = Dv[(Dv.d == d) & (Dv.u == u)]
    out = np.full(1440, np.nan)
    if len(z):
        out[z.t.values] = smooth_series(z.t.values, z.dev.values, s)
    return out


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_COMMON or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


def shift(x, lag):
    """y(t) = x(t + lag)"""
    out = np.full(len(x), np.nan)
    if lag >= 0:
        out[:len(x) - lag] = x[lag:]
    else:
        out[-lag:] = x[:lag]
    return out


def build_map(Dv, D):
    rows = []
    for d, (day, wd, _) in D.items():
        cams = sorted(Dv[Dv.d == d].u.unique())
        ph = np.full(1440, "", dtype=object)
        ph[np.arange(1440)] = phase_of(day, np.arange(1440))
        for s in SCALES:
            S = {u: series(Dv, d, u, s) for u in cams}
            for i, u in enumerate(cams):
                for v in cams[i + 1:]:
                    for lag in LAGS:
                        b = shift(S[v], lag)
                        r, n = corr(S[u], b)
                        if np.isfinite(r):
                            rows.append(dict(d=d, wd=wd, u=u, v=v, s=s, lag=lag, phase="all", r=r, n=n))
                        if s == 5 and lag in (-5, 0, 5):
                            for p in ("before", "exit", "after"):
                                m = ph == p
                                r, n = corr(np.where(m, S[u], np.nan), np.where(m, b, np.nan))
                                if np.isfinite(r):
                                    rows.append(dict(d=d, wd=wd, u=u, v=v, s=s, lag=lag, phase=p, r=r, n=n))
    return pd.DataFrame(rows)


def main():
    os.makedirs(CDIR, exist_ok=True)
    lines = []
    say = C.say_to(lines)
    D = days()
    Dv = deviations(D)
    Dv.to_pickle(os.path.join(CDIR, "dev.pkl"))
    say("# Round 26: patterns, deviations and the co-movement map (methods/r26_map.py)")
    say("\n## 1. How well the weekday-specific pattern fits: median |deviation| (log; 0.10 = 10%) per camera and day")
    say("##    after 5-minute smoothing in brackets; '-' = no same-weekday source covers it; * = cross-weekday pattern (I-M)")
    tab = {}
    for (u, d), z in Dv.groupby(["u", "d"]):
        sm = smooth_series(z.t.values, z.dev.values, 5)
        tab.setdefault(u, {})[d] = f"{np.median(np.abs(z.dev)):.3f} ({np.nanmedian(np.abs(sm)):.3f}){'*' if z.cross.iloc[0] else ''} n{len(z)}"
    T = pd.DataFrame(tab).T.reindex(CAMS)[list(D)]
    say(T.fillna("-").to_string())
    M = build_map(Dv, D)
    M.to_pickle(os.path.join(CDIR, "map.pkl"))
    say(f"\n(map: {len(M)} correlations; table of best partners below)")
    # per camera: best partners at scale 5, lag 0 and best lag, per day
    say("\n## 2. Best partners per camera (5-minute scale): correlation of the deviations on each day where both are seen")
    say("##    r0 = same minute; best lag = lag of the partner (+ = partner later) maximising the mean correlation over days")
    out = []
    for u in CAMS:
        cand = []
        for v in CAMS:
            if v == u:
                continue
            a, b = (u, v) if u < v else (v, u)
            sign = 1 if u < v else -1
            q = M[(M.u == a) & (M.v == b) & (M.s == 5) & (M.phase == "all")]
            if not len(q):
                continue
            q = q.assign(lagv=q.lag * sign)
            per = q[q.lagv == 0].set_index("d").r
            mean_by_lag = q.groupby("lagv").r.mean()
            bl = int(mean_by_lag.idxmax())
            perb = q[q.lagv == bl].set_index("d").r
            cand.append(dict(u=u, v=v, r0_mean=per.mean(), r0_min=per.min(), r0_days=" ".join(f"{k}:{x:+.2f}" for k, x in per.items()),
                             n_days=len(per), best_lag=bl, rb_mean=perb.mean(), rb_min=perb.min()))
        if not cand:
            say(f"\n   {u}: no partner with {MIN_COMMON} common minutes on any day")
            continue
        C_ = pd.DataFrame(cand).sort_values("r0_mean", ascending=False)
        out.append(C_)
        say(f"\n   {u}:")
        for r in C_.head(5).itertuples():
            stable = "stable" if (r.n_days >= 2 and r.r0_min >= 0.3) else ("weak-stable" if r.r0_min > 0.1 else "not stable")
            say(f"      {r.v}  r0 mean {r.r0_mean:+.2f} (min {r.r0_min:+.2f}, {r.n_days} days) [{r.r0_days}]   best lag {r.best_lag:+d}: mean {r.rb_mean:+.2f} min {r.rb_min:+.2f}   {stable}")
    P = pd.concat(out, ignore_index=True)
    P.to_pickle(os.path.join(CDIR, "partners.pkl"))
    say("\n## 3. The scale: mean correlation (lag 0, over days) of each camera with its best partner, by smoothing")
    for u in CAMS:
        q = P[P.u == u]
        if not len(q):
            continue
        v = q.iloc[0].v
        a, b = (u, v) if u < v else (v, u)
        cells = []
        for s in SCALES:
            z = M[(M.u == a) & (M.v == b) & (M.s == s) & (M.lag == 0) & (M.phase == "all")]
            cells.append(f"{s:2d} min {z.r.mean():+.2f}")
        say(f"   {u} with {v}: " + "   ".join(cells))
    say("\n## 4. By prayer phase (5-minute scale, lag 0): mean correlation over days with the best partner; [days]")
    for u in CAMS:
        q = P[P.u == u]
        if not len(q):
            continue
        v = q.iloc[0].v
        a, b = (u, v) if u < v else (v, u)
        cells = []
        for p in ("before", "exit", "after"):
            for wd in ("Fri", "Sat"):
                z = M[(M.u == a) & (M.v == b) & (M.s == 5) & (M.lag == 0) & (M.phase == p) & (M.wd == wd)]
                cells.append(f"{p}-{wd} {z.r.mean():+.2f} [{len(z)}]" if len(z) else f"{p}-{wd}   -  ")
        say(f"   {u} with {v}: " + "  ".join(cells))
    explained(say, Dv, D)
    jumps(say, Dv, D)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


PARTNERS = {  # visible partners tried for each camera (the cameras A-H; for the hidden cameras: those visible on their test day)
    "cam_A": ("cam_E", "cam_F"), "cam_E": ("cam_A", "cam_F"), "cam_F": ("cam_A", "cam_E"),
    "cam_B": ("cam_A", "cam_F", "cam_D", "cam_G"), "cam_D": ("cam_A", "cam_F", "cam_B"), "cam_G": ("cam_B", "cam_A", "cam_F"),
    "cam_C": ("cam_E", "cam_F", "cam_H"), "cam_H": ("cam_C", "cam_D", "cam_F")}


def design(Dv, d, u, partners, lags, s=5):
    """rows of one day: target deviation (minute scale) and the partners' smoothed deviations at their lags"""
    y = series(Dv, d, u, 1)
    X = [shift(series(Dv, d, v, s), lag) for v in partners for lag in lags]
    X = np.column_stack(X) if X else np.zeros((1440, 0))
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    return y[ok], X[ok]


def explained(say, Dv, D):
    """out-of-day R^2: fit on every other day where the camera and its partners are seen, predict this day"""
    say("\n## 5. How much of each camera's deviation the partners explain, out of day (fit on the other days, R^2 on this day)")
    say("##    target = minute deviation; predictors = partners' 5-minute deviations at lags 0 and the camera's best lags (-4, +4)")
    for u, partners in PARTNERS.items():
        for sub in [partners] + [(p,) for p in partners]:
            cells, tot = [], []
            for lags in ((0,), (-4, 0, 4)):
                r2s = []
                for d in D:
                    yd, Xd = design(Dv, d, u, sub, lags)
                    if len(yd) < 40:
                        continue
                    Ys, Xs = [], []
                    for e in D:
                        if e == d:
                            continue
                        ye, Xe = design(Dv, e, u, sub, lags)
                        Ys.append(ye)
                        Xs.append(Xe)
                    Y, X = np.concatenate(Ys), np.vstack(Xs)
                    if len(Y) < 100:
                        continue
                    b = np.linalg.lstsq(X, Y, rcond=None)[0]
                    res = yd - Xd @ b
                    r2s.append((d, 1 - (res ** 2).sum() / ((yd - yd.mean()) ** 2).sum()))
                cells.append(f"lags {','.join(map(str, lags)):8s}: " + " ".join(f"{d}:{r:+.2f}" for d, r in r2s)
                             + (f"  mean {np.mean([r for _, r in r2s]):+.2f}" if r2s else ""))
            say(f"   {u} from {'+'.join(v[-1] for v in sub):8s} " + "   ".join(cells))


def jumps(say, Dv, D):
    """one-off jumps: 10-minute deviations beyond +-0.35 (about +-40%) that no partner shares"""
    say("\n## 6. One-off jumps: 10-minute stretches where a camera sits more than 40% off its pattern (|log| > 0.35)")
    say("##    shared = the mean 10-minute deviation of the camera's partners at the same time")
    rows = []
    for u, partners in PARTNERS.items():
        for d, (day, wd, _) in D.items():
            x = series(Dv, d, u, 10)
            if not np.isfinite(x).any():
                continue
            P = np.nanmean(np.vstack([series(Dv, d, v, 10) for v in partners]), axis=0) if partners else np.full(1440, np.nan)
            big = np.flatnonzero(np.isfinite(x) & (np.abs(x) > 0.35))
            for r in np.split(big, np.flatnonzero(np.diff(big) > 3) + 1):
                if len(r) < 5:
                    continue
                k = r[np.argmax(np.abs(x[r]))]
                ph = phase_of(day, [k])[0]
                pr = min((abs(k - v), n, k - v) for n, v in ev.prayer_times(day).items() if n != "fajr")
                rows.append(dict(u=u[-1], d=d, start=f"{r[0] // 60:02d}:{r[0] % 60:02d}", minutes=len(r), dev=x[k],
                                 shared=P[k], phase=ph, prayer=f"{pr[1]}{pr[2]:+.0f}"))
    J = pd.DataFrame(rows)
    if not len(J):
        say("   none")
        return
    J["alone"] = (np.abs(J.shared) < 0.15) | (np.sign(J.shared) != np.sign(J.dev))
    for r in J.sort_values(["u", "d", "start"]).itertuples():
        say(f"   {r.u} {r.d} {r.start} ({r.minutes:2d} min) dev {r.dev:+.2f} (x{np.exp(r.dev):.2f}), partners {r.shared:+.2f}, {r.phase:6s} {r.prayer:12s} {'ALONE' if r.alone else 'shared'}")
    say(f"   jumps: {len(J)}; alone (partners within +-15% or the other way): {int(J.alone.sum())}; by phase: "
        + ", ".join(f"{k} {v}" for k, v in J[J.alone].phase.value_counts().items()))


if __name__ == "__main__":
    main()
