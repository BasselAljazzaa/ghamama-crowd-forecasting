"""
Round 41, section 5.2: geometry for the D kinds (and the wave form for the downstream forecast).
 5.2.1 hidden D "sandwich": log D = log base + sum_g beta_g z_g in the AFTER phase only (before / quiet: round 39 found no
       stable order), z_g = mean over the group's cameras of L_c(t - lag_g) - L_c(t), L = log of the centred 3-min mean of
       the released view (hidden rows may use the whole released table). Groups / lags (round 39, after the salam):
       AEF lag +4 (D follows A by 4.2), BG lag -1 (D precedes B by ~1; B-D lag-0 corr 0.46: same mount), H lag 0 (no
       shift: excluded). beta on the grid -1.5..1.5 per group, coordinate search, fitted on the training rows.
       base = v2's hidden prediction of the fold (H6 = 0.5 prayer + 0.5 v2 and LV-CL rescale it per block; the
       correction is a within-block shape term, so it is tested on v2's shape).
       Benches: T Fri 18 (testweek static replicates #S+0..2: D hidden all day; B/G are not released on Fri 18, so only
       AEF can enter) with beta fitted on the J Saturdays; J Saturdays (real Saturday layout: D hidden, B/G visible)
       leaving one week out (fit Sat 5 -> test Sat 12 and back).
 5.2.2 hidden-future D: base x exp(gamma x (L_AEF(now + h - 4) - L_AEF(now))) for h <= 4 (inputs <= now); J Saturdays
       (LOWO) and T Fri 18 (#F replicates: D hidden-future).
 5.2.4 wave form for the downstream forecast: F1 form with the upstream move at the camera's lag, S_d with d = 4 for D,
       d = 5 for B/G, only rows with h <= d in the after phase; TWX (the only test-week bench with D / B / G forecast
       rows) and J LOWO.
 Also: D's share against A/E/F per day (Fri 18 vs the training days).
    python methods/r41_dgeo.py -> reports/figures/round41_dgeo.txt
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r14_common  # noqa: E402,F401

warnings.simplefilter("ignore")
OUT = os.path.join(ev.CACHE_DIR, "r41")
FIG = os.path.join(ev.ROOT, "reports", "figures")
GRID = np.round(np.arange(-1.5, 1.5001, 0.1), 2)
GROUPS = {"AEF": (("cam_A", "cam_E", "cam_F"), 4), "BG": (("cam_B", "cam_G"), -1)}
SAT_DAYS = ("2026-09-05", "2026-09-12")


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def centred_log3(V):
    out = np.full(V.shape, np.nan)
    for j in range(V.shape[1]):
        s = pd.Series(V[:, j])
        m = s.rolling(3, center=True, min_periods=2).mean().values
        out[:, j] = np.where(m > 0, np.log(np.clip(m, 0.5, None)), np.nan)
    return out


def after_phase(day, wd, t):
    P = ev.prayer_times(day)
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        hi = 75 if (p == "dhuhr" and wd.startswith("Fri")) else 60
        if P[p] + 10 <= t <= P[p] + hi:
            return True
    return False


def load_rows(kind):
    """hidden (kind='hidden') or hidden-future D rows of T Fri 18 and the J Saturdays, with z features."""
    parts = []
    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl")).holes
    views = {t.view.name: t.view for f in ev.build_testweek_folds() for t in f.targets}
    J = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__both_weeks_jit__fold_full__s0.pkl")).holes
    for f in ev.build_folds("both_weeks_jit"):
        for t in f.targets:
            views[t.view.name] = t.view
    for b, H in (("T", T), ("J", J)):
        h = H[(H.unit == "cam_D") & (H.kind == kind) & H.ref_score.notna()].copy()
        if b == "J":
            h = h[h.day.astype(str).isin(SAT_DAYS)]
        else:
            h = h[h.day.astype(str) == "2026-09-18"]
        h["bench"] = b
        parts.append(h)
    M = pd.concat(parts, ignore_index=True)
    M["day"] = M.day.astype(str)
    M["t"] = M.minute_of_day.astype(int)
    M["after"] = [after_phase(d, w, t) for d, w, t in zip(M.day, M.weekday, M.t)]
    for g in GROUPS:
        M["z_" + g] = np.nan
    M["zhf"] = np.nan
    for vn, g in M.groupby("recording"):
        V = views[vn].values
        L = centred_log3(V)
        t = g.t.values
        for gname, (cams, lag) in GROUPS.items():
            zs = []
            for c in cams:
                j = ev.UI[c]
                a = L[np.clip(t - lag, 0, 1439), j]
                b0 = L[t, j]
                zs.append(a - b0)
            z = np.nanmean(np.vstack(zs), 0)
            M.loc[g.index, "z_" + gname] = z
        if kind == "hidden-future":
            now = g.now_minute_of_day.values.astype(int)
            h = g.horizon.values.astype(int)
            # causal 3-min means for the hidden-future input (rows <= now only)
            zs = []
            for c in GROUPS["AEF"][0]:
                j = ev.UI[c]
                x = V[:, j]
                cm = pd.Series(x).rolling(3, min_periods=2).mean().values
                Lc = np.log(np.clip(cm, 0.5, None))
                s = np.minimum(now + h - 4, now)
                zs.append(np.where(h <= 4, Lc[s] - Lc[now], np.nan))
            M.loc[g.index, "zhf"] = np.nanmean(np.vstack(zs), 0)
    for c in [c for c in M.columns if c.startswith("z")]:
        M[c] = M[c].where(np.isfinite(M[c]), 0.0)
    return M


def ratio(q, col):
    return float((q[col] - q.y).abs().sum() / (q.ref_score - q.y).abs().sum())


def fit(q, groups):
    beta = {g: 0.0 for g in groups}
    a = q[q.after]
    for _ in range(3):
        for g in groups:
            best = None
            for x in GRID:
                b = dict(beta, **{g: x})
                p = a.pred.values * np.exp(sum(b[k] * a["z_" + k].values for k in groups))
                e = np.abs(p - a.y.values).sum()
                if best is None or e < best[0]:
                    best = (e, x)
            beta[g] = float(best[1])
    return beta


def apply(q, beta):
    s = sum(beta[k] * q["z_" + k].values for k in beta)
    return q.pred.values * np.exp(np.where(q.after.values, s, 0.0))


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("# Round 41 section 5.2: geometry for the D kinds (methods/r41_dgeo.py); ratios = sum|pred - y| / sum|ref - y|")
    # ---- D share ----
    full, released, holes = ev.load_data()
    say("\n## D's share against A/E/F (minutes where D, A, E or F are all finite; ratio of means)")
    for r in list(full.values()) + list(released.values()):
        V = r.values
        D, A, E, F = (V[:, ev.UI[c]] for c in ("cam_D", "cam_A", "cam_E", "cam_F"))
        ok = np.isfinite(D) & np.isfinite(A) & np.isfinite(F)
        if ok.sum() < 30:
            continue
        okE = ok & np.isfinite(E)
        say(f"  {r.day} {r.weekday}: n {ok.sum():4d} D/A {D[ok].mean() / A[ok].mean():.3f} D/F {D[ok].mean() / F[ok].mean():.3f}"
            + (f" D/E {D[okE].mean() / E[okE].mean():.3f}" if okE.sum() > 30 else "") +
            (f" | D/B {D[ok & np.isfinite(V[:, ev.UI['cam_B']])].mean() / V[ok & np.isfinite(V[:, ev.UI['cam_B']]), ev.UI['cam_B']].mean():.3f}"
             if (ok & np.isfinite(V[:, ev.UI['cam_B']])).sum() > 30 else ""))
    # ---- 5.2.1 hidden D ----
    M = load_rows("hidden")
    say(f"\n## 5.2.1 hidden D sandwich (after phase only). rows: " + str(M.groupby(["bench", "day"]).size().to_dict())
        + "; after-phase rows: " + str(M[M.after].groupby(["bench", "day"]).size().to_dict()))
    J = M[M.bench == "J"]
    T = M[M.bench == "T"]
    res = {}
    for groups in (("AEF",), ("BG",), ("AEF", "BG")):
        nm = "+".join(groups)
        # J LOWO
        cells = []
        for d in SAT_DAYS:
            tr, te = J[J.day != d], J[J.day == d].copy()
            b = fit(tr, groups)
            te["new"] = apply(te, b)
            r0, r1 = ratio(te, "pred"), ratio(te, "new")
            ta = te[te.after]
            cells.append(f"{d[5:]} {r0:.4f} -> {r1:.4f} ({r1 - r0:+.4f}; after rows {ratio(ta, 'pred'):.3f} -> {ratio(ta, 'new'):.3f}) beta {b}")
            res[(nm, "J", d)] = r1 - r0
        say(f"  {nm:7s} J LOWO: " + " | ".join(cells))
        if "BG" not in groups:
            b = fit(J, groups)
            T2 = T.copy()
            T2["new"] = apply(T2, b)
            r0, r1 = ratio(T2, "pred"), ratio(T2, "new")
            ta = T2[T2.after]
            say(f"  {nm:7s} T Fri 18 (beta from both J Saturdays {b}): {r0:.4f} -> {r1:.4f} ({r1 - r0:+.4f}); after rows "
                f"{ratio(ta, 'pred'):.3f} -> {ratio(ta, 'new'):.3f}; per replicate " +
                " ".join(f"{k[-2:]} {ratio(g, 'new') - ratio(g, 'pred'):+.4f}" for k, g in T2.groupby('recording')))
            res[(nm, "T", "2026-09-18")] = r1 - r0
    # ---- 5.2.2 hidden-future D ----
    H = load_rows("hidden-future")
    H = H[H.horizon <= 4]
    say(f"\n## 5.2.2 hidden-future D, h <= 4: base x exp(gamma x zhf), zhf = A/E/F move from now to now+h-4 (all phases and after only). rows "
        + str(H.groupby(["bench", "day"]).size().to_dict()))
    for only_after in (False, True):
        cells = []
        HJ, HT = H[H.bench == "J"], H[H.bench == "T"]

        def fitg(q):
            q = q[q.after] if only_after else q
            e = [np.abs(q.pred.values * np.exp(x * q.zhf.values) - q.y.values).sum() for x in GRID]
            return float(GRID[int(np.argmin(e))])

        def app(q, g):
            m = q.after.values if only_after else np.ones(len(q), bool)
            return q.pred.values * np.exp(np.where(m, g * q.zhf.values, 0.0))
        for d in SAT_DAYS:
            g = fitg(HJ[HJ.day != d])
            te = HJ[HJ.day == d].assign(new=lambda x: app(x, g))
            cells.append(f"J {d[5:]} {ratio(te, 'pred'):.4f} -> {ratio(te, 'new'):.4f} (g {g:+.1f})")
        g = fitg(HJ)
        te = HT.assign(new=lambda x: app(x, g))
        cells.append(f"T Fri 18 {ratio(te, 'pred'):.4f} -> {ratio(te, 'new'):.4f} (g {g:+.1f})")
        say(f"  {'after only' if only_after else 'all phases'}: " + " | ".join(cells))
    # ---- 5.2.4 wave form ----
    say("\n## 5.2.4 wave form for downstream forecast: v2 x exp(g x S_d), d = 4 (D) / 5 (B, G), rows h <= d, after phase")
    from methods import r39_eval as EV
    from methods import r39_model as MD
    B = {b: pd.read_pickle(os.path.join(OUT, f"bench_{b}.pkl")) for b in ("J", "TWX")}
    for cam, d in (("cam_D", 4), ("cam_B", 5), ("cam_G", 5)):
        out = []
        for b, q in B.items():
            q = q.copy()
            sel = (q.unit == cam) & (q.phase == "after") & (q.h <= d)
            q["Sd"] = q[f"S{d}"].fillna(0.0)
            q["new"] = q.v2
            if b == "J":
                for w, days in EV.W.items():
                    te = q.day.isin(days)
                    tr = q[~te & sel]
                    if not len(tr) or not (te & sel).any():
                        continue
                    e = [np.abs(tr.v2.values * np.exp(x * tr.Sd.values) - tr.y.values).sum() for x in MD.GRID]
                    gg = float(MD.GRID[int(np.argmin(e))])
                    m = te & sel
                    q.loc[m, "new"] = q.loc[m, "v2"] * np.exp(gg * q.loc[m, "Sd"])
            else:
                J = B["J"]
                tr = J[(J.unit == cam) & (J.phase == "after") & (J.h <= d)]
                trS = tr[f"S{d}"].fillna(0.0).values
                e = [np.abs(tr.v2.values * np.exp(x * trS) - tr.y.values).sum() for x in MD.GRID]
                gg = float(MD.GRID[int(np.argmin(e))])
                q.loc[sel, "new"] = q.loc[sel, "v2"] * np.exp(gg * q.loc[sel, "Sd"])
                out.append(f"g(J) {gg:.1f}")
            for day, r in q.groupby("day"):
                n = int(((r.unit == cam) & (r.phase == "after") & (r.h <= d)).sum())
                if n:
                    den = (r.ref_score - r.y).abs().sum()
                    out.append(f"{b} {day[5:]} {(((r.new - r.y).abs().sum() - (r.v2 - r.y).abs().sum()) / den):+.4f} (n{n})")
        say(f"  {cam}: " + " | ".join(out))
    open(os.path.join(FIG, "round41_dgeo.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
