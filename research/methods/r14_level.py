"""
Round 14, task C: hidden level updated through the day (reports/round_14_designs.md, section 2).

For one hidden camera on one day (blocks b): d_b = L_b - P_b, L_b = round 10's anchor level of the block (log), P_b = H6's
block level (log, the prior). Day update delta = sum d_b / (n + rho); block update eta_b = kappa (d_b - delta);
prediction = H6 x exp(delta + eta_b). rho, kappa fitted by MAE on the J rows of the same hidden-camera type; checked
out of sample on the test-week bench T. Comparator: LV-CL.

Reads (rules): hidden holes only; L_b and H6 come from the whole released table of the day and the training days / the
other released day ("Hidden and missing holes may use the whole released table"). Nothing is used for hidden-future.
Writes reports/figures/round14_level.txt and cache/r14_level.pkl.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to, FRI, SAT  # noqa: E402
from methods import r8_stats as St  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round14_level.txt")
RHOS = (0, 0.5, 1, 2, 4, 8, 16, np.inf)
KAPPAS = (0, 0.25, 0.5, 0.75, 1.0)


def tables():
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    HJ = ev.rescore(P["HJ"], ("both_weeks_jit",))
    HT = ev.rescore(P["HT"], ("testweek",))
    return HJ, HT


def lu(df: pd.DataFrame, rho: float, kappa: float, prior_shift: pd.Series | None = None) -> np.ndarray:
    """Level-updated prediction for every row of df (columns recording, unit, blk, L, lh6, H6).
    prior_shift: optional (recording, unit) -> log shift of the prior day level (sensitivity only)."""
    out = df.H6.values.astype(float).copy()
    for (r, u), g in df.groupby(["recording", "unit"]):
        idx = df.index.get_indexer(g.index)
        blk = g.groupby("blk").agg(L=("L", "first"), lh=("lh6", "first"))
        blk = blk[np.isfinite(blk.L) & np.isfinite(blk.lh)]
        if not len(blk):
            continue
        s0 = 0.0 if prior_shift is None else float(prior_shift.get((r, u), 0.0))
        d = blk.L - (blk.lh + s0)
        n = len(d)
        delta = 0.0 if np.isinf(rho) else float(d.sum() / (n + rho))
        k = (s0 + delta + kappa * (d - delta)).reindex(g.blk.values).fillna(s0 + delta).values
        out[idx] = g.H6.values * np.exp(k)
    return out


def day_shift(df, rho):
    """delta per (recording, unit)."""
    res = {}
    for (r, u), g in df.groupby(["recording", "unit"]):
        blk = g.groupby("blk").agg(L=("L", "first"), lh=("lh6", "first"))
        blk = blk[np.isfinite(blk.L) & np.isfinite(blk.lh)]
        res[(r, u)] = 0.0 if (np.isinf(rho) or not len(blk)) else float((blk.L - blk.lh).sum() / (len(blk) + rho))
    return res


def fit(df):
    grid = {}
    for rho in RHOS:
        for k in KAPPAS:
            x = df.assign(p=lu(df, rho, k))
            grid[(rho, k)] = St.ratio(x, "p")
    best = min(grid, key=grid.get)
    return best, grid


def main():
    lines = []
    say = say_to(lines)
    HJ, HT = tables()
    HJ = HJ[np.isfinite(HJ.ref_score)].reset_index(drop=True)
    HT = HT[np.isfinite(HT.ref_score)].reset_index(drop=True)
    say("# Round 14 task C: level updated through the day (designs section 2). Hidden ratio, board reference.")
    res = {}
    for name, cams, fit_lay, chk_lay in (("D", ["cam_D"], "Sat", "Fri"), ("B/G", ["cam_B", "cam_G"], "Fri", "Sat")):
        J = HJ[(HJ.layout == fit_lay) & HJ.unit.isin(cams)].reset_index(drop=True)
        T = HT[(HT.layout == chk_lay) & HT.unit.isin(cams)].reset_index(drop=True)
        (rho, kap), grid = fit(J)
        say(f"\n## {name}: fitted on J-{fit_lay} ({len(J)} rows): rho {rho}, kappa {kap}  (J ratio {grid[(rho, kap)]:.4f})")
        say("   grid (rows rho, cols kappa): \n" + pd.Series(grid).unstack().round(4).to_string())
        J["LU"] = lu(J, rho, kap)
        T["LU"] = lu(T, rho, kap)
        # best T value (for information only, not used)
        gT = {key: St.ratio(T.assign(p=lu(T, *key)), "p") for key in grid}
        say(f"   (information) T-{chk_lay} best grid point {min(gT, key=gT.get)} ratio {min(gT.values()):.4f}")
        pj = St.paired(J, "LU", "LV-CL")
        pt = St.paired(T, "LU", "LV-CL")
        say(f"   J-{fit_lay}: H6 {St.ratio(J, 'H6'):.4f}  LV-CL {St.ratio(J, 'LV-CL'):.4f}  LV-CLu {St.ratio(J, 'LV-CLu'):.4f}  "
            f"LU {St.fmt(pj)}")
        say(f"   T-{chk_lay}: H6 {St.ratio(T, 'H6'):.4f}  LV-CL {St.ratio(T, 'LV-CL'):.4f}  LV-CLu {St.ratio(T, 'LV-CLu'):.4f}  "
            f"LU {St.fmt(pt)}")
        ok = pt[1] < 0 and pt[3] >= 0.80 and pj[1] < 0 and np.isfinite(rho)
        say(f"   rule: T diff<0 & P>=0.80: {pt[1] < 0 and pt[3] >= 0.80}; J diff<0: {pj[1] < 0}; rho finite: {np.isfinite(rho)}"
            f"  -> {'ACCEPTED' if ok else 'rejected'}")
        # day level of the truth vs the prior, per (recording, unit): how well delta predicts the true day shift
        for lab, X in ((f"J-{fit_lay}", J), (f"T-{chk_lay}", T)):
            ds = day_shift(X, rho)
            rows = []
            for (r, u), g in X.groupby(["recording", "unit"]):
                rows.append(dict(rec=r, unit=u, true=float(np.log(g.y.sum() / g.H6.sum())), delta=ds[(r, u)],
                                 anchors=float(np.log(g["LV-CLu"].sum() / g.H6.sum()) / 0.5) if g["LV-CLu"].sum() > 0 else np.nan))
            R = pd.DataFrame(rows)
            say(f"   {lab}: true day shift vs H6 (log): mean {R.true.mean():+.3f}; |true - delta| {np.abs(R.true - R.delta).mean():.3f}"
                f" vs |true - 0| {np.abs(R.true).mean():.3f} (n {len(R)})")
        res[name] = dict(rho=rho, kappa=kap, grid=grid, pj=pj, pt=pt, accepted=ok)

    # ---- real test: Saturday D day level reading (and Friday B/G for information)
    real = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_real_hidden.pkl"))
    say("\n## Real test: LU day level (fitted rho, kappa) vs v2; current-file and hedge levels for reference")
    for name, u, rec in (("D", "cam_D", SAT), ("B/G", "cam_B", FRI), ("B/G", "cam_G", FRI)):
        g = real[(real.recording == rec) & (real.unit == u)].reset_index(drop=True)
        rho, kap = res[name]["rho"], res[name]["kappa"]
        for rr in sorted({rho, 1.0, 4.0, 0.0}, key=lambda x: (np.isinf(x), x)):
            p = lu(g, rr, kap)
            say(f"   {rec[:8]} {u}: rho {rr:>4}: LU day level / v2 = {p.sum() / g.v2.sum():.3f}"
                f"   (H6 {g.H6.sum() / g.v2.sum():.3f}, LV-CL {g['LV-CL'].sum() / g.v2.sum():.3f}, anchors-only (LV-CLu x2 in log) "
                f"{np.exp(2 * np.log(g['LV-CLu'].sum() / g.H6.sum())) * g.H6.sum() / g.v2.sum():.3f})")
        res[f"real_{u}"] = lu(g, rho, kap)
        res[f"real_ids_{u}"] = g.id.values
    pd.to_pickle(res, os.path.join(ev.CACHE_DIR, "r14_level.pkl"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
