"""
Round 14, task D: Friday B/G hidden level in the Jumu'ah window only (reports/round_14_designs.md, section 3).

SR (round 13b, methods/r13b_ratio.py, variant S1, lambda 0.49 - nothing refitted) applied only to the W-D window
(Dhuhr -90 .. +90). Checks D1 (J-Fri W-D rows), D2 (test week, pseudo-hidden visible cameras, W-D level), D3 (fresh:
the same pseudo-hidden test on the training weeks). Then the real factors for the Friday B/G W-D rows.

Reads (rules): Friday HIDDEN rows read Saturday Sep 19's released rows ("Hidden and missing holes may use the whole
released table"); never used for hidden-future or forecast. Writes reports/figures/round14_jumua.txt, cache/r14_jumua.pkl.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to, FRI, SAT  # noqa: E402
from methods import r13b_ratio as SR  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r8_stats as St  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round14_jumua.txt")
VAR, LAM = "S1", 0.49
WD = "W-D"


def rms(e):
    return SR.rms(e)


def d1(Gr, say):
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    out = {}
    for lab, HJ in (("board reference (round 11 recipe)", ev.rescore(P["HJ"], ("both_weeks_jit",))),
                    ("round 10 reference (as round 13b read it)", P["HJ"])):
        XF, LF = SR.bench_sr(Gr, HJ, "Fri")
        LFw = LF[LF.w == WD]
        XF["SRwd"] = SR.apply_levels(XF, LFw, VAR, LAM)
        X = XF[XF.w == WD]
        X = X[np.isfinite(X.ref_score)]
        p = St.paired(X, "SRwd", "LV-CL")
        pall = St.paired(XF[np.isfinite(XF.ref_score)], "SRwd", "LV-CL")
        say(f"D1 [{lab}] J-Fri W-D rows ({len(X)}): LV-CL {St.ratio(X, 'LV-CL'):.3f} -> SR-WD {St.fmt(p)};"
            f" all J-Fri rows: {St.fmt(pall)}")
        for d, g in X.groupby(X.recording.str[:8]):
            say(f"     target {d}: LV-CL {St.ratio(g, 'LV-CL'):.3f}  SR-WD {St.ratio(g, 'SRwd'):.3f}")
        out[lab] = p
    p = out["board reference (round 11 recipe)"]
    return p[1] < 0 and p[3] >= 0.80, p


def d2(Gr, say):
    V = SR.v3(Gr, "Fri")
    V = V[V.w == WD].copy()
    V["comb"] = LAM * V[VAR] + (1 - LAM) * V.CL
    a, b = rms(V.comb - V.truth), rms(V.CL - V.truth)
    per = {u: abs(g[VAR] - g.truth).mean() < abs(g.CL - g.truth).mean() for u, g in V.groupby("unit")}
    say(f"D2 test week, Friday side, pseudo-hidden, W-D level: combined rms {a:.3f} vs current (CL) {b:.3f}; SR better on "
        f"{sum(per.values())}/{len(per)} cameras ({', '.join(u[-1] for u, v in per.items() if v)})")
    say(V.assign(e_CL=V.CL - V.truth, e_SR=V[VAR] - V.truth, e_comb=V.comb - V.truth)[
        ["unit", "e_CL", "e_SR", "e_comb"]].round(3).to_string(index=False))
    return a < b and sum(per.values()) >= 3, (a, b, per)


def d3(Gr, say):
    """Pseudo-hidden visible cameras on the training Fridays in W-D (fresh)."""
    full, rel, _ = ev.load_data()
    fri_rel, sat_rel = rel[FRI].values, rel[SAT].values
    cases = (("2026-09-11", "2026-09-12", (0,)), ("2026-09-04", "2026-09-05", (1,)))
    rows = []
    for T, C, hist_w in cases:
        hist = SR.pairs_for(True, hist_w)
        srcs = [s for s in list(full.values()) + [rel[FRI], rel[SAT]] if s.day != T]
        for Y in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H"):
            if not np.isfinite(Gr[T][:, ev.UI[Y]]).any() or not np.isfinite(Gr[C][:, ev.UI[Y]]).any():
                continue
            # target minutes: the real Friday's released W-D minutes of Y, warped to T
            tf = np.flatnonzero(np.isfinite(fri_rel[:, ev.UI[Y]]))
            tf = tf[SR.window_of(SR.FRI_D, tf) == 0]
            M = SR.wmap(SR.FRI_D, T, tf)
            M = M[np.isfinite(Gr[T][M, ev.UI[Y]])]
            ts = np.flatnonzero(np.isfinite(sat_rel[:, ev.UI[Y]]))
            ts = ts[SR.window_of(SR.SAT_D, ts) == 0]
            Mp = SR.wmap(SR.SAT_D, C, ts)
            Mp = Mp[np.isfinite(Gr[C][Mp, ev.UI[Y]])]
            if len(M) < SR.MIN_U or len(Mp) < SR.MIN_U:
                continue
            truth = SR.lmean(Gr[T], M, Y, SR.MIN_U)
            anchors_sr = [c for c in SR.VIS if c != Y]
            r = SR.sr(Gr, Y, T, M, C, Mp, hist, anchors_sr)
            # comparator: LV-CL anchor level on T from the other days (Friday layout: B, D, G not anchors)
            Vm = Gr[T].copy()
            for c in ("cam_B", "cam_G", Y):
                Vm[:, ev.UI[c]] = np.nan
            anchors = [c for c in ev.SCORED_UNITS if c not in ("cam_B", "cam_G", "cam_D", Y)]
            tab = LV.anchor_table(Vm, T, "Friday", Y, [M], srcs, anchors, 5)
            Lcl, _, _ = LV.combine(tab, 1)
            if r is None or not np.isfinite(Lcl[0]) or not np.isfinite(truth):
                continue
            rows.append(dict(T=T, unit=Y, truth=truth, CL=float(Lcl[0]), SR=r[VAR], n_hist=r["n_hist"],
                             n_anchor=r["n_anchor"], shift=r["shift"]))
    D = pd.DataFrame(rows)
    D["comb"] = LAM * D.SR + (1 - LAM) * D.CL
    a, b = rms(D.comb - D.truth), rms(D.CL - D.truth)
    better = (np.abs(D.comb - D.truth) < np.abs(D.CL - D.truth))
    say(f"D3 (fresh) training Fridays, pseudo-hidden, W-D level: combined rms {a:.3f} vs current (CL) {b:.3f}; combined better in "
        f"{int(better.sum())}/{len(D)} cases")
    say(D.assign(e_CL=D.CL - D.truth, e_SR=D.SR - D.truth, e_comb=D.comb - D.truth)[
        ["T", "unit", "n_hist", "n_anchor", "shift", "e_CL", "e_SR", "e_comb"]].round(3).to_string(index=False))
    return a < b and better.sum() >= len(D) / 2, D


def real_factors(say):
    """Factors for the Friday B/G hidden rows in W-D of the base file (sub_r13b_fri_hf.csv)."""
    full, rel, holes = ev.load_data()
    base = pd.read_csv(os.path.join(ev.ROOT, "submissions", "sub_r13b_fri_hf.csv")).set_index("id").people
    out = {}
    for u in ("cam_B", "cam_G"):
        h = holes[(holes.recording == FRI) & (holes.kind == "hidden") & (holes.unit == u)]
        w = SR.window_of(SR.FRI_D, h.minute_of_day.values)
        ids = h.id.values[w == 0]
        mins = {WD: h.minute_of_day.values[w == 0].astype(int)}
        L = SR.real_levels(u, "Fri", mins).set_index("w")
        cur = float(np.log(base.loc[ids].mean()))
        k = float(np.exp(LAM * (L.loc[WD, VAR] - cur)))
        say(f"real Friday {u}: W-D rows {len(ids)}; current level {np.exp(cur):.2f}; SR-{VAR} {np.exp(L.loc[WD, VAR]):.2f};"
            f" factor x{k:.3f} (n_hist {L.loc[WD, 'n_hist']}, anchors {L.loc[WD, 'n_anchor']}, shift {L.loc[WD, 'shift']:+.3f})")
        out[u] = (ids, k)
    return out


def main():
    lines = []
    say = say_to(lines)
    say("# Round 14 task D: Friday B/G hidden level in the Jumu'ah window (designs section 3)")
    Gr = SR.grids()
    ok1, p1 = d1(Gr, say)
    ok2, r2 = d2(Gr, say)
    ok3, D3 = d3(Gr, say)
    say(f"\nRULE: D1 {'met' if ok1 else 'NOT met'}, D2 {'met' if ok2 else 'NOT met'}, D3 {'met' if ok3 else 'NOT met'}"
        f" -> {'BUILD sub_r14_fri_jumua.csv' if ok1 and ok2 and ok3 else 'no file'}")
    fac = real_factors(say)
    pd.to_pickle(dict(ok=(ok1, ok2, ok3), p1=p1, r2=r2, D3=D3, factors=fac), os.path.join(ev.CACHE_DIR, "r14_jumua.pkl"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
