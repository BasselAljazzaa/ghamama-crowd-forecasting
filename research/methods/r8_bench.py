"""
Round 8: every bench number, judged by the rules in reports/round_08_designs.md.

Inputs (cached):
  cache/r8_fc__{both_weeks_jit,testweek}.pkl   methods/r8_forecast.py (v2, v2+FX, HY-*)
  cache/r8_sw__both_weeks_jit.pkl, r8_sw__real.pkl   methods/r8_sameweek.py (built here if absent)
  v2 / group / r7_v2var bench caches            methods/r8_missing.py
Output: reports/figures/round8_numbers.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_missing as M  # noqa: E402
from methods import r8_sameweek as S  # noqa: E402
from methods import r8_stats as St  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round8_numbers.txt")
_buf = io.StringIO()
FC = ("v2+FX", "HY-S", "HY-L", "HY-LX", "HY-G", "HY-L+v2", "HY-S+v2")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def cached(name):
    p = os.path.join(ev.CACHE_DIR, name)
    return pd.read_pickle(p) if os.path.exists(p) else None


# ---------------------------------------------------------------------------------------
def forecast():
    say("=== Ideas 2 and 5: forecast (ratio; diff vs v2 ± std, P(better)) ===")
    J, T = cached("r8_fc__both_weeks_jit.pkl"), cached("r8_fc__testweek.pkl")
    v2J = cached("v2__both_weeks_jit__fold_full__s0.pkl").holes.set_index("id").pred
    v2T = cached("v2__testweek__fold_full__s0.pkl").holes.set_index("id").pred
    for df, ref in ((J, v2J), (T, v2T)):
        d = np.abs(df.v2.values - ref.reindex(df.id).values).max()
        say(f"sanity: refitted v2 vs cached v2, max |diff| = {d:.2e} on {len(df)} holes")
        for a, b in (("HY-L", "v2"), ("HY-S", "v2")):
            df[f"{a}+{b}"] = 0.5 * df[a] + 0.5 * df[b]
    say(f"AR(1) residual coefficient phi chosen per fold (grid 0.80-1.0): J {sorted(J.phi.unique())}, T {sorted(T.phi.unique())}")
    J["w"] = St.fb_weights(J)
    real = St.real_phase_shares()
    for lay in ("Fri", "Sat"):
        g = J[J.layout == lay]
        bench = St.phase_bin(g).value_counts(normalize=True)
        say(f"FB weights {lay}: " + "  ".join(f"{b}: real {real[lay].get(b, 0):.2f} / J {bench.get(b, 0):.2f}"
                                             for b in sorted(bench.index.union(pd.Index(list(real[lay]))), key=lambda s: float(s.split(',')[0][1:]))))
    checks = {}
    say("\n-- the checks (v2's own ratio first)")
    for lay in ("Sat", "Fri"):
        gJ = J[J.layout == lay]
        gJe = gJ[gJ.unit != "cam_E"]
        gT = T[T.layout == lay]
        cols = {"FB": (gJ, gJ.w.values), "FB-noE": (gJe, gJe.w.values), "J raw": (gJ, None), "T": (gT, None)}
        say(f"\n{lay}: v2 " + "  ".join(f"{k} {St.ratio(d, 'v2', w):.3f}" for k, (d, w) in cols.items()))
        for c in FC:
            ps = {k: St.paired(d, c, "v2", w) for k, (d, w) in cols.items()}
            checks[(lay, c)] = ps
            say(f"  {c:8s} " + "  ".join(f"{k} {St.fmt(p)}" for k, p in ps.items()))
    say("\nAcceptance (forecast): FB-Sat AND FB-noE-Sat better than v2; no clear harm on FB-Fri, T-Sat, T-Fri;"
        " upload bar: FB-Sat gain >= 0.02 and FB-Fri not worse")
    pred = {"v2+FX": "better", "HY-S": "worse", "HY-L": "about equal", "HY-LX": "as v2+FX", "HY-G": "about equal (T worse)",
            "HY-L+v2": "slightly better", "HY-S+v2": "about equal or worse"}
    for c in FC:
        sat, fri = checks[("Sat", c)], checks[("Fri", c)]
        better = sat["FB"][1] < 0 and sat["FB-noE"][1] < 0
        harms = [n for n, p in (("FB-Fri", fri["FB"]), ("T-Sat", sat["T"]), ("T-Fri", fri["T"])) if St.harm(p)]
        bar = sat["FB"][1] <= -0.02 and fri["FB"][1] <= 0
        say(f"  {c:8s} predicted {pred[c]:22s} FB-Sat {sat['FB'][1]:+.3f}, noE {sat['FB-noE'][1]:+.3f}; "
            f"condition 2 {'met' if better else 'NOT met'}; harm: {', '.join(harms) or 'none'}; upload bar {'met' if bar else 'not met'}")
    say("\n-- FB by phase bin (Saturday; weighted share of the reference error and ratio)")
    g = J[J.layout == "Sat"].copy()
    g["bin"] = St.phase_bin(g)
    for b, q in g.groupby("bin"):
        sh = (q.w * np.abs(q.y - q.ref_score)).sum() / (g.w * np.abs(g.y - g.ref_score)).sum()
        say(f"  {b:10s} share {sh:.2f}  " + "  ".join(f"{c} {St.ratio(q, c, q.w):.3f}" for c in ("v2", "v2+FX", "HY-S", "HY-L", "HY-L+v2")))
    say("\n-- per target day (raw J ratio)")
    for r, q in J.groupby(J.recording.str.replace(r"[+-]\d+$", "", regex=True)):
        say(f"  {r:20s} " + "  ".join(f"{c} {St.ratio(q, c):.3f}" for c in ("v2", "v2+FX", "HY-S", "HY-L", "HY-LX", "HY-L+v2")))
    return J, T


# ---------------------------------------------------------------------------------------
def hidden():
    say("\n=== Idea 1: hidden from the same-week relation (J bench; diff vs H6 ± std, P(better)) ===")
    B = cached("r8_sw__both_weeks_jit.pkl")
    if B is None:
        B = S.bench()
        B.to_pickle(os.path.join(ev.CACHE_DIR, "r8_sw__both_weeks_jit.pkl"))
    res = {}
    for lay in ("Sat", "Fri"):
        g = B[B.layout == lay]
        say(f"{lay}: v2 {St.ratio(g, 'v2'):.3f}  H6 {St.ratio(g, 'H6'):.3f}; SW applies to {g.sw_used.mean():.0%} of the holes "
            f"({g.in_win.mean():.0%} in a Jumu'ah window)")
        for v in S.VARIANTS:
            res[(lay, v)] = St.paired(g, v, "H6")
            say(f"  {v}  {St.fmt(res[(lay, v)])}")
        for (r, u), q in g.groupby([g.recording.str.replace(r"[+-]\d+$", "", regex=True), "unit"]):
            say(f"    {r} {u} n={len(q):4d}  level truth/H6 {q.y.sum() / q.H6.sum():.3f}  SW-F/H6 {q['SW-F'].sum() / q.H6.sum():.3f}"
                f"  SW-D/H6 {q['SW-D'].sum() / q.H6.sum():.3f}   ratio H6 {St.ratio(q, 'H6'):.3f}  SW-F {St.ratio(q, 'SW-F'):.3f}"
                f"  SW-D {St.ratio(q, 'SW-D'):.3f}  SW-M {St.ratio(q, 'SW-M'):.3f}")
    say("Acceptance (hidden): J-Sat better than H6; no clear harm on J-Fri")
    for v in S.VARIANTS:
        sat, fri = res[("Sat", v)], res[("Fri", v)]
        say(f"  {v}: J-Sat {sat[1]:+.3f} -> condition 2 {'met' if sat[1] < 0 else 'NOT met'}; "
            f"J-Fri harm {'YES' if St.harm(fri) else 'no'}")
    R = cached("r8_sw__real.pkl")
    if R is not None:
        say("\n-- real test: the same-week level reading (no truth)")
        for (r, u), q in R.groupby(["recording", "unit"]):
            say(f"  {r} {u}: k_day (median SW-F/H6) {q.k_day.iloc[0]:.3f}; sum SW-F/H6 {q['SW-F'].sum() / q.H6.sum():.3f}; "
                f"H6/v2 {q.H6.sum() / q.v2.sum():.3f}; => SW vs v2: median {q.k_day.iloc[0] * q.H6.sum() / q.v2.sum():.3f}, "
                f"sum {q['SW-F'].sum() / q.v2.sum():.3f}")
    return B


# ---------------------------------------------------------------------------------------
def missing():
    say("\n=== Idea 4: missing, gating group's half (diff vs M4 or M4AEF ± std, P(better)) ===")
    for code, design in (("T", "testweek"), ("J", "both_weeks_jit")):
        h = M.bench(design)
        for lay in ("Sat", "Fri"):
            g = h[h.layout == lay]
            gate_err = (np.abs(g.y - g.ref_score) * g.no_partner).sum() / np.abs(g.y - g.ref_score).sum()
            say(f"{code}-{lay}: M4 {St.ratio(g, 'M4'):.3f}  M4AEF {St.ratio(g, 'M4AEF'):.3f}  v2 {St.ratio(g, 'v2'):.3f}  "
                f"group {St.ratio(g, 'group'):.3f}; gated holes {g.no_partner.mean():.0%} (reference error {gate_err:.0%})")
            say(f"   M4G vs M4         {St.fmt(St.paired(g, 'M4G', 'M4'))}")
            say(f"   M4AEF-G vs M4AEF  {St.fmt(St.paired(g, 'M4AEF-G', 'M4AEF'))}")
            say(f"   M4AEF vs M4       {St.fmt(St.paired(g, 'M4AEF', 'M4'))}")
            cdh = g.unit.isin(["cam_C", "cam_D", "cam_H"])
            for name, sel in (("C/D/H (never a strong partner)", cdh), ("A/E/F/B/G with no partner released", ~cdh & g.no_partner)):
                q = g[sel]
                if len(q):
                    sh = np.abs(q.y - q.ref_score).sum() / np.abs(g.y - g.ref_score).sum()
                    say(f"     {name}: n={len(q)}, reference-error share {sh:.2f}; M4 {St.ratio(q, 'M4'):.3f} -> M4G {St.ratio(q, 'M4G'):.3f}")
    r = M.real()
    for lay, rec in ev.LAYOUTS.items():
        q = r[(r.recording == rec) & r.unit.isin(ev.SCORED_UNITS)]
        say(f"real {lay}: {len(q)} missing holes, gated {int(q.no_partner.sum())}: {q[q.no_partner].unit.value_counts().to_dict()}")


if __name__ == "__main__":
    forecast()
    hidden()
    missing()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
