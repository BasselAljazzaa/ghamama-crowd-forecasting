"""Round 18 Task B (reports/round_18_designs.md, section 2): feasibility of probe 2 (camera D on Friday Sep 18, scored as if
hidden). No file is built here. Steps 1-4 of the designs; gate G1-G3.

Reads: the hole layout and released rows of the test (load_data), the safe pick's file values, and the cached test-week
bench cache/r16_bench__testweek.pkl (HT-D18 = D hidden on Fri 18 at its released minutes, column LV = our current hidden
method, v2; T-Fri forecast / missing / hidden-future rows). Nothing is uploaded.
Output: reports/figures/round18_feas.txt, cache/r18_feas.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to, gaps_of, FRI  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round18_feas.txt")
N_SIM = 4000
LO, HI = 0.97, 1.07


def runs(df, keys):
    """Split rows into runs of consecutive minutes within keys; list of index arrays (sorted by minute)."""
    out = []
    for _, g in df.sort_values(keys + ["minute_of_day"]).groupby(keys):
        m = g.minute_of_day.values
        cut = np.flatnonzero(np.diff(m) != 1) + 1
        out += [g.index.values[ix] for ix in np.split(np.arange(len(g)), cut)]
    return out


def resample(path, n):
    path = np.asarray(path, float)
    if len(path) == n:
        return path
    return np.interp(np.linspace(0, len(path) - 1, n), np.arange(len(path)), path)


def kstar(y, p):
    from methods import r15_median as M
    p = np.clip(np.asarray(p, float), 0.5, None)
    return float(M.wmedian(np.clip(y, 0, None) / p, p))


def main():
    lines = []
    say = say_to(lines)
    rng = np.random.default_rng(18)
    full, rel, holes = ev.load_data()
    safe = pd.read_csv(os.path.join(ev.ROOT, "submissions", "sub_r14_fri_jumua.csv")).set_index("id").people
    H = holes[(holes.recording == FRI) & holes.unit.isin(ev.SCORED_UNITS)].copy()
    H["safe"] = safe.reindex(H.id).values
    D = H[H.unit == "cam_D"]
    say("# Round 18 Task B: probe 2 feasibility (camera D on Friday 18 scored as if hidden)")
    say("\n## 1. Friday rows (cameras A-H)")
    for k in ev.KINDS:
        say(f"   {k:14s} all {int((H.kind == k).sum()):4d}   cam_D {int((D.kind == k).sum()):4d}")
    gp = gaps_of(holes[(holes.recording == FRI) & (holes.unit == "cam_D")])
    say("   D missing gaps: " + ", ".join(f"{int(a) // 60:02d}:{int(a) % 60:02d}-{int(e) // 60:02d}:{int(e) % 60:02d} ({n})"
                                         for a, e, n in zip(gp.a, gp.e, gp.n)))
    say(f"   D forecast cycles: {D[D.kind == 'forecast'].now_minute_of_day.nunique()}")

    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r16_bench__testweek.pkl"))["df"]
    T = T[T.layout == "Fri"]
    # ------------------------------------------------------------------ 2. missing part
    say("\n## 2. Missing part (26 rows): the current hidden-D method (HT-D18 column LV, anchor-only because B is hidden on Friday)")
    ht = T[(T.kind == "hidden") & (T.unit == "cam_D")].groupby("minute_of_day")[["LV", "v2", "y"]].mean()
    Dm = D[D.kind == "missing"].copy()
    Dm["m"] = np.interp(Dm.minute_of_day.values, ht.index.values, ht.LV.values)
    Dm["y0"] = Dm.reference.values
    Vd = rel[FRI].values[:, ev.UI["cam_D"]]
    near = []
    for a, e in zip(gp.a, gp.e):
        w = [t for t in range(int(a) - 15, int(e) + 16) if np.isfinite(Vd[t]) and t in ht.index]
        near += w
    near = ht.loc[sorted(set(near))]
    say(f"   level of the method vs D's truth on the released minutes next to the gaps (+-15 min, {len(near)} min): "
        f"k* (MAE-best factor on LV) {kstar(near.y.values, near.LV.values):.3f}; mean LV / mean y {near.LV.mean() / near.y.mean():.3f}")
    say(f"   same on all 777 HT-D18 minutes (round 17 I3 a): k* {kstar(ht.y.values, ht.LV.values):.3f}")
    say(f"   the 26 gap rows: mean interpolated truth {Dm.y0.mean():.1f}, method {Dm.m.mean():.1f} (ratio {Dm.m.mean() / Dm.y0.mean():.3f}); "
        f"safe pick (v2's missing on D, CDH rule) {Dm.safe.mean():.1f}")
    # within-gap deviations of the truth from the straight line: T-Fri simulated gaps, relative to the reference
    Tm = T[(T.kind == "missing")].copy()
    Tm = Tm[Tm.reference > 1]
    Tm["r"] = (Tm.y - Tm.reference) / Tm.reference
    gaps = [Tm.loc[ix, "r"].values for ix in runs(Tm, ["recording", "unit"])]
    rel_m = float(np.abs(Tm.y - Tm.reference).sum() / Tm.reference.sum())
    Hm = H[H.kind == "missing"]
    den_nonD = rel_m * float(Hm[Hm.unit != "cam_D"].reference.sum())
    say(f"   T-Fri missing: {len(gaps)} simulated gaps; relative reference error {rel_m:.3f} -> estimated Friday denominator "
        f"(non-D rows) {den_nonD:.0f} people")
    gid = np.concatenate([[i] * n for i, n in enumerate(gp.n)])
    sims = []
    for _ in range(N_SIM):
        y = Dm.y0.values.copy()
        for i, n in enumerate(gp.n):
            y[gid == i] *= 1 + resample(gaps[rng.integers(len(gaps))], int(n))
        den = den_nonD + np.abs(y - Dm.y0.values).sum()
        lo = np.abs(y - LO * Dm.m.values).sum()
        hi = np.abs(y - HI * Dm.m.values).sum()
        cur = np.abs(y - Dm.safe.values).sum()
        sims.append(((hi - lo) / (4 * den), (lo - cur) / (4 * den), (hi - cur) / (4 * den)))
    S = np.array(sims)
    say(f"   delta = score(x{HI}) - score(x{LO}): expected {S[:, 0].mean():+.4f}, 5-95% {np.quantile(S[:, 0], .05):+.4f} .. "
        f"{np.quantile(S[:, 0], .95):+.4f}; sign flips in {np.mean(np.sign(S[:, 0]) != np.sign(np.median(S[:, 0]))):.1%} of truths")
    say(f"   public score change vs the safe pick: x{LO} {S[:, 1].mean():+.4f}, x{HI} {S[:, 2].mean():+.4f}")
    res = dict(miss=S)

    # ------------------------------------------------------------------ 3. forecast part
    say("\n## 3. Forecast part (164 rows): the causal hidden-future-D method (T-Fri hidden-future D, v2: method / truth paths)")
    Th = T[(T.kind == "hidden-future") & (T.unit == "cam_D") & (T.y > 0)].copy()
    say(f"   T-Fri hidden-future D: {len(Th)} rows, k* of v2 {kstar(Th.y.values, Th.v2.values):.3f} (round 17 I3: 1.08-1.10)")
    qcyc = [g.set_index("horizon").eval("v2 / y").clip(0.1, 10) for _, g in Th.groupby(["recording", "now_minute_of_day"])]
    Tf = T[(T.kind == "forecast") & (T.v2 > 1)].copy()
    ecyc = [g.set_index("horizon").eval("(y - v2) / v2") for _, g in Tf.groupby(["recording", "unit", "now_minute_of_day"])]
    rel_f = float(np.abs(Tf.y - Tf.reference).sum() / Tf.reference.sum())
    Hf = H[H.kind == "forecast"]
    den_nonD_f = rel_f * float(Hf[Hf.unit != "cam_D"].reference.sum())
    Df = D[D.kind == "forecast"].copy()
    say(f"   T-Fri forecast: relative reference error {rel_f:.3f} -> estimated Friday denominator (non-D rows) {den_nonD_f:.0f}; "
        f"{len(qcyc)} method cycles, {len(ecyc)} forecast-error cycles")
    cyc = Df.now_minute_of_day.values
    hz = Df.horizon.values.astype(int)
    simf = []
    for _ in range(N_SIM):
        y = Df.safe.values.astype(float).copy()
        m = np.empty(len(y))
        for c in np.unique(cyc):
            k = cyc == c
            e = ecyc[rng.integers(len(ecyc))]
            q = qcyc[rng.integers(len(qcyc))]
            y[k] *= 1 + e.reindex(hz[k]).fillna(e.mean()).values
            m[k] = y[k] * q.reindex(hz[k]).fillna(q.mean()).values
        y = np.clip(y, 0, None)
        den = den_nonD_f + np.abs(y - Df.reference.values).sum()
        lo, hi = np.abs(y - LO * m).sum(), np.abs(y - HI * m).sum()
        cur = np.abs(y - Df.safe.values).sum()
        simf.append(((hi - lo) / (4 * den), (lo - cur) / (4 * den), (hi - cur) / (4 * den)))
    F = np.array(simf)
    say(f"   delta = score(x{HI}) - score(x{LO}): expected {F[:, 0].mean():+.4f}, 5-95% {np.quantile(F[:, 0], .05):+.4f} .. "
        f"{np.quantile(F[:, 0], .95):+.4f}; sign flips in {np.mean(np.sign(F[:, 0]) != np.sign(np.median(F[:, 0]))):.1%} of truths")
    say(f"   public score change vs the safe pick: x{LO} {F[:, 1].mean():+.4f}, x{HI} {F[:, 2].mean():+.4f}")
    res["fc"] = F
    say("\n   largest possible |delta| (every row on the same side of both variants: |delta| = 0.10 x sum m / (4 x denominator)):")
    say(f"     missing  {0.10 * Dm.m.sum() / (4 * (den_nonD + rel_m * Dm.y0.sum())):.4f}   "
        f"forecast {0.10 * (Df.safe.sum() / 1.097) / (4 * (den_nonD_f + rel_f * Df.reference.sum())):.4f}   (noise of a difference: 0.001)")

    # ------------------------------------------------------------------ 4. decision value on Saturday
    say("\n## 4. What the lever is worth on Saturday (ratio change / 4 = score change)")
    J = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r16_bench__both_weeks_jit.pkl"))["df"]
    J = ev.rescore(J, ("both_weeks_jit",)) if "ref_score" not in J else J
    for lab, d, kind in (("J-Sat hidden D (bench of record)", J[(J.layout == "Sat")], "hidden"),
                         ("HT-D18 hidden D (test week)", T, "hidden"),
                         ("J-Sat hidden-future D (bench of record)", J[(J.layout == "Sat")], "hidden-future"),
                         ("T-Fri hidden-future D (test week)", T, "hidden-future")):
        q = d[(d.kind == kind) & (d.unit == "cam_D")]
        den = np.abs(q.y - q.ref_score).sum()
        if kind == "hidden":      # the real files differ by a factor on the safe level: v2 x L = safe x L / 0.967
            r = {"safe": np.abs(q.y - q.LV).sum() / den}
            r.update({L: np.abs(q.y - q.LV * L / 0.967).sum() / den for L in (1.04, 1.07)})
            say(f"   {lab:42s} ratio safe {r['safe']:.3f}, safe x 1.04/0.967 {r[1.04]:.3f}, safe x 1.07/0.967 {r[1.07]:.3f}"
                f"  -> score (hedge level) - safe: {(r[1.07] - r['safe']) / 4:+.4f}; (v2 x 1.04) - safe: {(r[1.04] - r['safe']) / 4:+.4f}")
            continue
        else:
            r = {L: np.abs(q.y - q.v2 * L).sum() / den for L in (1.00, 1.04, 1.07)}
        ks = list(r)
        say(f"   {lab:42s} ratio at v2 x {ks[0]:.3f} {r[ks[0]]:.3f}, x {ks[1]:.2f} {r[ks[1]]:.3f}, x {ks[2]:.2f} {r[ks[2]]:.3f}"
            f"  -> score x{ks[2]:.2f} - x{ks[0]:.3f}: {(r[ks[2]] - r[ks[0]]) / 4:+.4f}")
    pd.to_pickle(res, os.path.join(ev.CACHE_DIR, "r18_feas.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
