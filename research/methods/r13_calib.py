"""
Round 13, step 2: how wrong is the bench on a real test day? (reports/round_13_designs.md, section 2)

A. board-derived Friday ratio per kind (probe chain), B. change calibration (board change vs bench change, per
kind), C. level calibration of the current best file, D. the Saturday estimate per candidate (computed in
r13_files.py from these numbers). Bench numbers: round 11 references, recomputed from cached bench runs.
Output: reports/figures/round13_calib.txt, cache/r13_calib.pkl
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_calib.txt")
_buf = io.StringIO()
PUB = {"v1": 0.900, "v2": 0.776, "v1g": 0.895, "v2g": 0.797, "v2g_fcv1": 0.866, "v2g_fcpc": 0.917, "friB": 0.769,
       "r5hf": 0.790, "r5full": 0.782, "r5h6friB": 0.760, "r6m4": 0.761, "r10": 0.759, "p2": 0.750, "r12b": 0.754}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def cache(n):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, n))


def holes(res_or_df):
    h = res_or_df.holes if hasattr(res_or_df, "holes") else res_or_df
    return ev.rescore(h)


def ratio(h, kind, lay, pred=None):
    g = h[(h.kind == kind) & (h.layout == lay)]
    p = g.pred if pred is None else pred.reindex(g.id).values
    return float(np.abs(g.y - p).sum() / np.abs(g.y - ev._ref_col(g)).sum())


def with_pred(h, kind, s, cond=None):
    """Copy of h with `pred` of `kind` rows (optionally only rows where cond) replaced from Series id -> value."""
    h = h.copy()
    m = (h.kind == kind).values & (np.ones(len(h), bool) if cond is None else cond(h))
    v = s.reindex(h.id[m]).values
    assert np.isfinite(v).all(), "ids do not match"
    h.loc[m, "pred"] = v
    return h


def main():
    say("# Round 13 step 2: bench vs board (Friday), per kind")
    # ---------------------------------------------------------------- A: board-derived Friday ratios
    F = {"v1": 1.00}
    F["v2"] = F["v1"] + (PUB["v2g"] - PUB["v2g_fcv1"]) * 4
    F["prayercurve"] = F["v2"] + (PUB["v2g_fcpc"] - PUB["v2g"]) * 4
    F["COMB"] = F["v2"] + (PUB["r12b"] - PUB["p2"]) * 4
    M = {"v1": 0.76}
    M["v1group"] = M["v1"] + (PUB["v1g"] - PUB["v1"]) * 4
    M["v2"] = M["v1group"] - (PUB["v2g"] - PUB["v2"]) * 4
    M["M4"] = M["v2"] + (PUB["r6m4"] - PUB["r5h6friB"]) * 4
    M["CDH"] = M["M4"] + (PUB["r10"] - PUB["r6m4"]) * 4
    HH_v2 = 4 * PUB["v2"] - F["v2"] - M["v2"]
    HH_cur = 4 * PUB["p2"] - F["v2"] - M["CDH"]
    say("\n## A. board-derived Friday ratios (each change +-0.004 from rounding)")
    say("   forecast: " + "  ".join(f"{k} {v:.3f}" for k, v in F.items()))
    say("   missing : " + "  ".join(f"{k} {v:.3f}" for k, v in M.items()))
    say(f"   hidden + hidden-future: v2 file {HH_v2:.3f}; current best file (0.750) {HH_cur:.3f}")

    # ---------------------------------------------------------------- bench results
    v2J, v2T = holes(cache("v2__both_weeks_jit__fold_full__s0.pkl")), holes(cache("v2__testweek__fold_full__s0.pkl"))
    v1J = holes(cache("v1__both_weeks_jit__fold_full__s0.pkl"))
    pcJ = holes(cache("prayercurve_strict__both_weeks_jit__fold_full__s0.pkl"))
    pcT = holes(cache("prayercurve_strict__testweek__fold_full__s0.pkl"))
    gJ = holes(cache("miss_group__both_weeks_jit__fold_full__s0.pkl"))
    gT = holes(cache("miss_group__testweek__fold_full__s0.pkl"))
    Rb, logs, R5T, _ = cache("r5_bench.pkl")
    MS = cache("r9_parts.pkl")["MS"]
    P12 = cache("r12_parts_followup.pkl")
    from methods import r6_bench_files as BF
    rows = []

    def add(kind, change, board, bench_vals):
        for b, d in bench_vals.items():
            rows.append(dict(kind=kind, change=change, bench=b, board=board, pred=d, bias=board - d))

    # forecast
    add("forecast", "v1 -> v2", F["v2"] - F["v1"], {"J-Fri": ratio(v2J, "forecast", "Fri") - ratio(v1J, "forecast", "Fri")})
    add("forecast", "v2 -> prayer curve", F["prayercurve"] - F["v2"],
        {"J-Fri": ratio(pcJ, "forecast", "Fri") - ratio(v2J, "forecast", "Fri"),
         "T-Fri": ratio(pcT, "forecast", "Fri") - ratio(v2T, "forecast", "Fri")})
    cb = {}
    for b, key in (("J-Fri", "J"), ("T-Fri", "T"), ("FBR+-Fri", "D")):
        q = P12[key][P12[key].layout == "Fri"]
        if key == "D":
            from methods import r9_fbench as FB
            q = q.assign(train="rich")
            w, _ = FB.fbr_weights(q)
        else:
            w = np.ones(len(q))
        r = lambda c: float(np.sum(w * np.abs(q.y - q[c])) / np.sum(w * np.abs(q.y - q.ref_score)))  # noqa: E731
        cb[b] = r("COMB") - r("v2")
    add("forecast", "v2 -> COMB", F["COMB"] - F["v2"], cb)
    # missing
    v2m = lambda h: h[(h.kind == "missing")].set_index("id").pred  # noqa: E731
    add("missing", "v1 -> group", M["v1group"] - M["v1"], {"J-Fri": ratio(gJ, "missing", "Fri") - ratio(v1J, "missing", "Fri")})
    add("missing", "v2 -> group", M["v1group"] - M["v2"],
        {"J-Fri": ratio(gJ, "missing", "Fri") - ratio(v2J, "missing", "Fri"),
         "T-Fri": ratio(gT, "missing", "Fri") - ratio(v2T, "missing", "Fri")})
    m4J = 0.5 * v2m(v2J) + 0.5 * v2m(gJ).reindex(v2m(v2J).index)
    m4T = 0.5 * v2m(v2T) + 0.5 * v2m(gT).reindex(v2m(v2T).index)
    add("missing", "v2 -> M4", M["M4"] - M["v2"],
        {"J-Fri": ratio(v2J, "missing", "Fri", m4J) - ratio(v2J, "missing", "Fri"),
         "T-Fri": ratio(v2T, "missing", "Fri", m4T) - ratio(v2T, "missing", "Fri")})
    cdhT, cdhJ = MS["T"].set_index("id")["M-CDH"], MS["J"].set_index("id")["M-CDH"]
    add("missing", "M4 -> CDH", M["CDH"] - M["M4"],
        {"J-Fri": ratio(v2J, "missing", "Fri", cdhJ) - ratio(v2J, "missing", "Fri", m4J),
         "T-Fri": ratio(v2T, "missing", "Fri", cdhT) - ratio(v2T, "missing", "Fri", m4T)})
    # hidden
    for b, R, h0 in (("J-Fri", Rb, v2J), ("T-Fri", R5T, v2T)):
        H6 = holes(R["r4:blend prayer + v2"])
        hv = h0.set_index("id").pred
        d_h6 = ratio(H6, "hidden", "Fri") - ratio(h0, "hidden", "Fri")
        rows_h6 = {b: d_h6}
        add("hidden", "v2 -> H6", (PUB["r5full"] - PUB["r5hf"]) * 4, rows_h6)
        c2 = holes(R["C2"])
        add("hidden-future", "v2 -> C2", (PUB["r5hf"] - PUB["v2"]) * 4,
            {b: ratio(c2, "hidden-future", "Fri") - ratio(h0, "hidden-future", "Fri")})
    # Friday B factor (recipe, as rounds 5-6 benched it) on v2's hidden
    L = BF.l1_factors(logs)
    x = v2J.copy()
    for rec in x.recording[x.layout == "Fri"].unique():
        m = ((x.recording == rec) & (x.kind == "hidden") & (x.unit == "cam_B")).values
        x.loc[m, "pred"] *= L[(rec, "cam_B")][0]
    add("hidden", "v2 -> Friday B factor", (PUB["friB"] - PUB["v2"]) * 4,
        {"J-Fri": ratio(x, "hidden", "Fri") - ratio(v2J, "hidden", "Fri")})
    # LV-CL on Friday (the round 11 P2 bench)
    from methods import r11_files as F11
    RR = F11.r10_benches()
    add("hidden", "-> LV-CL on Friday", (PUB["p2"] - PUB["r10"]) * 4,
        {"J-Fri": RR["probe_r11_lvcl_fri.csv"].table.loc["Fri", "hidden"] - RR["sub_r10_combined.csv"].table.loc["Fri", "hidden"]})
    HT = cache("r10_parts.pkl")["HT"]
    if "LV-CL" in HT:
        ht = HT[HT.layout == "Fri"]
        ht = ev.rescore(ht.assign(pred=ht["H6"]))
        r6 = np.abs(ht.y - ht.H6).sum() / np.abs(ht.y - ht.ref_score).sum()
        rl = np.abs(ht.y - ht["LV-CL"]).sum() / np.abs(ht.y - ht.ref_score).sum()
        add("hidden", "-> LV-CL on Friday", (PUB["p2"] - PUB["r10"]) * 4, {"T-Fri (D hidden)": rl - r6})
    T = pd.DataFrame(rows)
    say("\n## B. change calibration: board change vs bench prediction of the Friday kind ratio")
    say(T.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    say("\n   per kind and bench of record (forecast T-Fri, missing T-Fri, hidden / HF J-Fri):")
    rec_b = {"forecast": "T-Fri", "missing": "T-Fri", "hidden": "J-Fri", "hidden-future": "J-Fri"}
    summ = {}
    for k, g in T.groupby("kind"):
        g2 = g[g.bench == rec_b[k]]
        if not len(g2):
            g2 = g
        sign = np.mean(np.sign(g2.board) == np.sign(g2.pred))
        summ[k] = dict(n=len(g2), bias=float(g2.bias.mean()), spread=float(g2.bias.abs().max()), sign=float(sign),
                       ratio=float(np.sum(g2.board * g2.pred) / np.sum(g2.pred ** 2)) if np.sum(g2.pred ** 2) > 0 else np.nan)
        say(f"   {k:14s} n {len(g2)}: mean bias {summ[k]['bias']:+.3f}, largest |bias| {summ[k]['spread']:.3f}, "
            f"sign right {sign:.0%}, board/bench slope {summ[k]['ratio']:+.2f}")
    # ---------------------------------------------------------------- C: level calibration of the 0.750 file
    tP2 = RR["probe_r11_lvcl_fri.csv"].table
    lev = dict(forecast=F["v2"] - tP2.loc["Fri", "forecast"], missing=M["CDH"] - tP2.loc["Fri", "missing"],
               hhf=HH_cur - tP2.loc["Fri", "hidden"] - tP2.loc["Fri", "hidden-future"])
    say("\n## C. level calibration of the current best file (probe_r11_lvcl_fri, public 0.750), Friday")
    say(f"   forecast: board {F['v2']:.3f} vs bench (T-Fri) {tP2.loc['Fri', 'forecast']:.3f} -> correction {lev['forecast']:+.3f}")
    say(f"   missing : board {M['CDH']:.3f} vs bench (T-Fri) {tP2.loc['Fri', 'missing']:.3f} -> correction {lev['missing']:+.3f}")
    say(f"   hidden + hidden-future: board {HH_cur:.3f} vs bench (J-Fri) {tP2.loc['Fri', 'hidden'] + tP2.loc['Fri', 'hidden-future']:.3f} "
        f"-> correction {lev['hhf']:+.3f}")
    say(f"   total: public 0.750 vs bench {tP2.loc['Fri', 'score']:.4f} -> {0.750 - tP2.loc['Fri', 'score']:+.4f} on the score")
    # level calibration of the forecast methods (is the forecast correction stable?)
    say("   forecast level per method (board - T-Fri bench): "
        f"v2 {F['v2'] - ratio(v2T, 'forecast', 'Fri'):+.3f}, prayer curve {F['prayercurve'] - ratio(pcT, 'forecast', 'Fri'):+.3f}, "
        f"COMB {F['COMB'] - (ratio(v2T, 'forecast', 'Fri') + cb['T-Fri']):+.3f}; (J-Fri) v1 {F['v1'] - ratio(v1J, 'forecast', 'Fri'):+.3f}, "
        f"v2 {F['v2'] - ratio(v2J, 'forecast', 'Fri'):+.3f}, prayer curve {F['prayercurve'] - ratio(pcJ, 'forecast', 'Fri'):+.3f}")
    say("   missing level per method (board - T-Fri bench): "
        f"v2 {M['v2'] - ratio(v2T, 'missing', 'Fri'):+.3f}, group (v1 file) {M['v1group'] - ratio(gT, 'missing', 'Fri'):+.3f}, "
        f"M4 {M['M4'] - ratio(v2T, 'missing', 'Fri', m4T):+.3f}, CDH {M['CDH'] - ratio(v2T, 'missing', 'Fri', cdhT):+.3f}")
    pd.to_pickle(dict(F=F, M=M, HH_cur=HH_cur, changes=T, summ=summ, lev=lev), os.path.join(ev.CACHE_DIR, "r13_calib.pkl"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
