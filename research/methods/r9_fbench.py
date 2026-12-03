"""
Round 9, idea 2: the realistic forecast bench "FBR" and how existing forecast methods score on it.

FBR = the forecast holes of the J bench (both_weeks_jit) whose target day is trained like the real
test, i.e. learns from fully observed days that cover the whole day (targets Sep 4 @Fri layout,
Sep 5 midday and evening @Sat layout; they learn from the full Sep 11/12 days + released Sep 18/19
rows), post-stratified so that each phase bin (minutes from the last adhan at `now`, round 7/8 bins)
weighs as much as on the real test of that layout. Bins the rich days do not contain cannot be
reweighted; their real share is reported as "uncovered".

Also reported: J-sparse (targets Sep 11/12, trained on the partial Sep 4/5 days), FB (round 8: all J,
post-stratified), T (test-week bench) and the board-derived Friday forecast ratio where one exists.

Output: reports/figures/round9_fbench.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as St  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round9_fbench.txt")
RICH_DAYS = ("2026-09-04", "2026-09-05")
_buf = io.StringIO()

# Friday forecast ratios derived from the public board (prediction_log.csv; round reports):
#   reference 1.000 by definition; starter 1.048 (round 1); v1 1.00 (probe_v2g_forecast_v1: (0.866 - 0.797) x 4
#   + v2's 0.724 = 1.00); v2 0.724; prayer curve 1.20 (probe_v2g_forecast_prayercurve).
BOARD_FRI = {"reference": 1.000, "starter": 1.048, "v1": 1.00, "v2": 0.724, "prayercurve": 1.20}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def _fc(name):
    r = pd.read_pickle(os.path.join(ev.CACHE_DIR, name))
    h = r.holes if hasattr(r, "holes") else r
    h = h[h.kind == "forecast"].copy()
    if "ref_score" not in h:
        h["ref_score"] = h["reference"]
    return h


def load_methods():
    """J and T forecast tables with one column per existing method (ids aligned)."""
    J = _fc("r8_fc__both_weeks_jit.pkl")
    T = _fc("r8_fc__testweek.pkl")
    J["reference"] = J.ref_score
    T["reference"] = T.ref_score
    srcJ = {"v1": "v1__both_weeks_jit__fold_full__s0.pkl", "starter": "starter_r3__both_weeks_jit__fold_full__s0.pkl",
            "prayercurve": "prayercurve_strict__both_weeks_jit__fold_full__s0.pkl",
            "prayercurve_all": "prayercurve_all__both_weeks_jit__fold_full__s0.pkl",
            "v2 s1": "v2__both_weeks_jit__fold_full__s1.pkl", "v2 s2": "v2__both_weeks_jit__fold_full__s2.pkl"}
    srcT = {"starter": "starter_r3__testweek__fold_full__s0.pkl", "prayercurve": "prayercurve_strict__testweek__fold_full__s0.pkl",
            "prayercurve_all": "prayercurve_all__testweek__fold_full__s0.pkl"}
    for df, src in ((J, srcJ), (T, srcT)):
        for k, f in src.items():
            p = _fc(f).set_index("id").pred
            df[k] = p.reindex(df.id).values
    for df, f in ((J, "r7_ts__both_weeks_jit.pkl"), (T, "r7_ts__testweek.pkl")):
        R = pd.read_pickle(os.path.join(ev.CACHE_DIR, f)).set_index("id")
        for c in ("C2", "C2P", "LL", "ARIMA"):
            df["ts:" + c] = R[c].reindex(df.id).values
    J["train"] = np.where(J.day.isin(RICH_DAYS), "rich", "sparse")
    return J, T


def fbr_weights(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Post-stratification of the rich J targets to the real phase shares, per layout.
    Returns weights (0 outside the rich targets) and the real share left uncovered per layout."""
    real = St.real_phase_shares()
    b = St.phase_bin(df)
    w = np.zeros(len(df))
    unc = {}
    for lay in ("Fri", "Sat"):
        m = ((df.layout == lay) & (df.train == "rich")).values
        sh = b[m].value_counts(normalize=True)
        cov = {k: v for k, v in real[lay].items() if k in sh.index}
        tot = sum(cov.values())
        unc[lay] = 1 - tot
        w[m] = [cov.get(x, 0.0) / tot / sh[x] for x in b[m]]
    return w, unc


def main():
    J, T = load_methods()
    J["w_fb"] = St.fb_weights(J)
    J["w_fbr"], unc = fbr_weights(J)
    real = St.real_phase_shares()
    say("# Round 9 realistic forecast bench FBR (J rich-training targets, post-stratified to the real phase mix)")
    for lay in ("Fri", "Sat"):
        g = J[(J.layout == lay) & (J.train == "rich")]
        sh = St.phase_bin(g).value_counts(normalize=True)
        say(f"{lay}: rich targets {sorted(g.recording.str.replace(r'[+-]\\d+$', '', regex=True).unique())}, n={len(g)} holes "
            f"({g.groupby(g.recording.str.replace(r'[+-]\\d+$', '', regex=True)).now_minute_of_day.nunique().to_dict()} nows per copy); "
            f"real share NOT covered by the rich days: {unc[lay]:.0%}")
        say("    bin shares real / rich J: " + "  ".join(f"{k} {real[lay].get(k, 0):.2f}/{sh.get(k, 0):.2f}"
                                                       for k in sorted(set(real[lay]) | set(sh.index), key=lambda s: float(s.split(',')[0][1:]))))
        bins = St.phase_bin(g)
        say(f"    post-adhan (0,15] share after weighting: {g.w_fbr[bins == '(0, 15]'].sum() / g.w_fbr.sum():.2f} "
            f"(real {real[lay].get('(0, 15]', 0):.2f}); independent now cycles (jitter copies share one): "
            f"{(g.groupby(g.recording.str.replace(r'[+-]\d+$', '', regex=True)).now_minute_of_day.nunique() // 5).to_dict()}")
    methods = ["reference", "starter", "v1", "v2", "v2 s1", "v2 s2", "prayercurve", "prayercurve_all", "ts:C2", "ts:C2P",
               "ts:LL", "ts:ARIMA", "HY-L", "v2+FX"]
    say("\n=== forecast ratio per bench (lower is better) ===")
    say(f"{'method':16s} | {'FBR-Fri':>7s} {'FBR-Sat':>7s} | {'Jrich-F':>7s} {'Jrich-S':>7s} | {'Jspar-F':>7s} {'Jspar-S':>7s} | "
        f"{'FB-Fri':>7s} {'FB-Sat':>7s} | {'T-Fri':>6s} {'T-Sat':>6s} | board Fri")
    rows = []
    for m in methods:
        if m not in J or J[m].isna().any():
            continue
        r = {}
        for lay in ("Fri", "Sat"):
            g = J[J.layout == lay]
            rich, spar = g[g.train == "rich"], g[g.train == "sparse"]
            r[f"FBR-{lay}"] = St.ratio(rich, m, rich.w_fbr)
            r[f"Jrich-{lay}"] = St.ratio(rich, m)
            r[f"Jspar-{lay}"] = St.ratio(spar, m)
            r[f"FB-{lay}"] = St.ratio(g, m, g.w_fb)
            t = T[T.layout == lay]
            r[f"T-{lay}"] = St.ratio(t, m) if m in T and T[m].notna().all() else np.nan
        r["board"] = BOARD_FRI.get(m.split(" ")[0] if m.startswith("v2 ") is False else m, np.nan)
        r["method"] = m
        rows.append(r)
        say(f"{m:16s} | {r['FBR-Fri']:7.3f} {r['FBR-Sat']:7.3f} | {r['Jrich-Fri']:7.3f} {r['Jrich-Sat']:7.3f} | "
            f"{r['Jspar-Fri']:7.3f} {r['Jspar-Sat']:7.3f} | {r['FB-Fri']:7.3f} {r['FB-Sat']:7.3f} | {r['T-Fri']:6.3f} {r['T-Sat']:6.3f} | "
            f"{r['board'] if np.isfinite(r['board']) else '':}")
    R = pd.DataFrame(rows).set_index("method")
    B = R[R.board.notna()]
    say("\n=== which bench tracks the board? (Friday forecast; methods with a board reading: "
        + ", ".join(B.index) + ")")
    for col in ("FBR-Fri", "Jrich-Fri", "Jspar-Fri", "FB-Fri", "T-Fri"):
        x = B[col].values
        y = B.board.values
        ok = np.isfinite(x)
        if ok.sum() < 3:
            continue
        rk = pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank())
        say(f"  {col:9s}: mean |bench - board| {np.mean(np.abs(x[ok] - y[ok])):.3f}; rank corr {rk:+.2f}; "
            + "  ".join(f"{m} {a:.2f}/{b:.2f}" for m, a, b in zip(B.index[ok], x[ok], y[ok])))
    # bootstrap uncertainty of v2 on FBR
    for lay in ("Fri", "Sat"):
        g = J[(J.layout == lay) & (J.train == "rich")]
        D = St.boot(g, ["v2"], g.w_fbr.values)["v2"]
        say(f"  v2 FBR-{lay}: {St.ratio(g, 'v2', g.w_fbr):.3f} ± {D.std():.3f} (bootstrap over now cycles; "
            f"{g.groupby(g.recording.str.replace(r'[+-]\\d+$', '', regex=True)).cycle.nunique().sum()} cycles)")
    J.to_pickle(os.path.join(ev.CACHE_DIR, "r9_fbench_J.pkl"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
    return J, T


if __name__ == "__main__":
    main()
