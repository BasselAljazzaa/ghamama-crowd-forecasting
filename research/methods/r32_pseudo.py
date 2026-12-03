"""
Round 32 section 2: in-day pseudo-forecast calibration from rows BEFORE `now` only -- feasibility first.

For each target day of a bench, v2 is run on PSEUDO forecast holes inside the released blocks (pseudo-now = block start
+ 10, + 13, ... leaving >= 5 released minutes after; horizons up to 15 inside the block; the view truncated at the
pseudo-now by the harness), and on the day's real forecast holes (with truth). A real cycle with `now` = n may use the
pseudo-holes whose target minutes are <= n (blocks ending before n, and the current block up to n).
Per camera group (AEF, CH, BDG): bias = mean log(y / v2); amplitude alpha = least-squares slope of log(y / last) on
log(v2 / last). Correlations of the "before n" values with the cycle-n values, and the shrunk correction
  pred = last x exp(alpha_hat x m) x exp(bias_hat), alpha_hat = 1 + (alpha_pre - 1) w, bias_hat = bias_pre w,
  w = N / (N + N0) (N = pseudo rows of the group before n, N0 = 200).
J: new runs (cache/r32/pseudo/J_<i>.pkl). TL: the TL rows of earlier blocks ARE real-geometry pseudo-holes known at n
(cache/r28/tl_table.pkl). Output: reports/figures/round32_pseudo.txt.   python methods/r32_pseudo.py run | table
"""
from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r32", "pseudo")
assert os.path.abspath(OUT).startswith(ev.ROOT)
GROUP = {"cam_A": "AEF", "cam_E": "AEF", "cam_F": "AEF", "cam_C": "CH", "cam_H": "CH", "cam_B": "BDG", "cam_D": "BDG", "cam_G": "BDG"}
N0 = 200


def pseudo_holes(t):
    V = t.view.values
    rows = []
    for bi, b in enumerate(ev.released_blocks(t.view)):
        s0, e0 = int(b[0]), int(b[-1])
        for p in range(s0 + 10, e0 - 4, 3):
            for u in ev.SCORED_UNITS:
                j = ev.UI[u]
                last = ev.last_value(V[:, j], p, ev.FORECAST_MAX_AGE)[0]
                if not np.isfinite(last):
                    continue
                for m in range(p + 1, min(p + 15, e0) + 1):
                    if np.isfinite(V[m, j]):
                        rows.append((u, m, "forecast", p, m - p, bi, float(V[m, j]), last))
    h = pd.DataFrame(rows, columns=["unit", "minute_of_day", "kind", "now_minute_of_day", "horizon", "cycle", "y", "reference"])
    h["recording"], h["day"], h["weekday"], h["layout"] = t.view.name, t.view.day, t.view.weekday, t.layout
    h["id"] = "P_" + h.unit + "_" + h.now_minute_of_day.astype(str) + "_" + h.minute_of_day.astype(str)
    return h


def job(i):
    path = os.path.join(OUT, f"J_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = ev.build_folds("both_weeks_jit")[i]
    a = V2Algorithm(0).fit(f.train)
    out = []
    for t in f.targets:
        P = pseudo_holes(t)
        tp = ev.Target(t.view, t.truth, P[ev.HOLE_COLUMNS].reset_index(drop=True), t.layout)
        P["v2"] = ev.predict_target(a, tp)
        P["type"] = "pseudo"
        R = t.holes[(t.holes.kind == "forecast") & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if "ref_score" not in R:
            R["ref_score"] = R.reference
        R = R.reset_index(drop=True)
        R["v2"] = ev.predict_target(a, ev.Target(t.view, t.truth, R, t.layout, t.sources, t.rankings))
        R["type"] = "real"
        R["reference"] = R.ref_score
        out.append(pd.concat([P, R[P.columns.intersection(R.columns).tolist() + ["ref_score"]]], ignore_index=True)
                   .assign(fold=f.name, target=t.view.name))
    df = pd.concat(out, ignore_index=True)
    df.to_pickle(path)
    return path, time.time() - t0


def run(workers=5):
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, range(10)):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def stats(q):
    lg = lambda x: np.log(np.clip(x, .5, None))
    r = lg(q.y) - lg(q.reference)
    m = lg(q.v2) - lg(q.reference)
    bias = float((lg(q.y) - lg(q.v2)).mean())
    den = float((m * m).sum())
    alpha = float((r * m).sum() / den) if den > 1e-6 else np.nan
    return bias, alpha, len(q)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def analyse(D, bench):
    """D: rows with target, type (pseudo/real), unit, now_minute_of_day, minute_of_day, y, v2, reference (+ ref_score)."""
    D = D[D.unit.isin(GROUP)].copy()
    D["g"] = D.unit.map(GROUP)
    pairs, corr_rows = [], []
    R = D[D.type == "real"].copy()
    R["pred"] = R.v2
    for (tg, n, g), q in R.groupby(["target", "now_minute_of_day", "g"]):
        P = D[(D.type == "pseudo") & (D.target == tg) & (D.g == g) & (D.minute_of_day <= n)]
        if len(P) < 30 or len(q) < 10:
            continue
        bp, ap, N = stats(P)
        bn, an, _ = stats(q)
        corr_rows.append((tg, n, g, bp, ap, N, bn, an))
        w = N / (N + N0)
        ah = 1 + (np.clip(ap, 0, 2) - 1) * w if np.isfinite(ap) else 1.0
        bh = bp * w
        lg = lambda x: np.log(np.clip(x, .5, None))
        m = lg(q.v2) - lg(q.reference)
        R.loc[q.index, "pred"] = np.exp(lg(q.reference) + ah * m + bh)
        R.loc[q.index, "pred_a"] = np.exp(lg(q.reference) + ah * m)
        R.loc[q.index, "pred_b"] = np.exp(lg(q.v2) + bh)
    C = pd.DataFrame(corr_rows, columns=["target", "now", "g", "bias_pre", "alpha_pre", "N", "bias_n", "alpha_n"])
    for c in ("pred_a", "pred_b"):
        R[c] = R[c].fillna(R.v2)
    return C, R


def table():
    lines = ["# Round 32: in-day pseudo-hole calibration. Correlation of v2's error statistics BEFORE n with those of cycle n"
             " (same day, same camera group); then the shrunk correction (N0 = 200) on the real cycles"]
    parts = {}
    J = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "J_*.pkl")))], ignore_index=True)
    J["day"] = J.target.str[:8]
    parts["J"] = J
    TL = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl"))
    TL = TL[TL.kind == "forecast"].rename(columns={"recording": "target"}).copy()
    # TL: pseudo = the same fold's TL rows of EARLIER blocks (known at n), real = the block's own rows
    rows = []
    for tg, g in TL.groupby("target"):
        for blk, q in g.groupby("cycle"):
            n = int(q.now_minute_of_day.iloc[0])
            real = q.assign(type="real")
            rows.append(real.assign(target=f"{tg}|{blk}"))
            prev = g[g.minute_of_day <= n].assign(type="pseudo")
            rows.append(prev.assign(target=f"{tg}|{blk}"))
    TLx = pd.concat(rows, ignore_index=True)
    TLx["reference"] = TLx.ref_score
    TLx["day"] = TLx.day.str.replace("-", "")
    parts["TL"] = TLx
    for bench, D in parts.items():
        for day, Dd in D.groupby("day"):
            C, R = analyse(Dd, bench)
            if not len(C):
                continue
            s = f"{bench:2s} {day}: pairs {len(C):3d}"
            for g, cg in C.groupby("g"):
                cb = np.corrcoef(cg.bias_pre, cg.bias_n)[0, 1] if len(cg) > 4 else np.nan
                ok = cg.alpha_pre.notna() & cg.alpha_n.notna()
                ca = np.corrcoef(cg.alpha_pre[ok].clip(-1, 3), cg.alpha_n[ok].clip(-1, 3))[0, 1] if ok.sum() > 4 else np.nan
                s += f" | {g}: corr bias {cb:+.2f}, corr alpha {ca:+.2f} (n {len(cg)})"
            R = R[R.ref_score.notna()]
            s += (f" || ratio v2 {ratio(R, 'v2'):.3f}: correction {ratio(R, 'pred') - ratio(R, 'v2'):+.3f}"
                  f" (alpha only {ratio(R, 'pred_a') - ratio(R, 'v2'):+.3f}, bias only {ratio(R, 'pred_b') - ratio(R, 'v2'):+.3f})")
            lines.append(s)
        C, _ = analyse(D, bench)
        cb = np.corrcoef(C.bias_pre, C.bias_n)[0, 1]
        ok = C.alpha_pre.notna() & C.alpha_n.notna()
        ca = np.corrcoef(C.alpha_pre[ok].clip(-1, 3), C.alpha_n[ok].clip(-1, 3))[0, 1]
        lines.append(f"{bench} pooled: pairs {len(C)}, corr bias {cb:+.2f}, corr alpha {ca:+.2f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round32_pseudo.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
