"""
Round 31, tasks C and D: missing infill for cameras C, H and F (Saturday first; Friday mirror in the same tables).

Candidates per missing hole (only the hole's own view is read: the released table, as the rule allows for missing):
  PR    partner-ratio infill: for each partner p, the log ratio u/p over K = 5 released minutes just outside each end
        of the gap (both cameras present), interpolated linearly across the gap; u = p(t) x exp(ratio(t)); partners
        combined by the geometric mean of those available at t. Partners: C <- H, A, F; H <- C, A, F; F <- A, E.
  LINE  F only: straight line (log) between robust medians of 5 released minutes on each side of the gap.
  SHP   F only: LINE + beta x the deviation of log(A + E) from ITS OWN straight line between the same windows
        (F's shape from A/E, not their level). beta = elasticity fitted on simulated gaps of the train.csv full days
        other than the target's day.
Mixes: 50/50 in log space with ours (= the picks' missing: CDH mixed with the fresh model, 0.5 on A/E, 0.2 elsewhere).
Benches: TX (real gap clusters of one test day cut into the other: the bench that reproduced the board's missing
verdicts), TC, T (random gaps in the test days), J (both_weeks_jit). Output: cache/r31/miss.pkl,
reports/figures/round31_missing.txt.   python methods/r31_missing.py run | table
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C14  # noqa: E402
from methods import r14_missbench as MB  # noqa: E402

ev = C14.ev
OUT = os.path.join(ev.CACHE_DIR, "r31", "miss.pkl")
FIG = os.path.join(ev.ROOT, "reports", "figures", "round31_missing.txt")
K = 5
PARTNERS = {"cam_C": ("cam_H", "cam_A", "cam_F"), "cam_H": ("cam_C", "cam_A", "cam_F"), "cam_F": ("cam_A", "cam_E")}
UI = ev.UI


def gaps(minutes):
    m = np.sort(np.asarray(minutes, int))
    br = np.flatnonzero(np.diff(m) > 1)
    return np.split(m, br + 1)


def side(V, j, idx):
    idx = idx[(idx >= 0) & (idx < 1440)]
    return idx[np.isfinite(V[idx, j]) & (V[idx, j] > 0)]


def pr_infill(V, u, g):
    s, e = g[0], g[-1]
    L, R = np.arange(s - K, s), np.arange(e + 1, e + K + 1)
    j = UI[u]
    logs = []
    for p in PARTNERS[u]:
        q = UI[p]
        r = []
        for W in (L, R):
            ok = W[(W >= 0) & (W < 1440)]
            ok = ok[np.isfinite(V[ok, j]) & np.isfinite(V[ok, q]) & (V[ok, j] > 0) & (V[ok, q] > 0)]
            r.append(np.log(V[ok, j].mean() / V[ok, q].mean()) if len(ok) >= 2 else np.nan)
        if not np.isfinite(r).any():
            continue
        rl, rr = (r[0] if np.isfinite(r[0]) else r[1]), (r[1] if np.isfinite(r[1]) else r[0])
        lr = np.interp(g, [s - 1, e + 1], [rl, rr])
        pv = V[g, q]
        logs.append(np.where(np.isfinite(pv) & (pv > 0), np.log(np.clip(pv, 1e-9, None)) + lr, np.nan))
    if not logs:
        return np.full(len(g), np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.exp(np.nanmean(np.vstack(logs), axis=0))


def _anchor(V, j, edge, side_):
    """robust anchor of one side of a gap: median of the K released minutes nearest the gap edge, searching up to 15
    minutes outward (the reference also reaches for its nearest released value). Returns (mean minute, log median)."""
    cand = np.arange(edge, edge - 15, -1) if side_ == "L" else np.arange(edge, edge + 15)
    cand = cand[(cand >= 0) & (cand < 1440)]
    ok = cand[np.isfinite(V[cand, j]) & (V[cand, j] > 0)][:K]
    if len(ok) == 0:
        return None
    return float(ok.mean()), float(np.log(np.median(V[ok, j])))


def ae_series(V):
    a, e = V[:, UI["cam_A"]], V[:, UI["cam_E"]]
    if np.isfinite(e).sum() > 30:
        return np.where(np.isfinite(a) & np.isfinite(e), a + e, np.nan)
    return a


def line_shape(V, u, g, beta):
    s, e = int(g[0]), int(g[-1])
    j = UI[u]
    aL, aR = _anchor(V, j, s - 1, "L"), _anchor(V, j, e + 1, "R")
    if aL is None and aR is None:
        return np.full(len(g), np.nan), np.full(len(g), np.nan)
    aL, aR = aL or aR, aR or aL
    line = np.interp(g, [aL[0], aR[0]], [aL[1], aR[1]]) if aL[0] != aR[0] else np.full(len(g), aL[1])
    X = ae_series(V)[:, None]
    xL, xR = _anchor(X, 0, s - 1, "L"), _anchor(X, 0, e + 1, "R")
    dev = np.zeros(len(g))
    if xL is not None and xR is not None and xL[0] != xR[0]:
        il = np.interp(g, [xL[0], xR[0]], [xL[1], xR[1]])
        xg = X[g, 0]
        dev = np.where(np.isfinite(xg) & (xg > 0), np.log(np.clip(xg, 1e-9, None)) - il, 0.0)
    return np.exp(line), np.exp(line + beta * dev)


def fit_beta(full: dict, skip_day=None, n=400, seed=31) -> float:
    """Least-squares slope (through 0) of F's log-deviation from its own end-median line on A+E's, over simulated
    5-20 minute gaps of the full train.csv days (skip_day excluded)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for r in full.values():
        if r.day == skip_day:
            continue
        V = r.values
        jf = UI["cam_F"]
        ok = np.flatnonzero(np.isfinite(V[:, jf]))
        if len(ok) < 200:
            continue
        for _ in range(n):
            ln = int(rng.integers(5, 21))
            s = int(rng.choice(ok))
            g = np.arange(s, s + ln)
            if g[-1] + K >= 1440 or not np.isfinite(V[g, jf]).all():
                continue
            W = V.copy()
            W[g, jf] = np.nan
            lin, _ = line_shape(W, "cam_F", g, 0.0)
            X = ae_series(V)[:, None]
            xL, xR = _anchor(X, 0, int(g[0]) - 1, "L"), _anchor(X, 0, int(g[-1]) + 1, "R")
            if xL is None or xR is None or xL[0] == xR[0] or not np.isfinite(lin).all():
                continue
            il = np.interp(g, [xL[0], xR[0]], [xL[1], xR[1]])
            xd = np.log(np.clip(X[g, 0], 1e-9, None)) - il
            yd = np.log(V[g, jf]) - np.log(lin)
            m = np.isfinite(xd) & np.isfinite(yd)
            xs.append(xd[m]); ys.append(yd[m])
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def bench_folds():
    out = [("TX", f) for f in MB.build_tx()] + [("TC", f) for f in MB.build_tc()]
    out += [("T", f) for f in ev.build_testweek_folds() if "#S+" in f.name]
    out += [("J", f) for f in ev.build_folds("both_weeks_jit")]
    return out


def run():
    full = ev.load_data()[0]
    betas = {d: fit_beta(full, d) for d in ("2026-09-04", "2026-09-05", "2026-09-11", "2026-09-12", "test")}
    print("beta by left-out day:", {k: round(v, 3) for k, v in betas.items()})
    rows = []
    for bench, f in bench_folds():
        for t in f.targets:
            h = t.holes[(t.holes.kind == "missing") & t.holes.unit.isin(list(PARTNERS))]
            if not len(h):
                continue
            V = t.view.values
            beta = betas.get(t.view.day, betas["test"])
            for u, hu in h.groupby("unit"):
                for g in gaps(hu.minute_of_day.values):
                    ids = hu.set_index("minute_of_day").reindex(g).id.values
                    pr = pr_infill(V, u, g)
                    if u == "cam_F":
                        ln, sh = line_shape(V, u, g, beta)
                    else:
                        ln = sh = np.full(len(g), np.nan)
                    for k in range(len(g)):
                        rows.append((bench, t.view.name, ids[k], u, int(g[k]), len(g), pr[k], ln[k], sh[k], beta))
    D = pd.DataFrame(rows, columns=["bench", "recording", "id", "unit", "minute_of_day", "glen", "PR", "LINE", "SHP", "beta"])
    D = D.drop_duplicates("id")
    D.attrs["betas"] = betas
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    D.to_pickle(OUT)
    print(D.groupby(["bench", "unit"]).size())


def ours_tables():
    from methods import r22_missing as R22
    T = R22.tables()
    J = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "r20_tabs.pkl"))["missing"]
    J = J[J.bench == "J"].rename(columns={"ours": "CDH"})
    cols = ["id", "recording", "unit", "layout", "y", "ref_score", "CDH", "fresh"]
    out = []
    for b, q in (("TX", T["TX"]), ("TC", T["TC"]), ("T", T["T"]), ("J", J)):
        q = q.copy()
        if "recording" not in q:
            q["recording"] = q.id.str.rsplit("_", n=3).str[0]
        q = q[[c for c in cols if c in q]].assign(bench=b)
        out.append(q)
    O = pd.concat(out, ignore_index=True)
    w = np.where(O.unit.isin(["cam_A", "cam_E"]), 0.5, 0.2)
    O["ours"] = (1 - w) * O.CDH + w * O.fresh
    return O


def geo(a, b):
    return np.exp(0.5 * np.log(np.clip(a, .5, None)) + 0.5 * np.log(np.clip(b, .5, None)))


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def table():
    O = ours_tables()
    D = pd.read_pickle(OUT)
    M = O.merge(D[["id", "bench", "PR", "LINE", "SHP", "glen"]], on=["id", "bench"], how="left")
    M = M[M.ref_score.notna()]
    for c in ("PR", "LINE", "SHP"):
        M[c] = M[c].fillna(M.ours)
        M[c + "_mix"] = geo(M.ours, M[c])
    M["cell"] = M.bench + " " + M.recording.str[:8] + " " + M.layout.astype(str)
    lines = [f"# Round 31 missing C/H/F (beta by left-out day: { {k: round(v, 3) for k, v in D.attrs['betas'].items()} })",
             "# per camera: ratio of ours, then change of the CAMERA ratio; last column: change of the KIND ratio of the cell"]
    for u, cols in (("cam_C", ["PR", "PR_mix"]), ("cam_H", ["PR", "PR_mix"]), ("cam_F", ["PR", "PR_mix", "LINE", "LINE_mix", "SHP", "SHP_mix"])):
        lines.append(f"\n## {u}")
        for cell, g in M.groupby("cell"):
            gu = g[g.unit == u]
            if len(gu) < 10:
                continue
            s = f"   {cell:28s} n {len(gu):4d} share of kind error {((gu.ours - gu.y).abs().sum() / (g.ours - g.y).abs().sum()):.2f} ours {ratio(gu, 'ours'):.3f} |"
            for c in cols:
                gk = g.copy()
                gk.loc[gk.unit == u, "ours"] = gk.loc[gk.unit == u, c]
                s += f" {c} {ratio(gu, c) - ratio(gu, 'ours'):+.3f} (kind {ratio(gk, 'ours') - ratio(g, 'ours'):+.4f}) |"
            lines.append(s)
    txt = "\n".join(lines)
    print(txt)
    open(FIG, "w", encoding="utf-8").write(txt + "\n")
    M.to_pickle(os.path.join(ev.CACHE_DIR, "r31", "miss_table.pkl"))


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
