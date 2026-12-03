"""
Round 33, idea B (screening on HIDDEN, the static kind first): matched-mask cumulative day level.
For a hidden camera u on target day d: pred(t) = mean over same-weekday full source days s (geometric) of
  s[warp(t), u] x L_s(t)^e,   L_s(t) = median over visible cameras c of exp(0.7 log g_c(k) + 0.3 log g_c(<k)),
  g_c(k) = sum of c on d over the released minutes of prayer window k / sum of c on s over exactly the same minutes
  (prayer-warped); k = the window of t (windows start at each adhan; before Dhuhr counts as Dhuhr). e = 1 and 0.5.
Compared with ours (pick 1's hidden: H6 + LV-CL) and the 50/50 log mix, on the r20 hidden bench rows (T, J).
    python methods/r33_level.py   -> reports/figures/round33_level.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

PRAY = ("dhuhr", "asr", "maghrib", "isha")


def window_of(day, minutes):
    P = ev.prayer_times(day)
    k = np.zeros(len(minutes), int)
    for i, p in enumerate(PRAY):
        k[np.asarray(minutes) >= P[p]] = i
    return k


def predict_target(t, full, u, minutes):
    V = t.view.values
    srcs = [r for r in full.values() if r.weekday == t.view.weekday and np.isfinite(r.values[:, ev.UI[u]]).sum() > 60]
    vis = [c for c in ev.SCORED_UNITS if c != u and np.isfinite(V[:, ev.UI[c]]).sum() > 60]
    rel = np.flatnonzero(np.isfinite(V[:, [ev.UI[c] for c in vis]]).any(axis=1))
    kr = window_of(t.view.day, rel)
    kt = window_of(t.view.day, minutes)
    out = {e: [] for e in (1.0, 0.5)}
    for s in srcs:
        S = s.values
        wp = np.rint(ev.prayer_warp(t.view.day, s.day, np.arange(1440))).astype(int).clip(0, 1439)
        g = {}
        for c in vis:
            j = ev.UI[c]
            for k in range(4):
                M = rel[kr == k]
                ok = M[np.isfinite(V[M, j]) & np.isfinite(S[wp[M], j])]
                g[(c, k)] = (np.log(V[ok, j].sum() / S[wp[ok], j].sum()) if len(ok) >= 10 and S[wp[ok], j].sum() > 0 else np.nan)
        lvl = np.full(4, np.nan)
        for k in range(4):
            vals = []
            for c in vis:
                cur = g[(c, k)]
                prev = [g[(c, kk)] for kk in range(k) if np.isfinite(g[(c, kk)])]
                if np.isfinite(cur):
                    vals.append(0.7 * cur + 0.3 * np.mean(prev) if prev else cur)
                elif prev:
                    vals.append(np.mean(prev))
            lvl[k] = np.median(vals) if vals else np.nan
        base = S[wp[minutes], ev.UI[u]]
        for e in out:
            out[e].append(np.log(np.clip(base, .5, None)) + e * lvl[kt])
    res = {}
    for e, v in out.items():
        if not v:
            res[e] = np.full(len(minutes), np.nan)
            continue
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res[e] = np.exp(np.nanmean(np.vstack(v), axis=0))
    return res


def main():
    O = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "r20_tabs.pkl"))["hidden"]
    O["recording"] = O.id.str.replace(r"_cam_[A-M]_\d{4}$", "", regex=True)
    hh = O.id.str[-4:]
    O["minute"] = hh.str[:2].astype(int) * 60 + hh.str[2:].astype(int)
    folds = [f for f in ev.build_testweek_folds() if "#S+" in f.name] + ev.build_folds("both_weeks_jit")
    O["L1"], O["L05"] = np.nan, np.nan
    for f in folds:
        for t in f.targets:
            q = O[O.recording == t.view.name]
            for u, qu in q.groupby("unit"):
                r = predict_target(t, f.train.full, u, qu.minute.values)
                O.loc[qu.index, "L1"], O.loc[qu.index, "L05"] = r[1.0], r[0.5]
    O = O[O.ref_score.notna()]
    def ratio(g, c): return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())
    def geo(a, b): return np.exp(0.5 * np.log(np.clip(a, .5, None)) + 0.5 * np.log(np.clip(b, .5, None)))
    L = ["# Round 33 idea B (hidden): matched-mask cumulative level. Change of the hidden ratio vs ours (H6 + LV-CL)"]
    for (b, day), g in O.groupby(["bench", "day"]):
        g = g.copy()
        cov = g.L1.notna().mean()
        for c in ("L1", "L05"):
            g[c] = g[c].fillna(g.ours)
            g[c + "_mix"] = geo(g.ours, g[c])
        units = "".join(sorted(u[-1] for u in g.unit.unique()))
        L.append(f"{b} {day} {units:3s} n {len(g):5d} coverage {cov:.2f} ours {ratio(g, 'ours'):.3f} | " +
                 " | ".join(f"{c} {ratio(g, c) - ratio(g, 'ours'):+.3f}" for c in ("L1", "L1_mix", "L05", "L05_mix")) +
                 f" | level L1/ours {g.L1.sum() / g.ours.sum():.2f}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round33_level.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
