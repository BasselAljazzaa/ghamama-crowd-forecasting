"""
Round 36: hidden-future under (a) on J. AFR_x (round 13: the visible cameras' forecasts at the same `now` x the hidden
camera's prayer-aligned ratio to them on source days) computed twice: from v2's forecasts and from the (a)-blended
forecasts (v2 + shaped per-recording bridge, w learned leave-one-day-out, cache/r36/j_forecast.pkl).
HF variants: v2; AFR(v2) = geo(v2_HF, x_v2) (Friday B/G today); AFR(a) = geo(v2_HF, x_blend); x_blend alone.
    python methods/r36_hf.py   -> reports/figures/round36_hf.txt, cache/r36/j_hf.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r13_afr as A  # noqa: E402


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def main():
    F = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_forecast.pkl"))
    import glob
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(ev.CACHE_DIR, "r36", "j", "J_*.pkl")))], ignore_index=True)
    H = M[(M.kind == "hidden-future") & M.ref_score.notna()].copy()
    H["day"] = H.target.str[:8]
    folds = ev.build_folds("both_weeks_jit")
    parts = []
    for i, f in enumerate(folds):
        srcs = list(f.train.full.values()) + list(f.train.released.values())
        for t in f.targets:
            fc = F[(F.target == t.view.name) & (F.fold == f.name)]
            hh = H[(H.target == t.view.name) & (H.fold == f.name)]
            if not len(fc) or not len(hh):
                continue
            base = fc[["recording", "now_minute_of_day", "unit", "horizon"]]
            xv = A.afr_target(t, srcs, base.assign(v2=fc.v2.values))
            xb = A.afr_target(t, srcs, base.assign(v2=fc.blend.values))
            parts.append(hh.assign(x_v2=xv.reindex(hh.id).values, x_b=xb.reindex(hh.id).values))
    D = pd.concat(parts, ignore_index=True)
    for c in ("x_v2", "x_b"):
        D[c] = D[c].fillna(D.v2)
    D["afr_v2"] = np.exp(0.5 * lg(D.v2) + 0.5 * lg(D.x_v2))
    D["afr_a"] = np.exp(0.5 * lg(D.v2) + 0.5 * lg(D.x_b))
    def ratio(g, c): return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())
    L = ["# Round 36: hidden-future under (a) on J. Ratio per day (hidden cameras: Fridays B/G, Saturdays D)"]
    for d, g in D.groupby("day"):
        L.append(f"   {d} {''.join(sorted(u[-1] for u in g.unit.unique()))}: n {len(g):4d} | v2 {ratio(g, 'v2'):.3f} | AFR(v2) {ratio(g, 'afr_v2'):.3f}"
                 f" | AFR(a) {ratio(g, 'afr_a'):.3f} | x(a) alone {ratio(g, 'x_b'):.3f}")
    D.to_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_hf.pkl"))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round36_hf.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
