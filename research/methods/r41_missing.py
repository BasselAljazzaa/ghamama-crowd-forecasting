"""
Round 41, 5.2.3: does the flow lag help missing gaps? Synthetic gaps (5..20 min, both ends released, inside released blocks)
on the test week (Fri 18, Sat 19) and the training days. Each gap of camera X is filled by
  I    log-linear interpolation between the gap ends (2-min means at each end)
  P0   I + beta x (partner residual at the same minute)          partner residual = L_P(t) - its own interpolation over the
  PL   I + beta x (partner residual at t - lag)                   same (shifted) gap; L = log of the minute value
Partners: for A/E/F the other two (lag 0 only); for B/G the other (lag 0) or A/E/F at lag 5 (after phase; flow order);
for D: A/E/F at lag 4 (D is hidden on Saturday, so this is J / Friday only); C, H: A/E/F lag 0 / lag 4. beta = 1 and 0.5.
Score: sum |pred - y| per method relative to I (lower = better), per day group (test week vs train).
    python methods/r41_missing.py -> reports/figures/round41_missing.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
PART = {"cam_A": [(("cam_E", "cam_F"), 0)], "cam_E": [(("cam_A", "cam_F"), 0)], "cam_F": [(("cam_A", "cam_E"), 0)],
        "cam_B": [(("cam_G",), 0), (("cam_A", "cam_E", "cam_F"), 5), (("cam_A", "cam_E", "cam_F"), 0)],
        "cam_G": [(("cam_B",), 0), (("cam_A", "cam_E", "cam_F"), 5), (("cam_A", "cam_E", "cam_F"), 0)],
        "cam_D": [(("cam_A", "cam_E", "cam_F"), 4), (("cam_A", "cam_E", "cam_F"), 0), (("cam_B",), 0)],
        "cam_C": [(("cam_A", "cam_E", "cam_F"), 0)], "cam_H": [(("cam_A", "cam_E", "cam_F"), 4), (("cam_A", "cam_E", "cam_F"), 0)]}


def lgv(x):
    return np.log(np.clip(x, 0.5, None))


def interp(Lc, s, e):
    """log-linear interpolation over (s, e) exclusive using 2-min means at the ends; NaN if missing."""
    a = np.nanmean(Lc[max(s - 1, 0):s + 1])
    b = np.nanmean(Lc[e:e + 2])
    t = np.arange(s + 1, e)
    return a + (b - a) * (t - s) / (e - s)


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    full, released, holes = ev.load_data()
    recs = [("train", r) for r in full.values()] + [("test", r) for r in released.values()]
    rng = np.random.default_rng(41)
    rows = []
    for grp, r in recs:
        V = r.values
        LV = lgv(V)
        for x, plist in PART.items():
            j = ev.UI[x]
            fin = np.isfinite(V[:, j])
            if fin.sum() < 60:
                continue
            for _ in range(40):
                n = int(rng.integers(5, 21))
                s = int(rng.integers(5, 1440 - n - 8))
                e = s + n + 1
                if not fin[s - 1:e + 2].all():
                    continue
                t = np.arange(s + 1, e)
                y = V[t, j]
                base = interp(LV[:, j], s, e)
                rec = dict(grp=grp, day=r.day, cam=x, n=n, I=np.abs(np.exp(base) - y).sum(), t0=s)
                for cams, lag in plist:
                    res = []
                    for c in cams:
                        k = ev.UI[c]
                        if not np.isfinite(V[s - lag - 1:e - lag + 2, k]).all():
                            continue
                        res.append(LV[t - lag, k] - interp(LV[:, k], s - lag, e - lag))
                    key = f"{''.join(c[-1] for c in cams)}@{lag}"
                    for bt in (1.0, 0.5):
                        rec[f"{key} b{bt}"] = (np.abs(np.exp(base + bt * np.mean(res, 0)) - y).sum() if res else np.nan)
                rows.append(rec)
    D = pd.DataFrame(rows)
    say("# Round 41, 5.2.3: missing gaps, partner residual at the flow lag vs lag 0 (sum |err| / sum |err| of interpolation)")
    for x in PART:
        q = D[D.cam == x]
        cols = [c for c in q.columns if "@" in c]
        for grp in ("train", "test"):
            g = q[q.grp == grp]
            cells = []
            for c in cols:
                ok = g[c].notna()
                if ok.sum() >= 5:
                    cells.append(f"{c} {g.loc[ok, c].sum() / g.loc[ok, 'I'].sum():.3f} (n{ok.sum()})")
            say(f"  {x} {grp:5s}: n {len(g):3d} | " + " | ".join(cells))
    open(os.path.join(FIG, "round41_missing.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
