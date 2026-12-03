"""
Round 23, hidden idea 1 (reports/round_23_designs.md, section 3.1): can the OTHER day of the same week tell a hidden
camera's block level?  Pseudo-hidden bench inside the test week.

On Friday Sep 18 (and, mirrored, on Saturday Sep 19) each camera that is visible on BOTH test days (A, C, E, F, H) is
hidden in turn. Its level in every released block (the truth is known there) is estimated five ways, all from rows
that a real hidden hole may read (the whole released table and train.csv):

  clim   anchor climatology (the LV-CL idea): other visible cameras' block level today x the camera/anchor ratio on
         the training days at the same prayer-aligned minutes (same weekday only before Dhuhr + 80)
  sw     the same, ratios taken only from the other day of the same week (not before Dhuhr + 80)
  own    last week's same-weekday level of the camera itself x the anchors' growth in that block
  xday   the camera's level on the other day of the same week x last week's ratio between the two weekdays
  did    xday x the anchors' change of that ratio (difference in differences)

Reported: mean absolute log error of the block level, raw and after removing each estimator's own day-level bias
(the day level is a separate question, already handled by the Friday B factor), and the same for 50/50 pairs.
The A/E twin is never an anchor of the other. Output: reports/figures/round23_xday.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402

ev = C.ev
UI = ev.UI
OUT = os.path.join(ev.ROOT, "reports", "figures", "round23_xday.txt")
BIG = ["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"]
TWIN = {"cam_A": "cam_E", "cam_E": "cam_A"}
MIN_N = 8


def lvl(rec, to_day, minutes, u):
    """mean of camera u of `rec` at the prayer-aligned image of `minutes` (minutes are on to_day's clock)"""
    tp = np.clip(np.rint(ev.prayer_warp(to_day, rec.day, np.asarray(minutes, float))).astype(int), 0, 1439)
    x = rec.values[tp, UI[u]]
    ok = np.isfinite(x)
    return (float(x[ok].mean()), ok) if ok.sum() >= MIN_N else (np.nan, ok)


def pair_lvl(rec, to_day, minutes, u, v):
    """log(mean u / mean v) on `rec` over the aligned minutes where both are observed"""
    tp = np.clip(np.rint(ev.prayer_warp(to_day, rec.day, np.asarray(minutes, float))).astype(int), 0, 1439)
    a, b = rec.values[tp, UI[u]], rec.values[tp, UI[v]]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_N or a[ok].mean() <= 0 or b[ok].mean() <= 0:
        return np.nan
    return float(np.log(a[ok].mean() / b[ok].mean()))


def main():
    full, rel, _ = ev.load_data()
    F11, S12 = full["20260911_1100"], full["20260912_1100"]
    F18, S19 = rel[C.FRI], rel[C.SAT]
    train = list(full.values())
    lines = []
    say = C.say_to(lines)
    rows = []
    for X, Y, Xp, Yp, lab in ((F18, S19, F11, S12, "Fri Sep 18"), (S19, F18, S12, F11, "Sat Sep 19")):
        dh = ev.prayer_times(X.day)["dhuhr"]
        for u in BIG:
            anchors = [a for a in BIG if a not in (u, TWIN.get(u))]
            for b in ev.released_blocks(X):
                m = b[np.isfinite(X.values[b, UI[u]])]
                if len(m) < MIN_N:
                    continue
                y = float(X.values[m, UI[u]].mean())
                midday = m[0] < dh + 80
                est = {}
                # anchors' level today in this block
                cl, sw, gro, dd = [], [], [], []
                for a in anchors:
                    xa = X.values[m, UI[a]]
                    if np.isfinite(xa).sum() < MIN_N:
                        continue
                    la = float(np.log(np.nanmean(xa)))
                    r = [pair_lvl(S, X.day, m, u, a) for S in train
                         if not (midday and S.weekday[:3] != X.weekday[:3])]
                    if not midday:
                        r.append(pair_lvl(Y, X.day, m, u, a))
                    r = [v for v in r if np.isfinite(v)]
                    if r:
                        cl.append(la + float(np.mean(r)))
                    rs = pair_lvl(Y, X.day, m, u, a)
                    if np.isfinite(rs) and not midday:
                        sw.append(la + rs)
                    ap, _ = lvl(Xp, X.day, m, a)
                    if np.isfinite(ap):
                        gro.append(la - np.log(ap))
                        ay, _ = lvl(Y, X.day, m, a)
                        ayp, _ = lvl(Yp, X.day, m, a)
                        if np.isfinite(ay) and np.isfinite(ayp):
                            dd.append((la - np.log(ap)) - (np.log(ay) - np.log(ayp)))
                up, _ = lvl(Xp, X.day, m, u)
                uy, _ = lvl(Y, X.day, m, u)
                uyp, _ = lvl(Yp, X.day, m, u)
                est["clim"] = np.mean(cl) if cl else np.nan
                est["sw"] = np.mean(sw) if sw else np.nan
                est["own"] = np.log(up) + np.median(gro) if np.isfinite(up) and gro else np.nan
                if np.isfinite(uy) and np.isfinite(uyp) and np.isfinite(up):
                    est["xday"] = np.log(uy) + np.log(up) - np.log(uyp)
                    est["did"] = est["xday"] + (np.median(dd) if dd else 0.0)
                else:
                    est["xday"] = est["did"] = np.nan
                rows.append(dict(day=lab, unit=u, m0=int(m[0]), n=len(m), y=np.log(y), midday=midday, **est))
    R = pd.DataFrame(rows)
    names = ["clim", "sw", "own", "xday", "did"]
    say("# Round 23: pseudo-hidden bench, block level of a camera visible on both test days")
    say("# error = log(estimate / truth) per released block; 'c' columns = after removing the estimator's own median")
    say("# over the day's blocks (pure block-pattern error). Only blocks where all five estimators exist are used.")
    ok = R[names].notna().all(axis=1)
    Q = R[ok].copy()
    say(f"blocks used: {len(Q)} of {len(R)} (midday blocks have no same-week ratio: the two weekdays differ there)")
    for nm in names:
        Q["e_" + nm] = Q[nm] - Q.y
        Q["c_" + nm] = Q["e_" + nm] - Q.groupby(["day", "unit"])["e_" + nm].transform("median")
    Q["c_clim+own"] = 0.5 * (Q.c_clim + Q.c_own)
    Q["c_clim+did"] = 0.5 * (Q.c_clim + Q.c_did)
    Q["c_clim+xday"] = 0.5 * (Q.c_clim + Q.c_xday)
    Q["c_clim+sw"] = 0.5 * (Q.c_clim + Q.c_sw)
    cols = ["c_" + n for n in names] + ["c_clim+own", "c_clim+sw", "c_clim+xday", "c_clim+did"]
    say("\n## mean |block-pattern error| (log units; 0.10 = 10%)")
    t = Q.groupby(["day", "unit"])[cols].agg(lambda s: s.abs().mean())
    say(t.round(3).to_string())
    say("ALL blocks        " + "  ".join(f"{c[2:]} {Q[c].abs().mean():.3f}" for c in cols))
    say("\n## raw mean |error| (day-level bias included)")
    t2 = Q.groupby(["day", "unit"])[["e_" + n for n in names]].agg(lambda s: s.abs().mean())
    say(t2.round(3).to_string())
    say("ALL blocks        " + "  ".join(f"{n} {Q['e_' + n].abs().mean():.3f}" for n in names))
    say("\n## correlation of the block-pattern errors (pooled)")
    say(Q[["c_" + n for n in names]].corr().round(2).to_string())
    say("\n## in how many camera-days does the 50/50 pair beat clim alone (mean |c|)?")
    g = Q.groupby(["day", "unit"])[cols].agg(lambda s: s.abs().mean())
    for c in ("c_clim+own", "c_clim+sw", "c_clim+xday", "c_clim+did"):
        say(f"  {c}: better in {int((g[c] < g.c_clim).sum())} of {len(g)}; mean change {float((g[c] - g.c_clim).mean()):+.3f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
