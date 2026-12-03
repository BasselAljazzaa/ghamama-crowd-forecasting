"""
Round 41, section 4.2: the F1 form v2 x exp(g x S3) on more cameras and phases, each component alone, fitted on J (grid 0..3
per horizon bucket; S3 = the A/E/F crowd move, as in F1). Components: B, C, D, G, H after the salam; every camera A-H
before the adhan; A/E/F in quiet times. Benches: J leave one week out (fold gains), T, TL, TW, TWX (the test-week check
with the real hidden layout: the only test-week bench with B/G forecast rows (Sat 19) and D forecast rows (Fri 18)).
Judge (round41_calib.txt: no bench reproduces the board; T has the best record, 2 of 4 signs without ref1307, and TWX is the
only test-week bench with B/D/G rows): T AND TWX better on every day where the camera has rows; J LOWO <= +0.005 on both
weeks (brief 4.2, light gate). Output reports/figures/round41_ext.txt, cache/r41/ext.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_eval as EV  # noqa: E402
from methods import r39_model as MD  # noqa: E402
from methods import r40_eval as E40  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r41")
FIG = os.path.join(ev.ROOT, "reports", "figures")
CAMS = [f"cam_{c}" for c in "ABCDEFGH"]
COMPS = ([(c, "after") for c in ("cam_B", "cam_C", "cam_D", "cam_G", "cam_H")] + [(c, "before") for c in CAMS]
         + [(c, "quiet") for c in ("cam_A", "cam_E", "cam_F")])


def fit(q, cam, ph):
    g = {}
    r = q[(q.unit == cam) & (q.phase == ph)]
    for hb, s in r.groupby("hb"):
        e = [np.abs(s.v2.values * np.exp(x * s.S.values) - s.y.values).sum() for x in MD.GRID]
        g[(cam, ph, hb)] = float(MD.GRID[int(np.argmin(e))])
    return g


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    B = {b: pd.read_pickle(os.path.join(OUT, f"bench_{b}.pkl")) for b in ("J", "T", "TL", "TW", "TWX")}
    J = B["J"]
    say("# Round 41 section 4.2: F1 form on more cameras / phases (each alone vs v2; negative = better). Rows per bench:")
    for b, q in B.items():
        say(f"  {b}: " + " ".join(f"{d[5:]}:{''.join(sorted(u[-1] for u in q[q.day == d].unit.unique()))}" for d in sorted(q.day.unique())))
    rows = []
    for cam, ph in COMPS:
        gJ = fit(J, cam, ph)
        col = f"x_{cam[-1]}_{ph}"
        J[col] = J.v2
        for w, days in EV.W.items():
            te = J.day.isin(days)
            J.loc[te, col] = E40.pred(J[te], fit(J[~te], cam, ph))
        wd = E40.week_delta(J, col)
        has = {w: bool((J.day.isin(days) & (J.unit == cam) & (J.phase == ph)).any()) for w, days in EV.W.items()}
        r = dict(comp=f"{cam[-1]} {ph}", gains=" ".join(f"{gJ.get((cam, ph, h), 0):.1f}" for h in ("1-3", "4-6", "7-10")),
                 J_W1=wd["W1"] if has["W1"] else np.nan, J_W2=wd["W2"] if has["W2"] else np.nan)
        days_ok = []
        for b in ("T", "TL", "TW", "TWX"):
            q = B[b]
            q[col] = E40.pred(q, gJ)
            for d, v in E40.day_delta(q, col).items():
                n = int(((q.day == d) & (q.unit == cam) & (q.phase == ph)).sum())
                r[f"{b}_{d[8:]}"] = v if n else np.nan
                if b in ("T", "TWX") and n:
                    days_ok.append(v < 0)
                r[f"n{b}_{d[8:]}"] = n
        okj = all((not np.isfinite(r[k])) or r[k] <= 0.005 for k in ("J_W1", "J_W2"))
        moved = any(v > 0 for v in gJ.values())
        r["pass"] = bool(days_ok) and all(days_ok) and okj and moved
        rows.append(r)
        say(f"  {r['comp']:9s} g {r['gains']:11s} | J W1 {r['J_W1']:+.4f} W2 {r['J_W2']:+.4f} | " +
            " | ".join(f"{b} " + " ".join(f"{d}:{r[f'{b}_{d}']:+.4f}(n{r[f'n{b}_{d}']})" for d in ("18", "19"))
                       for b in ("T", "TL", "TW", "TWX")) + f" | {'PASS' if r['pass'] else 'fail'}")
    T = pd.DataFrame(rows)
    say("\n  passing components: " + (", ".join(T[T['pass']].comp) if T['pass'].any() else "none"))
    T.to_pickle(os.path.join(OUT, "ext.pkl"))
    open(os.path.join(FIG, "round41_ext.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
