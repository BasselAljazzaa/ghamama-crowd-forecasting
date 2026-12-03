"""
Round 17 I3 (reports/round_17_designs.md, section 3): the hedge level of Saturday D, read on the test-week benches with
Friday 18's 21:00 block (the D surge, round 16) handled robustly. Evidence only (no file change).
k* = argmin_k sum |y - k p| (p-weighted median of y / p, round 15). Readings:
  HT-D18 hidden (D hidden on Fri 18; p = v2 and p = LV-CL), T-Fri hidden-future (D; p = v2), HJ-Sat hidden (D, Sep 12;
  Sep 5 shown separately), each (a) as round 15, (b) without the block starting at or after Isha + 60 (21:00 on Fri 18),
  (c) that block's rows down-weighted so its total weight equals the median block's, (d) median of per-block k*.
Output: reports/figures/round17_hedge.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r15_median as M  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round17_hedge.txt")


def kw(d, col, w):
    p = np.clip(d[col].values.astype(float), 0.5, None)
    y = np.clip(d.y.values.astype(float), 0, None)
    return M.wmedian(y / p, p * w)


def readings(d, col, blkcol):
    late = d[blkcol].values
    w = np.ones(len(d))
    out = {"a: as round 15": kw(d, col, w)}
    keep = ~late
    out["b: without the late block"] = kw(d[keep], col, w[keep])
    bw = d.assign(_p=np.clip(d[col], .5, None)).groupby("bk")._p.sum()
    med = float(bw.median())
    w2 = w.copy()
    if late.any():
        tot_late = float(np.clip(d[col][late], .5, None).sum()) / max(1, d[late].bk.nunique())
        w2[late] = med / tot_late
    out["c: late block down-weighted"] = kw(d, col, w2)
    out["d: median of block k*"] = float(np.median([kw(g, col, np.ones(len(g))) for _, g in d.groupby("bk") if len(g) >= 5]))
    return out


def main():
    lines = []
    say = C.say_to(lines)
    say("# Round 17 I3: hedge level readings (k* = MAE-optimal factor on the prediction p; >1 = p too low)")
    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r16_bench__testweek.pkl"))["df"]
    J = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r16_bench__both_weeks_jit.pkl"))["df"]
    rows = []
    for lab, d, kind, lay in (("HT-D18 hidden", T, "hidden", "Fri"), ("T-Fri hidden-future (D)", T, "hidden-future", "Fri"),
                              ("HJ-Sat hidden Sep 12", J[J.day == "2026-09-12"], "hidden", "Sat"),
                              ("HJ-Sat hidden Sep 5 (held-out day)", J[J.day == "2026-09-05"], "hidden", "Sat")):
        q = d[(d.kind == kind) & (d.layout == lay) & (d.unit == "cam_D") & np.isfinite(d.y)].copy()
        isha = np.array([ev.prayer_times(x)["isha"] for x in q.day])
        q["late"] = (q.minute_of_day.values - isha) >= 60
        # block = released block of the base recording (T: replicates share blocks)
        q["bk"] = (q.recording.str.replace(r"#[SF]\+\d+$", "", regex=True).str.replace(r"@.*$", "", regex=True) + "|"
                   + ((q.minute_of_day - 600) // 55).astype(str))
        cols = ["v2"] + (["LV"] if kind == "hidden" else [])
        for col in cols:
            r = readings(q, col, "late")
            lvv = q.LV.sum() / q.v2.sum() if kind == "hidden" else 1.0
            say(f"\n{lab}, p = {col} (rows {len(q)}, late-block rows {int(q.late.sum())}; level LV/v2 {lvv:.3f})")
            for k, v in r.items():
                say(f"   {k:30s} k* {v:.3f}" + (f"   (= v2 x {v * lvv:.3f})" if col == "LV" else ""))
                rows.append(dict(reading=lab, p=col, variant=k, k=v))
    say("\nReal Saturday: the safe file's D hidden level is LV-CL = H6's day sum = 0.967 x v2; the hedge is v2 x 1.07 "
        "(= safe x 1.107). A reading of v2 x k says the MAE-best level is k / 0.967 of the safe file.")
    pd.to_pickle(pd.DataFrame(rows), os.path.join(ev.CACHE_DIR, "r17_hedge.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
