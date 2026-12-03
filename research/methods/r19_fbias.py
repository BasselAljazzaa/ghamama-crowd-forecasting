"""
Round 19 F1 construction: v2's forecast level bias (sum v2 / sum truth) per Friday cycle (now relative to Dhuhr), camera
group and day, on the Friday-layout benches (J-Fri = Sep 4 / Sep 11 transplants, T-Fri = Sep 18's own blocks).
Information for building F1's factors (each voting day's factor from the OTHER Fridays only).
Usage: python methods/r19_fbias.py -> reports/figures/round19_fbias.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r19_loop as L  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round19_fbias.txt")


def main():
    lines = []
    say = C.say_to(lines)
    T = L.fc_tabs(keep_hold=True)
    say("# v2 forecast level / truth, Friday layout, per cycle (now - Dhuhr, min) and camera group; ratio in brackets")
    for nm, q in T.items():
        q = q.copy()
        q["grp"] = np.where(q.unit.isin(["cam_A", "cam_E", "cam_F"]), "AEF", "rest")
        dh = np.array([ev.prayer_times(d)["dhuhr"] for d in q.day])
        q["rel"] = (q.now_minute_of_day.values - dh).round(-1).astype(int)
        for (day, rel), g in q.groupby(["day", "rel"]):
            if rel > 200:
                continue
            parts = []
            for grp, gg in g.groupby("grp"):
                parts.append(f"{grp} {gg.v2.sum() / gg.y.sum():.3f} [{L.S.ratio(gg, 'v2'):.2f}] (ref-share "
                             f"{np.abs(gg.y - gg.ref_score).sum() / np.abs(q[q.day == day].y - q[q.day == day].ref_score).sum():.3f})")
            say(f"  {nm} {day} now-Dhuhr {rel:+4d}: " + "; ".join(parts))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
