"""
Round 25, idea 9 (reports/round_25_designs.md): LV-CL with its same-weekday rule extended from Dhuhr + 80 to Dhuhr + 150
minutes, so that the blocks of the long Friday Jumu'ah exit (13:38 and 14:34 on Sep 18) read Friday ratios only.
Mechanism: my table (B's share at 14:00: Fri 11 = 133 against Sat 12 = 112 and Sat 19 = 88); the exit after
Jumu'ah is longer than the Saturday Dhuhr exit. Recomputed from scratch with methods/r10_level.py on the bench rows of
cache/r17_hidden__{T,J}.pkl (column H6) for MIDDAY_END = 80 (must reproduce the table's LV) and 150.
Output: reports/figures/round25_midday.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r25_bench as B25  # noqa: E402

ev = C.ev
OUT = os.path.join(ev.ROOT, "reports", "figures", "round25_midday.txt")


def run(H, design, end):
    LV.MIDDAY_END = end
    R = LV.run_hidden_bench(H, design)
    LV.MIDDAY_END = 80
    return R.set_index("id")["LV-CL"]


def main():
    lines = []
    say = C.say_to(lines)
    say("# Round 25: LV-CL with the same-weekday rule extended to Dhuhr + 150 (change of the hidden ratio vs LV-CL)")
    for nm, design in (("T", "testweek"), ("J", "both_weeks_jit")):
        H = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{nm}.pkl"))
        a, b = run(H, design, 80), run(H, design, 150)
        H["LV80"], H["LV150"] = a.reindex(H.id).values, b.reindex(H.id).values
        say(f"  {nm}: rebuilt LV-CL (Dhuhr + 80) against the cached LV: max |diff| {np.nanmax(np.abs(H.LV80 - H.LV)):.2e}")
        H["evk"] = H.recording.str.replace(r"[#@].*$", "", regex=True) + "|" + H.blk.astype(str)
        H["LV"] = H.LV80
        for (day, u), g in H.groupby(["day", "unit"]):
            den = np.abs(g.y - g.ref_score).sum()
            r0 = np.abs(g.y - g.LV80).sum() / den
            t = B25.delta(g.rename(columns={}), "LV150")
            changed = int((np.abs(g.LV150 - g.LV80) > 1e-6).sum())
            say(f"    {nm}@{day[5:]} {u[-1]}: LV-CL {r0:.3f}; extended {t[0]:+.4f} [{t[1]:+.3f}, {t[2]:+.3f}]; rows changed {changed} of {len(g)}")
        for day, g in H.groupby("day"):
            t = B25.delta(g, "LV150")
            say(f"    {nm}@{day[5:]} all hidden cameras: {t[0]:+.4f} [{t[1]:+.3f}, {t[2]:+.3f}]")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
