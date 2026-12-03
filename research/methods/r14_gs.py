"""
Round 14, designs section 5: GS (group on the Saturday missing rows) - the rule, with a bootstrap over REAL clusters
(every shifted copy of one real gap cluster resampled together). Writes reports/figures/round14_gs.txt.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to  # noqa: E402
from methods import r14_truth as TR  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round14_gs.txt")


def real_boot(D, a, b, n=4000, seed=0):
    """(diff a - b, P(a better)) resampling real clusters (column 'cycle')."""
    rng = np.random.default_rng(seed)
    g = D.groupby("cycle")
    den = g.apply(lambda x: np.abs(x.y - x.ref_score).sum(), include_groups=False)
    ea = g.apply(lambda x: np.abs(x.y - x[a]).sum(), include_groups=False)
    eb = g.apply(lambda x: np.abs(x.y - x[b]).sum(), include_groups=False)
    k = len(den)
    d = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        d.append((ea.values[i].sum() - eb.values[i].sum()) / den.values[i].sum())
    d = np.array(d)
    return float((ea.sum() - eb.sum()) / den.sum()), float((d < 0).mean()), k, (ea - eb) / den.sum()


def main():
    lines = []
    say = say_to(lines)
    TX, TC = TR.new_bench("TX"), TR.new_bench("TC")
    say("# Round 14, designs section 5: GS = group on the Saturday missing rows (real-cluster bootstrap)")
    for n, D in (("TX", TX), ("TC", TC)):
        for lay in ("Fri", "Sat"):
            d = D[D.layout == lay]
            r = TR.ratios(d)
            say(f"{n}-{lay}: " + "  ".join(f"{m} {v:.3f}" for m, v in r.items()) + f"  | group-v2 {r['group'] - r['v2']:+.3f}"
                f"  M4-v2 {r['M4'] - r['v2']:+.3f}  group-CDH {r['group'] - r['CDH']:+.3f}")
    tcf = TR.ratios(TC[TC.layout == "Fri"])
    c1 = tcf["group"] - tcf["v2"] > 0 and tcf["M4"] - tcf["v2"] >= -0.02
    say(f"\n1. TC usable (TC-Fri group - v2 > 0 and M4 - v2 >= -0.02): {c1}")
    res = {}
    for n, D in (("TC", TC), ("TX", TX)):
        d = D[D.layout == "Sat"]
        diff, p, k, per = real_boot(d, "group", "CDH")
        res[n] = (diff, p, per)
        say(f"{'2' if n == 'TC' else '3'}. {n}-Sat group - CDH {diff:+.4f}, P(better) {p:.2f} over {k} real clusters")
        say("   per real cluster (share of the total difference): " + ", ".join(f"{c} {v:+.3f}" for c, v in per.sort_values().items()))
    c2, c3 = res["TC"][1] >= 0.80 and res["TC"][0] < 0, res["TX"][1] >= 0.80 and res["TX"][0] < 0
    P = pd.concat([TX[TX.layout == "Sat"], TC[TC.layout == "Sat"]])
    den = np.abs(P.y - P.ref_score).sum()
    per = (np.abs(P.y - P.group) - np.abs(P.y - P.CDH)).groupby(P.cycle).sum() / den
    worst = per.idxmin()
    rest = P[P.cycle != worst]
    d4 = float((np.abs(rest.y - rest.group).sum() - np.abs(rest.y - rest.CDH).sum()) / np.abs(rest.y - rest.ref_score).sum())
    c4 = d4 < 0
    say(f"4. pooled TX-Sat + TC-Sat without the best real cluster ({worst}, {per[worst]:+.3f}): group - CDH {d4:+.4f} -> {c4}")
    ok = c1 and c2 and c3 and c4
    say(f"\nRULE: 1 {c1}, 2 {c2}, 3 {c3}, 4 {c4} -> {'ACCEPTED: build sub_r14_sat_gs.csv + hedge' if ok else 'not accepted (lead only)'}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return ok


if __name__ == "__main__":
    main()
