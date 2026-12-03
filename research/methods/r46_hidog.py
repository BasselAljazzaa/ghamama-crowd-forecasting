"""Round 46 section 2: own-growth level for HIDDEN rows. Friday B / G hidden (outside the Jumu'ah window, which has its own
board-tested factors) and Saturday D hidden: file level / own-history vs the own-growth expectation (other test day's growth
of the camera x the Saturday-Friday gap of A, C, E, F, H, both days in full: hidden holes may use the whole released table).
Per released block as well (each block's own-history ratio vs the day-level expectation)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import hfog as HG  # noqa: E402

def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    D = HG.data(); h = D.holes
    rd = lambda f: pd.read_csv(os.path.join("submissions", f)).set_index("id").people
    base = rd("sub_r42_fri_flow_gopt.csv"); p1 = rd("sub_r46_pick1_final.csv"); p2 = rd("sub_r46_pick2_final.csv")
    gap = float(np.median([np.log(HG.growth("2026-09-19", Y, D.rel["2026-09-19"])) - np.log(HG.growth("2026-09-18", Y, D.rel["2026-09-18"]))
                           for Y in HG.GAPCAMS]))
    say("# Round 46 section 2: own-growth level of the hidden rows (methods/r46_hidog.py)")
    say(f"  gap (log Sat growth - log Fri growth, median of A, C, E, F, H; full days) {gap:+.4f}")
    out = {}
    for day, u, f, nm in (("2026-09-18", "cam_B", base, "Friday mirror base (gopt)"), ("2026-09-18", "cam_G", base, "Friday mirror base (gopt)"),
                          ("2026-09-19", "cam_D", p1, "pick 1"), ("2026-09-19", "cam_D", p2, "pick 2")):
        od = HG.OTHER[day]
        EG = HG.growth(od, u, D.rel[od]) * np.exp(-gap if day == "2026-09-18" else gap)
        x = h[(h.day == day) & (h.unit == u) & (h.kind == "hidden")].copy()
        x["v"] = f.reindex(x.id).values
        x["hst"] = HG.own_hist(day, u, x.minute_of_day.values)
        x = x[~HG.jum_mask(day, x.minute_of_day.values) & np.isfinite(x.hst)]
        lvl = x.v.sum() / x.hst.sum()
        mins = x.minute_of_day.values
        blk = np.r_[0, np.cumsum(np.diff(mins) > 1)]
        per = x.assign(b=blk).groupby("b").apply(lambda q: (int(q.minute_of_day.min()), q.v.sum() / q.hst.sum()), include_groups=False)
        out[(day, u, nm)] = dict(EG=EG, lvl=lvl, factor=EG / lvl, rows=len(x), sum=x.v.sum())
        say(f"\n  {day} {u} hidden ({nm}; {len(x)} rows outside Jumu'ah, sum {x.v.sum():.0f}): expected own growth {EG:.3f}; file level / own-history "
            f"{lvl:.3f} -> own-growth factor x{EG / lvl:.3f}")
        say("    per block (start minute: file / own-history -> factor): " + "; ".join(f"{a}: {r:.2f} -> x{EG / r:.2f}" for a, r in per.values))
    pd.to_pickle(out, os.path.join("cache", "r46", "hidog.pkl"))
    open(os.path.join("reports", "figures", "round46_hidog.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
