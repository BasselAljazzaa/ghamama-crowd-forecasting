"""Round 46 section 3.1: the same-mount partner estimate of the Saturday D level with the TEST-WEEK B/D ratio (fresh session's
d_partner.py, recomputed from our data): Friday 18 B = the board-validated hidden B level of our Friday rows (H6LVALL x 0.9274,
Jumu'ah window excluded), D observed; Friday 11 B/D observed; Saturday D = Saturday 19's observed B / Saturday 12's B/D / shift."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import hfog as HG  # noqa: E402

def main():
    D = HG.data(); h = D.holes
    rd = lambda f: pd.read_csv(os.path.join("submissions", f)).set_index("id").people
    base = rd("sub_r42_fri_flow_gopt.csv"); p1 = rd("sub_r46_pick1_final.csv"); p2 = rd("sub_r46_pick2_final.csv")
    F18, S19 = D.rel["2026-09-18"], D.rel["2026-09-19"]; F11, S12 = D.early["2026-09-11"], D.early["2026-09-12"]
    x = h[(h.day == "2026-09-18") & (h.unit == "cam_B") & (h.kind == "hidden")].copy()
    x["B"] = base.reindex(x.id).values
    x["D"] = HG.sm5(F18["cam_D"]).reindex(x.minute_of_day).values
    x = x[~HG.jum_mask("2026-09-18", x.minute_of_day.values) & x.D.notna()]
    r_test = x.B.sum() / x.D.sum()
    w = np.round(HG.warp(x.minute_of_day.values.astype(float), "2026-09-18", "2026-09-11")).astype(int)
    r_tr = HG.sm5(F11["cam_B"]).reindex(w).sum() / HG.sm5(F11["cam_D"]).reindex(w).sum()
    shift = r_test / r_tr
    print(f"Friday B/D: test week (our hidden B / observed D, {len(x)} rows outside Jumu'ah) {r_test:.3f}; Fri 11 observed {r_tr:.3f}; shift x{shift:.3f}")
    out = {}
    for k in ("hidden", "hidden-future"):
        z = h[(h.day == "2026-09-19") & (h.unit == "cam_D") & (h.kind == k)].copy()
        mins = z.minute_of_day.values if k == "hidden" else z.now_minute_of_day.values.astype(int)
        Bs = HG.sm5(S19["cam_B"]).reindex(mins).values
        w2 = np.round(HG.warp(mins.astype(float), "2026-09-19", "2026-09-12")).astype(int)
        b12, d12 = HG.sm5(S12["cam_B"]).reindex(w2).values, HG.sm5(S12["cam_D"]).reindex(w2).values
        ok = np.isfinite(Bs) & np.isfinite(b12) & np.isfinite(d12)
        rS = b12[ok].sum() / d12[ok].sum()
        Dtr, Dte = Bs[ok] / rS, Bs[ok] / rS / shift
        for nm, f in (("r44 pick 1 (no HF-OG)", rd("sub_r44_final_pick1.csv")), ("pick 1 final", p1), ("pick 2 final", p2)):
            v = f.reindex(z.id).values[ok]
            out[(k, nm)] = (Dtr.sum() / v.sum(), Dte.sum() / v.sum())
            print(f"Sat D {k:13s} ({ok.sum()} rows): partner with the training B/D ratio x{Dtr.sum() / v.sum():.3f}, with the test-week ratio "
                  f"x{Dte.sum() / v.sum():.3f} of {nm}")
    pd.to_pickle(dict(shift=shift, r_test=r_test, r_tr=r_tr, out=out), os.path.join("cache", "r46", "partner.pkl"))

if __name__ == "__main__":
    main()
