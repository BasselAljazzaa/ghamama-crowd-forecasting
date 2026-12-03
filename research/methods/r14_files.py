"""Round 14: upload-file checks, bench predictions and log rows (reports/round_14_designs.md, sections 3 and 5).

    python methods/r14_files.py check     file checks + bench predictions (no log)
    python methods/r14_files.py log       the same + append the bench predictions to prediction_log.csv (BEFORE upload)

Files: sub_r14_fri_jumua.csv (task D, Friday-only). Output: reports/figures/round14_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round14_files.txt")
BASE = "sub_r13b_fri_hf.csv"
NEW = ["sub_r14_fri_jumua.csv"]
NOTES = {
    "sub_r14_fri_jumua.csv": (
        "ROUND 14 TASK D, FRIDAY-ONLY (public rank only): sub_r13b_fri_hf (0.735) + Friday cam_B/cam_G HIDDEN level in the "
        "Jumu'ah window (Dhuhr -90..+90 = 10:45-13:45, 76 + 76 rows) from Sat 19's released level / the earlier weeks' "
        "Saturday-Friday ratio x the visible shift (round 13b SR S1, lambda 0.49): B x1.0451, G x1.1174. Hidden holes may "
        "use the whole released table. Saturday rows identical. Pre-registered checks D1-D3 met (figures/round14_jumua.txt). "
        "Expected public about 0.733 (range 0.729-0.737). (score - 0.735) x 4 = the Friday hidden change. Logged BEFORE upload"),
}


def bench(say):
    """Base: round 13b's bench of sub_r13b_fri_hf; task D: the J-Fri W-D hidden rows x (SR-WD / LV-CL)."""
    from methods import r13b_files as F13
    from methods import r13b_ratio as SR
    from methods import r14_jumua as JU
    from methods import r12b_files as R12B
    R = F13.bench()
    h0 = R["sub_r13b_fri_hf.csv"].holes.copy()
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    XF, LF = SR.bench_sr(SR.grids(), ev.rescore(P["HJ"], ("both_weeks_jit",)), "Fri")
    XF["SRwd"] = SR.apply_levels(XF, LF[LF.w == JU.WD], JU.VAR, JU.LAM)
    k = (XF.SRwd / XF["LV-CL"]).set_axis(XF.id.values)
    h = h0.copy()
    m = ((h.kind == "hidden") & (h.layout == "Fri")).values
    f = k.reindex(h.id[m]).fillna(1.0).values
    h.loc[m, "pred"] = h.pred[m].values * f
    say(f"bench: Friday-layout hidden rows {m.sum()}, rows with a W-D factor != 1: {(np.abs(f - 1) > 1e-9).sum()}")
    return {BASE: R["sub_r13b_fri_hf.csv"], "sub_r14_fri_jumua.csv": R12B.res(h)}


def check(log=False):
    from methods import compose as C
    lines = []
    say = say_to(lines)
    h = C.holes().set_index("id")
    sat = h.index[h.recording == C.SAT]
    base = pd.read_csv(os.path.join(C.SUB_DIR, BASE)).set_index("id").people
    for n in NEW:
        s = pd.read_csv(os.path.join(C.SUB_DIR, n)).set_index("id").people
        C.validate(s)
        rebuilt = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
        ch = C.changed_rows(s, base)
        say(f"{n}: {C.SPECS[n].purpose}")
        say(f"  validated; rebuilt byte for byte: {rebuilt}; rows changed vs {BASE}: "
            + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in ch.items()))
        say(f"  Saturday rows identical to {BASE}: {bool((s.reindex(sat) == base.reindex(sat)).all())}")
        fwd = h.index[h.kind.isin(["forecast", "hidden-future"])]
        say(f"  forecast + hidden-future rows identical to {BASE} (so no row after `now` can matter; scramble audit of "
            f"the base holds): {bool((s.reindex(fwd) == base.reindex(fwd)).all())}")
        sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
        tmp = sp + ".hidden_r14"
        os.rename(sp, tmp)
        try:
            C._cache.clear()
            ok = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
        finally:
            os.rename(tmp, sp)
        say(f"  rebuilt byte for byte with sample_submission.csv unreadable: {ok}")
    R = bench(say)
    say("\n# Bench predictions (round 11 references; design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for k, r in R.items():
        t = r.table
        say(f"{k:26s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{kk[:6]} {t.loc['Fri', kk]:.3f}/{t.loc['Sat', kk]:.3f}" for kk in ev.KINDS))
    if log:
        done = set(pd.read_csv(ev.LOG_PATH).file)
        for n in NEW:
            if n in done:
                say(f"  {n} already in the log: not appended again")
            else:
                ev.log_prediction(n, R[n], note=NOTES[n])
                say(f"  logged {n}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    check(log=(sys.argv[1:] == ["log"]))
