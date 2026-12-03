"""Round 13: check, bench and log the new files BEFORE upload, and estimate each candidate's Saturday score.

    python methods/r13_files.py [--log]

probe_r13_comb_nojumua.csv  the 0.750 file + COMB on Friday forecast rows outside the Jumu'ah window
sub_r13_nocomb_hedge.csv    the 0.750 file + the Saturday D hedge (the no-COMB base's hedge twin)

Saturday estimate (reports/round_13_designs.md, section 2D): Saturday bench per kind (design recommended,
round 11 references) + the Friday level corrections of step 2 (forecast, missing: lambda = 1; hidden +
hidden-future: lambda 0..1), + COMB's Saturday change shrunk by its own Friday miss.
Output: reports/figures/round13_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402
from methods import r12b_files as R12B  # noqa: E402
from methods import r13_comb as RC  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_files.txt")
NEW = ["probe_r13_comb_nojumua.csv", "sub_r13_nocomb_hedge.csv"]
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def read(n):
    return pd.read_csv(os.path.join(C.SUB_DIR, n)).set_index("id").people


def benches():
    R = R12B.benches()          # probe_r11_lvcl_fri + the four 12b / 12c files (round 11 references)
    from methods import r10_files as F10
    from methods import r11_files as F11
    R10 = F10.bench()
    p2 = F11.r10_benches()["probe_r11_lvcl_fri.csv"].holes
    hedge = ev.rescore(R10["sub_r10_hedge.csv"].holes)
    fri_hid = p2[(p2.kind == "hidden") & (p2.layout == "Fri")].set_index("id").pred
    m = ((hedge.kind == "hidden") & (hedge.layout == "Fri")).values
    hedge.loc[m, "pred"] = fri_hid.reindex(hedge.id[m]).values
    R["sub_r13_nocomb_hedge.csv"] = R12B.res(hedge)
    # the probe: P2's bench + COMB on the Friday-layout forecast holes outside the Jumu'ah window
    B = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))
    T = B["T"].set_index("id")
    h = p2.copy()
    fc = (h.kind == "forecast") & (h.layout == "Fri")
    m = fc.values & ~RC.in_jumuah(h)
    h.loc[m, "pred"] = T.COMB.reindex(h.id[m]).values
    assert np.isfinite(h.pred).all()
    R["probe_r13_comb_nojumua.csv"] = R12B.res(h)
    return R


def saturday_estimates(R):
    cal = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_calib.pkl"))
    lev = cal["lev"]
    # forecast / missing level corrections (central, low, high) from step 2 C
    cF = (lev["forecast"], -0.059, 0.0)       # T-Fri v2 reading; J-Fri v2 reading; none
    cM = (lev["missing"], -0.050, 0.0)        # CDH reading; M4 / CDH spread widened; none
    cH = lev["hhf"]                           # hidden + hidden-future, lambda in [0, 1]
    comb_bench = R["sub_r12c_combined.csv"].table.loc["Sat", "forecast"] - R["probe_r11_lvcl_fri.csv"].table.loc["Sat", "forecast"]
    ch = cal["changes"]
    comb_miss = float(ch[(ch.change == "v2 -> COMB") & (ch.bench == "T-Fri")].bias.iloc[0])
    kind_bias = cal["summ"]["forecast"]["bias"]
    say("\n# Saturday score estimates (designs section 2D)")
    say(f"  corrections: forecast {cF[0]:+.3f} (range {cF[1]:+.3f}..{cF[2]:+.3f}); missing {cM[0]:+.3f} ({cM[1]:+.3f}..{cM[2]:+.3f}); "
        f"hidden + HF {cH:+.3f} x lambda (0..1, central 0.5)")
    say(f"  COMB on Saturday: bench {comb_bench:+.3f} on the forecast ratio; its own Friday miss {comb_miss:+.3f} -> central "
        f"{comb_bench + comb_miss:+.3f}, range {comb_bench:+.3f}..{comb_bench + 2 * comb_miss:+.3f}. (The pre-registered kind-mean bias "
        f"{kind_bias:+.3f} is dominated by the prayer curve, which replaced every forecast row; applied to COMB it would give "
        f"{comb_bench + kind_bias:+.3f}, which I do not use: reported only.)")
    rows = []
    for n, has_comb in (("probe_r11_lvcl_fri.csv", False), ("sub_r13_nocomb_hedge.csv", False),
                        ("sub_r12c_combined.csv", True), ("sub_r12c_hedge.csv", True)):
        t = R[n].table.loc["Sat"]
        base_f = R["probe_r11_lvcl_fri.csv"].table.loc["Sat", "forecast"]
        hh = t["hidden"] + t["hidden-future"]
        f_c = [base_f + c for c in cF]
        if has_comb:
            f_c = [f_c[0] + comb_bench + comb_miss, f_c[1] + comb_bench, f_c[2] + comb_bench + 2 * comb_miss]
        m_c = [t["missing"] + c for c in cM]
        central = (f_c[0] + m_c[0] + hh + 0.5 * cH) / 4
        low = (f_c[1] + m_c[1] + hh + cH) / 4
        high = (f_c[2] + m_c[2] + hh) / 4
        rows.append((n, t["score"], central, low, high))
        say(f"  {n:28s} Saturday bench {t['score']:.4f} -> estimate {central:.3f} (range {low:.3f}..{high:.3f})")
    return rows


def main(log=False):
    say("# Round 13 files: checks")
    h = C.holes().set_index("id")
    fri, sat = h.index[h.recording == C.FRI], h.index[h.recording == C.SAT]
    P2, B12 = read("probe_r11_lvcl_fri.csv"), read("sub_r12b_combined.csv")
    for n in NEW:
        s = read(n)
        C.validate(s)
        rebuilt = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
        ch = C.changed_rows(s, P2).groupby(level=[0, 1, 2]).sum()
        say(f"{n}: {C.SPECS[n].purpose}")
        say(f"  validated; rebuilt byte for byte: {rebuilt}; rows changed vs probe_r11_lvcl_fri: "
            + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in ch.items()))
    pr = read(NEW[0])
    say(f"  probe: Saturday rows identical to the 0.750 file: {bool((pr.reindex(sat) == P2.reindex(sat)).all())}")
    d = (pr - P2).abs() > 5e-4
    same = bool((pr[d] == B12.reindex(pr[d].index)).all())
    say(f"  probe: every changed row equals sub_r12b_combined (COMB) at that row: {same}")
    sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    tmp = sp + ".hidden_r13"
    os.rename(sp, tmp)
    try:
        C._cache.clear()
        ok = all(C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read() for n in NEW)
    finally:
        os.rename(tmp, sp)
    say(f"  both rebuilt byte for byte with sample_submission.csv unreadable: {ok}")
    say("  forward-rule audit: the probe's only new rows are COMB's (audit 0.0 on both days, figures/round12b_files.txt); "
        "the hedge twin uses round 10's audited hedge (0.0)")
    R = benches()
    say("\n# Bench predictions (round 11 references; design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for n in ("probe_r11_lvcl_fri.csv", "probe_r13_comb_nojumua.csv", "sub_r13_nocomb_hedge.csv", "sub_r12c_combined.csv",
              "sub_r12c_hedge.csv", "sub_r12b_combined.csv"):
        t = R[n].table
        say(f"{n:28s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:6]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))
    t0 = R["probe_r11_lvcl_fri.csv"].table.loc["Fri", "score"]
    d = R["probe_r13_comb_nojumua.csv"].table.loc["Fri", "score"] - t0
    say(f"\n  probe expected public: 0.750 {d:+.4f} (bench) = {0.750 + d:.3f}; given COMB's whole-Friday miss (+0.016 on the ratio, "
        f"bench said -0.008) the honest range is about {0.750 + d:.3f} to 0.754")
    saturday_estimates(R)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "probe_r13_comb_nojumua.csv": "ROUND 13 PROBE: probe_r11_lvcl_fri (0.750) + COMB on Friday forecast rows OUTSIDE the "
                                          "Jumu'ah window (target within Dhuhr -90..+90 excluded; cycles 15:55, 18:33, 20:25, 264 "
                                          "rows); Saturday identical. (score - 0.750) x 4 = COMB's change on Friday's ordinary hours. "
                                          "Rule: <= 0.750 keep COMB on Saturday; > 0.750 remove it. Logged BEFORE upload",
            "sub_r13_nocomb_hedge.csv": "ROUND 13 NO-COMB HEDGE twin: probe_r11_lvcl_fri + Saturday D hedge (Saturday rows = "
                                        "sub_r10_hedge); used with probe_r11_lvcl_fri if the COMB probe scores above 0.750; public "
                                        "must equal 0.750. Logged BEFORE upload",
        }
        done = set(pd.read_csv(ev.LOG_PATH).file)
        for n in NEW:
            if n in done:
                say(f"  {n} already in the log: not appended again")
                continue
            ev.log_prediction(n, R[n], note=notes[n])
            say(f"  logged {n}")


if __name__ == "__main__":
    main("--log" in sys.argv)
