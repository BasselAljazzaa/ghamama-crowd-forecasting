"""Round 12b / 12c (my follow-up brief): check, audit and log the new pairs BEFORE upload.

    python methods/r12b_files.py [--log]

sub_r12b_combined.csv  probe_r11_lvcl_fri.csv (public 0.750) + forecast COMB on BOTH days (cameras A-H)
sub_r12b_hedge.csv     sub_r12b_combined + the Saturday D hedge (as sub_r12_hedge)
sub_r12c_combined.csv  Friday rows of probe_r11_lvcl_fri + Saturday rows of sub_r12_combined (fallback)
sub_r12c_hedge.csv     its Saturday hedge twin (Saturday rows of sub_r12_hedge)

Checks: validation, byte-for-byte rebuild, rebuild with sample_submission.csv unreadable, the row identities
the brief asks for, the forward-rule audit of COMB on the real test (both days), and the bench prediction:
round 11 references, design "recommended" (forecast + missing from T, hidden + hidden-future from J), with
Friday hidden = LV-CL (as probe P2's bench) and the forecast part = COMB on the files' days.
With --log: one row per file appended to submissions/prediction_log.csv (append only).
Output: reports/figures/round12b_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round12b_files.txt")
FILES = {  # name -> (base bench, forecast COMB layouts)
    "sub_r12b_combined.csv": ("combined", ("Fri", "Sat")),
    "sub_r12b_hedge.csv": ("hedge", ("Fri", "Sat")),
    "sub_r12c_combined.csv": ("combined", ("Sat",)),
    "sub_r12c_hedge.csv": ("hedge", ("Sat",)),
}
P2_PUBLIC = 0.750
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def read(n):
    p = os.path.join(C.SUB_DIR, n)
    if not os.path.exists(p) and n in getattr(C, "RETIRED_SPECS", {}):   # deleted in the round 12 clean-up
        return C.compose(C.RETIRED_SPECS[n])                              # rebuilt in memory from its recipe
    return pd.read_csv(p).set_index("id").people


def res(h):
    return ev.Result(ev.score_table(h), h, "bench", 0, "fold_full")


def benches():
    from methods import r10_files as F10
    from methods import r11_files as F11
    R10 = F10.bench()
    p2 = F11.r10_benches()["probe_r11_lvcl_fri.csv"].holes          # P2's bench (round 11 references)
    hedge = ev.rescore(R10["sub_r10_hedge.csv"].holes)
    fri_hid = p2[(p2.kind == "hidden") & (p2.layout == "Fri")].set_index("id").pred
    m = ((hedge.kind == "hidden") & (hedge.layout == "Fri")).values
    hedge.loc[m, "pred"] = fri_hid.reindex(hedge.id[m]).values      # hedge base = P2's Friday + r10 hedge's Saturday
    assert np.isfinite(hedge.pred).all()
    base = {"combined": p2, "hedge": hedge}
    B = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))
    T = B["T"].set_index("id")
    out = {"probe_r11_lvcl_fri.csv": res(p2.copy())}
    for n, (b, lays) in FILES.items():
        h = base[b].copy()
        m = ((h.kind == "forecast") & h.layout.isin(lays)).values
        ids = h.id[m]
        assert np.allclose(h.pred[m].values, T.v2.reindex(ids).values, atol=1e-9), "bench forecast part != v2"
        h.loc[m, "pred"] = T.COMB.reindex(ids).values
        assert np.isfinite(h.pred).all()
        out[n] = res(h)
    return out


def main(log=False):
    say("# Round 12b / 12c files: checks")
    h = C.holes().set_index("id")
    fri, sat = h.index[h.recording == C.FRI], h.index[h.recording == C.SAT]
    P2, R12, R12H = read("probe_r11_lvcl_fri.csv"), read("sub_r12_combined.csv"), read("sub_r12_hedge.csv")
    eq = lambda a, b, ix: bool((a.reindex(ix) == b.reindex(ix)).all())  # noqa: E731
    for n in FILES:
        s = read(n)
        C.validate(s)
        rebuilt = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
        ch = C.changed_rows(s, P2).groupby(level=[0, 1]).sum()
        say(f"{n}: {C.SPECS[n].purpose}")
        say(f"  validated; rebuilt byte for byte: {rebuilt}; rows changed vs probe_r11_lvcl_fri: "
            + ", ".join(f"{k[0][6:8]} {k[1]} {v}" for k, v in ch.items()))
    bc, bh, cc, chh = (read(n) for n in FILES)
    say("  identities:")
    say(f"    12b combined: Saturday rows == sub_r12_combined: {eq(bc, R12, sat)}")
    say(f"    12b hedge: Friday rows == 12b combined: {eq(bh, bc, fri)}; Saturday rows == sub_r12_hedge: {eq(bh, R12H, sat)}")
    say(f"    12c combined: Friday == probe_r11_lvcl_fri: {eq(cc, P2, fri)}; Saturday == sub_r12_combined: {eq(cc, R12, sat)}")
    say(f"    12c hedge: Friday == probe_r11_lvcl_fri: {eq(chh, P2, fri)}; Saturday == sub_r12_hedge: {eq(chh, R12H, sat)}")
    sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    tmp = sp + ".hidden_r12b"
    os.rename(sp, tmp)
    try:
        C._cache.clear()
        same = all(C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read() for n in FILES)
    finally:
        os.rename(tmp, sp)
    say(f"  all four rebuilt byte for byte with sample_submission.csv unreadable: {same}")
    say("\n# Forward-rule audit of COMB on the real test, BOTH days (PP model and surge template)")
    base = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_idea__real.pkl")).set_index("id")
    for mode in ("scrambled", "full"):
        x = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r12_idea__real__{mode}.pkl")).set_index("id")
        for lay, rec in ev.LAYOUTS.items():
            ix = base.index[base.recording == rec]
            d = max(np.nanmax(np.abs(x[c].reindex(ix).values - base[c].reindex(ix).values)) for c in ("v2_raw", "PP_raw", "b"))
            say(f"  PP, {lay}, view {mode:9s}: max change {d:.2e} on {len(ix)} forecast holes")
    from methods import r12_followup as FU
    sur = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_surge__real.pkl")).set_index("id")
    scr = FU.surge_rerun("real", 3.0, "scrambled")
    for lay, rec in ev.LAYOUTS.items():
        ix = sur.index[(sur.recording == rec) & np.isfinite(sur.SS)]
        say(f"  SS, {lay}, future scrambled: max change {np.nanmax(np.abs(scr.SS.reindex(ix).values - sur.SS.reindex(ix).values)):.2e} "
            f"on {len(ix)} rows with a template value")
    say("  SS reads train.csv's full days only (templates, onset priors) and the target view up to `now`; the PP model "
        "is trained like v2 (train.csv + released rows of both test days: 'Models may be trained on any released row').")
    R = benches()
    say("\n# Bench predictions (round 11 references; design recommended): score Fri / Sat / All | forecast Fri / Sat")
    for n, r in R.items():
        t = r.table
        say(f"{n:24s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:6]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))
    t0 = R["probe_r11_lvcl_fri.csv"].table.loc["Fri", "score"]
    say(f"\n# Expected public = {P2_PUBLIC} (probe_r11_lvcl_fri) + Friday bench change")
    for n in FILES:
        d = R[n].table.loc["Fri", "score"] - t0
        say(f"  {n}: Friday bench change {d:+.4f} -> expected public about {P2_PUBLIC + d:.3f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "sub_r12b_combined.csv": "ROUND 12b COMBINED: probe_r11_lvcl_fri (public 0.750) + forecast COMB on BOTH days, cams "
                                     "A-H (log-mean of PP post-prayer model and SS-G surge template x v2, exit windows). "
                                     "(public - 0.750) x 4 = COMB's Friday forecast change on the real test week. Bench: round "
                                     "11 references, design recommended; logged BEFORE upload",
            "sub_r12b_hedge.csv": "ROUND 12b HEDGE twin: sub_r12b_combined + Saturday D hedge (as sub_r12_hedge); Saturday-only "
                                  "change: public must equal sub_r12b_combined; for selection only; logged BEFORE upload",
            "sub_r12c_combined.csv": "ROUND 12c FALLBACK (not to upload unless sub_r12b_combined scores above 0.750): Friday rows "
                                     "of probe_r11_lvcl_fri + Saturday rows of sub_r12_combined (COMB on Saturday only); public "
                                     "would equal 0.750; logged BEFORE any upload",
            "sub_r12c_hedge.csv": "ROUND 12c FALLBACK HEDGE twin: sub_r12c_combined + Saturday D hedge (Saturday rows of "
                                  "sub_r12_hedge); logged BEFORE any upload",
        }
        done = set(pd.read_csv(ev.LOG_PATH).file)
        for n in FILES:
            if n in done:
                say(f"  {n} already in the log: not appended again")
                continue
            ev.log_prediction(n, R[n], note=notes[n])
            say(f"  logged {n}")


if __name__ == "__main__":
    main("--log" in sys.argv)
