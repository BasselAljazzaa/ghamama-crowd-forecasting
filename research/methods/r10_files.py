"""Round 10: check and log the combined file and its Saturday-hedge twin (BEFORE upload).

Run from the project root:  python methods/r10_files.py [--log]

  1. rows changed against sub_r6_safe_m4.csv / sub_r6_hedge_m4.csv (only missing CDH rows and Saturday D
     hidden rows may change);
  2. forward rows (forecast, hidden-future) byte-identical to the already audited round 6 files, and the
     causal Saturday D hidden-future factor audited again (Saturday scrambled after `now`);
  3. the files do not depend on sample_submission.csv (no code path reads it; and the composed values
     are unchanged when the sample file is unreadable);
  4. bench predictions, design "recommended" as rounds 6-7 (forecast + missing from the test-week bench,
     hidden + hidden-future from both_weeks_jit, level factors replayed as recipes), with each part's own
     contribution;
  5. with --log: append one row per file to submissions/prediction_log.csv (append only).
Output: reports/figures/round10_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402
from methods import r6_files as F6  # noqa: E402
from methods import r7_files as F7  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round10_files.txt")
NEW = ("sub_r10_combined.csv", "sub_r10_hedge.csv")
TWIN_OF = {"sub_r10_combined.csv": "sub_r6_safe_m4.csv", "sub_r10_hedge.csv": "sub_r6_hedge_m4.csv"}
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def read(n):
    return pd.read_csv(os.path.join(C.SUB_DIR, n)).set_index("id").people


def _res(h):
    return ev.Result(ev.score_table(h), h, "bench", 0, "fold_full")


def bench():
    P = F7.bench_parts()
    R10 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    HJ = R10["HJ"].set_index("id")
    MS = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))["MS"]["T"].set_index("id")

    def with_lv(res):
        """Saturday D hidden rows: LV-CL's shape, the file's own day level (its pred / H6 is constant per
        recording: H6 in the safe file, H6 x (v2 sum / H6 sum) x recipe factor in the hedge)."""
        x = res.holes.copy()
        m = ((x.kind == "hidden") & (x.layout == "Sat") & (x.unit == "cam_D")).values
        ids = x.id[m]
        lv, h6 = HJ["LV-CL"].reindex(ids).values, HJ["H6"].reindex(ids).values
        assert np.isfinite(lv).all(), "bench ids do not match"
        x.loc[m, "pred"] = x.pred[m].values / h6 * lv
        return _res(x)

    def with_cdh(res):
        x = res.holes.copy()
        m = (x.kind == "missing").values
        v = MS["M-CDH"].reindex(x.id[m]).values
        assert np.isfinite(v).all(), "missing bench ids do not match"
        x.loc[m, "pred"] = v
        return _res(x)

    def rec(fc, miss, bw):
        return ev.combine_kinds({"forecast": fc, "missing": miss, "hidden": bw, "hidden-future": bw}, "recommended")

    cdh = with_cdh(P["m4tw"])
    return {"sub_r6_safe_m4.csv": rec(P["v2tw"], P["m4tw"], P["safe_bw"]),
            "sub_r6_hedge_m4.csv": rec(P["v2tw"], P["m4tw"], P["hedge_bw"]),
            "  safe + CDH only": rec(P["v2tw"], cdh, P["safe_bw"]),
            "  safe + LV-CL only": rec(P["v2tw"], P["m4tw"], with_lv(P["safe_bw"])),
            "sub_r10_combined.csv": rec(P["v2tw"], cdh, with_lv(P["safe_bw"])),
            "sub_r10_hedge.csv": rec(P["v2tw"], cdh, with_lv(P["hedge_bw"]))}


def no_sample_dependency():
    """Compose the new files with sample_submission.csv made unreadable (renamed for the check)."""
    p = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    tmp = p + ".hidden_for_check"
    os.rename(p, tmp)
    try:
        C._cache.clear()
        same = all(C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read() for n in NEW)
    finally:
        os.rename(tmp, p)
    return same


def main(log=False):
    for n in NEW:
        s = read(n)
        C.validate(s)
        say(f"{n}: {C.SPECS[n].purpose}")
        say(f"  rows changed vs {TWIN_OF[n]}: " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}"
                                                         for k, v in C.changed_rows(s, read(TWIN_OF[n])).items()))
    a, b = read(NEW[0]), read(NEW[1])
    say("  sub_r10_hedge vs sub_r10_combined: " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}"
                                                           for k, v in C.changed_rows(b, a).items()))
    h = C.holes().set_index("id")
    fwd = h.index[h.kind.isin(ev.FORWARD_KINDS)]
    for n in NEW:
        same = (read(n).reindex(fwd) == read(TWIN_OF[n]).reindex(fwd)).all()
        say(f"  {n}: forecast + hidden-future rows identical to {TWIN_OF[n]} (audited in rounds 2 and 6): {bool(same)}")
    x, y = F6.audit_causal()
    say(f"  Saturday D hidden-future factor audit: max change with Saturday scrambled after now {x:.2e}; untruncated {y:.2e}")
    say(f"  rebuilt identically with sample_submission.csv unreadable: {no_sample_dependency()}")
    say("\nbyte-for-byte rebuild check:\n" + C.check().to_string(index=False))
    R = bench()
    say("\n# Bench predictions (design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for n, r in R.items():
        t = r.table
        say(f"{n:24s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:4]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))
    base = R["sub_r6_safe_m4.csv"].table
    for n in ("  safe + CDH only", "  safe + LV-CL only", "sub_r10_combined.csv"):
        t = R[n].table
        say(f"  contribution {n.strip():20s}: Sat {t.loc['Sat', 'score'] - base.loc['Sat', 'score']:+.4f}  "
            f"Fri {t.loc['Fri', 'score'] - base.loc['Fri', 'score']:+.4f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "sub_r10_combined.csv": "ROUND 10 COMBINED: sub_r6_safe_m4 + missing CDH (v2 alone on C/D/H where group = "
                                    "straight line; both days) + Saturday D hidden block level LV-CL (big-camera "
                                    "climatology level averaged with H6 per block; day level unchanged). Friday change "
                                    "= CDH only (~0.000), so public should be about 0.761; logged BEFORE upload; "
                                    "design recommended",
            "sub_r10_hedge.csv": "ROUND 10 HEDGE twin: sub_r10_combined + Saturday D hedge as sub_r6_hedge_m4 (hidden "
                                 "mean = v2 x 1.07 with LV-CL's shape; hidden-future causal per-cycle factor); "
                                 "Saturday-only change: public must equal sub_r10_combined; logged BEFORE upload",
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
