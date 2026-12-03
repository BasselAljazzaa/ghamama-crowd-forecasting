"""Round 12: check, audit and log the upload pair (BEFORE upload).

    python methods/r12_files.py [--log]

sub_r12_combined.csv  sub_r10_combined + Saturday forecast COMB (cameras A-H; Friday rows identical)
sub_r12_hedge.csv     sub_r10_hedge + the same Saturday forecast rows

For each file: validation, byte-for-byte rebuild, rows changed against its round 10 twin, Friday rows
identical, rebuild with sample_submission.csv unreadable, forward-rule audit of the new forecast part
(PP and SS on the real test with the future scrambled and with the untruncated view), and the bench prediction
(round 11 references, design "recommended" as rounds 6-11: forecast + missing from T, hidden + hidden-future
from J), with the forecast part replaced by COMB on the Saturday-layout holes. With --log: one row per file
appended to submissions/prediction_log.csv (append only).
Output: reports/figures/round12_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round12_files.txt")
FILES = {"sub_r12_combined.csv": "sub_r10_combined.csv", "sub_r12_hedge.csv": "sub_r10_hedge.csv"}
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def read(n):
    return pd.read_csv(os.path.join(C.SUB_DIR, n)).set_index("id").people


def res(h):
    return ev.Result(ev.score_table(h), h, "bench", 0, "fold_full")


def benches():
    from methods import r10_files as F10
    R = F10.bench()
    B = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))
    T = B["T"].set_index("id")
    out = {}
    for new, old in FILES.items():
        h = ev.rescore(R[old].holes)
        out[old] = res(h.copy())
        m = ((h.kind == "forecast") & (h.layout == "Sat")).values
        ids = h.id[m]
        assert np.allclose(h.pred[m].values, T.v2.reindex(ids).values, atol=1e-9), "bench forecast part != v2"
        h.loc[m, "pred"] = T.COMB.reindex(ids).values
        assert np.isfinite(h.pred).all()
        out[new] = res(h)
    return out


def audit():
    """PP (idea run) and SS on the real test: future scrambled / untruncated view vs the truncated run."""
    base = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_idea__real.pkl")).set_index("id")
    for mode in ("scrambled", "full"):
        p = os.path.join(ev.CACHE_DIR, f"r12_idea__real__{mode}.pkl")
        x = pd.read_pickle(p).set_index("id")
        for c in ("v2_raw", "PP_raw", "b"):
            d = np.nanmax(np.abs(x[c].reindex(base.index).values - base[c].values))
            say(f"  PP model, view {mode:9s}: max |{c} change| = {d:.2e} on {len(base)} real forecast holes")
    say("  SS: see reports/figures/round12_followup.txt (scrambled: 0.0 on 849 rows)")


def main(log=False):
    say("# Round 12 upload pair: checks")
    h = C.holes().set_index("id")
    fri = h.index[h.recording == C.FRI]
    for new, old in FILES.items():
        s, o = read(new), read(old)
        C.validate(s)
        rebuilt = C.to_csv_bytes(C.compose(C.SPECS[new])) == open(os.path.join(C.SUB_DIR, new), "rb").read()
        say(f"{new}: {C.SPECS[new].purpose}")
        say(f"  validated (4,457 ids in test.csv order, finite, >= 0); rebuilt byte for byte: {rebuilt}")
        ch = C.changed_rows(s, o)
        say("  rows changed vs " + old + ": " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in ch.items())
            + f" (total {int(ch.sum())})")
        say(f"  Friday rows identical to {old}: {bool((s.reindex(fri) == o.reindex(fri)).all())}")
    # sample file unreadable
    sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    tmp = sp + ".hidden_r12"
    os.rename(sp, tmp)
    try:
        C._cache.clear()
        same = all(C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read() for n in FILES)
    finally:
        os.rename(tmp, sp)
    say(f"  both files rebuilt byte for byte with sample_submission.csv unreadable: {same}")
    say("\n# Forward-rule audit of the new forecast part on the real test")
    audit()
    R = benches()
    say("\n# Bench predictions (round 11 references; design recommended): score Fri / Sat / All | forecast Fri / Sat")
    for n, r in R.items():
        t = r.table
        say(f"{n:24s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:6]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "sub_r12_combined.csv": "ROUND 12 COMBINED: sub_r10_combined + Saturday forecast COMB on cams A-H (log-mean of "
                                    "PP = post-prayer LightGBM in the exit window and SS-G = v2 x surge template 50/50 in "
                                    "the exit window). Friday rows identical, so public should equal sub_r10_combined "
                                    "(about 0.761). Bench: round 11 references, design recommended (forecast from T-Sat, "
                                    "-0.032); FBR+-Sat -0.035. Logged BEFORE upload",
            "sub_r12_hedge.csv": "ROUND 12 HEDGE twin: sub_r10_hedge + the same Saturday forecast rows (Saturday D hedge as "
                                 "before); Saturday-only change vs sub_r12_combined: public must equal it. Logged BEFORE "
                                 "upload",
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
