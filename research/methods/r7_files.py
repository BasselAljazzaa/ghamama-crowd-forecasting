"""Round 7: build, check and log the round 7 upload files (BEFORE upload).

Run from the project root:  python methods/r7_files.py [--log]
Writes the files with methods/compose.py, validates them, checks the byte-for-byte rebuild, audits the
causal Saturday D factor again, computes the bench predictions (design "recommended": forecast and
missing from the test-week bench, hidden and hidden-future from both_weeks_jit; level factors replayed
as recipes, as in round 6) and writes reports/figures/round7_files.txt. With --log, appends the rows
to submissions/prediction_log.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402
from methods import r6_bench_files as BF  # noqa: E402
from methods import r6_files as F6  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round7_files.txt")
NEW = ("sub_r7_safe.csv", "sub_r7_hedge.csv", "probe_r7_fc_chronos2.csv", "sub_r7_safe_noext.csv",
       "sub_r7_hedge_noext.csv")
BASE = "sub_r6_safe_m4.csv"
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def _res(h):
    return ev.Result(ev.score_table(h), h, "bench", 0, "fold_full")


def bench_parts():
    """Bench Results per part (same holes as the earlier rounds' bench runs)."""
    Rb, logs, v2tw = BF.load()
    safe_bw, _ = BF.build(Rb, logs, "recipe")
    hedge_bw, _ = BF.build(Rb, logs, "recipe", "recipe")
    # HF-MIX on the bench: the same formula as compose._hfmix, on the bench's v2 and C2P forecasts
    ts = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r7_ts__both_weeks_jit.pkl"))
    h = ts[ts.kind == "hidden-future"].copy()
    h["v2"] = Rb["v2"].holes.set_index("id").pred.reindex(h.id).values
    key = h.recording + "|" + h.now_minute_of_day.astype(int).astype(str) + "|" + h.unit
    L = h.groupby(key).v2.transform("mean")
    s = h.C2P.astype(float)
    ok = np.isfinite(s).groupby(key).transform("all")
    mix = 0.5 * h.v2 + 0.5 * np.where(ok, L * s / s.groupby(key).transform("mean"), L)
    ratio = pd.Series((mix / h.v2).values, index=h.id.values)

    def with_mix(res):
        x = res.holes.copy()
        m = (x.kind == "hidden-future").values
        x.loc[m, "pred"] = x.pred[m].values * ratio.reindex(x.id[m]).values
        return _res(x)

    # missing on the test-week bench
    R6 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r6_missing.pkl"))["testweek"]
    m4tw = R6["M4 v2+group"]
    vv = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r7_v2var__testweek.pkl")).set_index("id")
    x = m4tw.holes.copy()
    m = (x.kind == "missing").values
    grp = R6["M1 group"].holes.set_index("id").pred
    x.loc[m, "pred"] = 0.5 * vv["MB-AEF"].reindex(x.id[m]).values + 0.5 * grp.reindex(x.id[m]).values
    m4aef_tw = _res(x)
    # Chronos-2 forecast on the test-week bench (reference where it cannot run)
    tw = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r7_ts__testweek.pkl")).set_index("id")
    x = v2tw.holes.copy()
    m = (x.kind == "forecast").values
    c2 = tw.C2.reindex(x.id[m]).astype(float)
    x.loc[m, "pred"] = np.where(np.isfinite(c2), c2, x.reference[m])
    c2_tw = _res(x)
    return dict(v2tw=v2tw, m4tw=m4tw, m4aef_tw=m4aef_tw, c2_tw=c2_tw, safe_bw=safe_bw, hedge_bw=hedge_bw,
                safe_bw_mix=with_mix(safe_bw), hedge_bw_mix=with_mix(hedge_bw))


def bench():
    P = bench_parts()

    def rec(fc, miss, bw):
        return ev.combine_kinds({"forecast": fc, "missing": miss, "hidden": bw, "hidden-future": bw}, "recommended")
    return {BASE: rec(P["v2tw"], P["m4tw"], P["safe_bw"]),
            "sub_r6_hedge_m4.csv": rec(P["v2tw"], P["m4tw"], P["hedge_bw"]),
            "sub_r7_safe.csv": rec(P["v2tw"], P["m4aef_tw"], P["safe_bw_mix"]),
            "sub_r7_hedge.csv": rec(P["v2tw"], P["m4aef_tw"], P["hedge_bw_mix"]),
            "probe_r7_fc_chronos2.csv": rec(P["c2_tw"], P["m4tw"], P["safe_bw"]),
            "sub_r7_safe_noext.csv": rec(P["v2tw"], P["m4aef_tw"], P["safe_bw"]),
            "sub_r7_hedge_noext.csv": rec(P["v2tw"], P["m4aef_tw"], P["hedge_bw"])}


def main(log=False):
    v2 = C.source("v2")
    base = pd.read_csv(os.path.join(C.SUB_DIR, BASE)).set_index("id").people
    for n in NEW:
        path = C.write(n)
        s = pd.read_csv(path).set_index("id").people
        C.validate(s)
        say(f"wrote {n}: {C.SPECS[n].purpose}")
        say(f"  rows changed vs {BASE}: " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}"
                                                   for k, v in C.changed_rows(s, base).items()))
    safe, hedge = (pd.read_csv(os.path.join(C.SUB_DIR, f)).set_index("id").people for f in NEW[:2])
    say("  sub_r7_hedge vs sub_r7_safe: " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}"
                                                     for k, v in C.changed_rows(hedge, safe).items()))
    say("\nbyte-for-byte rebuild check:\n" + C.check().to_string(index=False))
    a, b = F6.audit_causal()
    say(f"\nSaturday D hidden-future factor audit: max change, Saturday scrambled after now {a:.2e}; untruncated {b:.2e}")
    R = bench()
    say("\n# Bench predictions (design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for n, r in R.items():
        t = r.table
        say(f"{n:26s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:4]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "sub_r7_safe.csv": "ROUND 7: sub_r6_safe_m4 + hidden-future HF-MIX (v2 level, half v2 shape + half Chronos-2 "
                               "prayer-covariate partner shape) + missing M4 with the A/E/F missing model; both days; logged "
                               "BEFORE upload; passes if public <= 0.761; candidate SAFE pick; design recommended",
            "sub_r7_hedge.csv": "ROUND 7: sub_r7_safe + Saturday D hedge (as sub_r6_hedge_m4); Saturday-only change: public "
                                "must equal sub_r7_safe (also tests that the public board holds no Saturday row); logged "
                                "BEFORE upload; candidate HEDGE pick",
            "probe_r7_fc_chronos2.csv": "ROUND 7 DIAGNOSTIC: sub_r6_safe_m4 with forecast = Chronos-2 zero-shot (no prayer "
                                        "information); (score - 0.761) x 4 = Chronos-2 forecast ratio - v2's (0.724) on Friday; "
                                        "logged BEFORE upload; never a final pick",
            "sub_r7_safe_noext.csv": "ROUND 7 ALTERNATIVE to sub_r7_safe WITHOUT any pretrained model (no HF-MIX): "
                                     "sub_r6_safe_m4 + missing M4 with the A/E/F missing model; upload instead of "
                                     "sub_r7_safe only if you rule out the pretrained model; passes if public <= 0.761; "
                                     "logged BEFORE upload",
            "sub_r7_hedge_noext.csv": "ROUND 7 ALTERNATIVE to sub_r7_hedge without any pretrained model: "
                                      "sub_r7_safe_noext + Saturday D hedge; public must equal sub_r7_safe_noext; "
                                      "logged BEFORE upload",
        }
        done = set(pd.read_csv(ev.LOG_PATH).file)
        todo = [n for n in NEW if n not in done]
        for n in todo:
            ev.log_prediction(n, R[n], note=notes[n])
        print("logged", len(todo), "rows:", todo)
    return R


if __name__ == "__main__":
    main("--log" in sys.argv)
