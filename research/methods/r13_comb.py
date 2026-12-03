"""
Round 13, step 1: where COMB (round 12 forecast) is worse / better than v2 on the Friday benches, inside and
outside the Jumu'ah window (target minute within Dhuhr -90..+90; reports/round_13_designs.md, section 1), and
what COMB changes on the real Friday. Descriptive; the probe's decision rule is my.
Inputs: cache/r12_parts_followup.pkl. Output: reports/figures/round13_comb.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r12_bench as RB  # noqa: E402
from methods import r12_dissect as DS  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_comb.txt")
JUM = (-90, 90)
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def in_jumuah(df: pd.DataFrame) -> np.ndarray:
    """Friday rows whose target minute is within Dhuhr -90..+90."""
    d = np.array([ev.prayer_times(x)["dhuhr"] for x in df.day])
    off = df.minute_of_day.values - d
    return ((df.weekday == "Fri").values & (off >= JUM[0]) & (off <= JUM[1]))


def contrib(q, c, w, tot):
    return (np.sum(w * np.abs(q.y - q[c])) - np.sum(w * np.abs(q.y - q.v2))) / tot


def main():
    B = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))
    V = RB.views(B)
    say("# Round 13 step 1: COMB vs v2 on the Friday benches (and Saturday for comparison)")
    say("# 'share' = the subset's share of the bench's reference error; 'effect' = change of the bench ratio coming from "
        "the subset (adds up to the total)")
    for b in ("J-Fri", "Jrich-Fri", "Jsparse-Fri", "FBR+-Fri", "T-Fri", "FBR+-Sat", "J-Sat", "T-Sat"):
        d, w = V[b]
        w = np.ones(len(d)) if w is None else np.asarray(w)
        d = d.reset_index(drop=True)
        d = d.join(DS.annotate(d)[["prayer", "grp", "hb", "now_ph"]])
        tot = np.sum(w * np.abs(d.y - d.ref_score))
        jm = in_jumuah(d)
        say(f"\n## {b}: v2 {S.ratio(d, 'v2', w):.3f}  COMB {S.ratio(d, 'COMB', w):.3f} (effect {contrib(d, 'COMB', w, tot):+.4f}); "
            f"PP {contrib(d, 'PP', w, tot):+.4f}, SS-G {contrib(d, 'SS-G', w, tot):+.4f}")
        for lab, m in (("inside Jumu'ah window", jm), ("outside", ~jm)):
            if m.sum() == 0:
                continue
            q, wq = d[m], w[m]
            say(f"   {lab:22s} n {m.sum():5d} share {np.sum(wq * np.abs(q.y - q.ref_score)) / tot:.2f}: COMB effect "
                f"{contrib(q, 'COMB', wq, tot):+.4f} (PP {contrib(q, 'PP', wq, tot):+.4f}, SS-G {contrib(q, 'SS-G', wq, tot):+.4f}); "
                f"ratio inside {S.ratio(q, 'v2', wq):.3f} -> {S.ratio(q, 'COMB', wq):.3f}")
        for by in ("prayer", "grp", "hb"):
            say(f"   by {by}: " + "  ".join(
                f"{k} {contrib(q, 'COMB', w[d.index.get_indexer(q.index)], tot):+.4f}" for k, q in d.groupby(by)))
        if b in ("J-Fri", "FBR+-Fri", "T-Fri"):
            pb = S.paired(d[~jm].reset_index(drop=True), "COMB", "v2", w[~jm]) if (~jm).sum() else None
            if pb:
                say(f"   outside the window, paired: {S.fmt(pb)}")
    # real Friday: what COMB changes
    R = B["R"]
    R = R[R.unit.isin(ev.SCORED_UNITS)].reset_index(drop=True)
    say("\n## real test: COMB - v2 (people), forecast cams A-H")
    for lay in ("Fri", "Sat"):
        q = R[R.layout == lay]
        jm = in_jumuah(q)
        for lab, m in (("inside", jm), ("outside", ~jm)):
            if m.sum() == 0:
                continue
            x = q[m]
            ch = np.abs(x.COMB - x.v2) > 1e-9
            say(f"   {lay} {lab:7s}: {int(ch.sum()):4d} of {len(x):4d} rows changed; mean |COMB - v2| {np.mean(np.abs(x.COMB - x.v2)):6.2f}; "
                f"sum |COMB - v2| {np.sum(np.abs(x.COMB - x.v2)):8.0f}; mean log change {np.mean(np.log(np.clip(x.COMB, .5, None) / np.clip(x.v2, .5, None))):+.3f}; "
                f"sum |v2 - ref| {np.sum(np.abs(x.v2 - x.reference)):8.0f}")
        say(f"   {lay} per cycle: " + "  ".join(
            f"{int(n // 60)}:{int(n % 60):02d} {np.sum(np.abs(g.COMB - g.v2)):6.0f}{'*' if in_jumuah(g).all() else ''}"
            for n, g in q.groupby("now_minute_of_day")) + "   (* = inside the window; sum |change| in people)")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
