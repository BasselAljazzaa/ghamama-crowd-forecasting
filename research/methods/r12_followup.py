"""
Round 12, designs section 7: the COMB verdict, SS-G robustness and sensitivities (not selectable), the real-test
changes of the forecast part, and the forward-rule audit of SS on the real test.
Inputs: cache/r12_parts.pkl (methods/r12_bench.py); reruns methods/r12_surge.py for the sensitivities and audit.
Output: reports/figures/round12_followup.txt
"""
from __future__ import annotations

import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r12_bench as RB  # noqa: E402
from methods import r12_dissect as DS  # noqa: E402
from methods import r12_surge as SU  # noqa: E402
from methods import r12_models as M  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round12_followup.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def surge_rerun(design, sigma, mode="truncated"):
    n = len(M.folds_of(design))
    with ProcessPoolExecutor(max_workers=min(8, n)) as ex:
        res = list(ex.map(SU.run_one, [(design, i, mode, sigma) for i in range(n)]))
    return pd.concat(res, ignore_index=True).set_index("id")


def main():
    P = pd.read_pickle(RB.PARTS)
    B = P["B"]
    for b in B:
        B[b]["COMB"] = np.exp((np.log(np.clip(B[b].PP, 0.5, None)) + np.log(np.clip(B[b]["SS-G"], 0.5, None))) / 2)
        B[b]["chg_COMB"] = (np.abs(B[b].COMB - B[b].v2) > 1e-9).astype(int)
        B[b]["SS-G30"] = np.where(np.isfinite(B[b].SS_x), RB.geo(B[b].v2, B[b].SS_x, 0.7), B[b].v2)
        B[b]["SS-G70"] = np.where(np.isfinite(B[b].SS_x), RB.geo(B[b].v2, B[b].SS_x, 0.3), B[b].v2)
    V = RB.views(B)
    say("# Round 12 follow-up (designs section 7)")
    acc, weak, harm, res, na = RB.verdict(V, "COMB")
    say(f"\nCOMB = log-mean of PP and SS-G: {'ACCEPTED' if acc else 'rejected'}" + (f" (harm {harm})" if harm else ""))
    for b in RB.COND + RB.VETO + RB.INFO:
        say(f"   {b:12s} {S.fmt(res[b])}")
    acc2, _, _, res2, _ = RB.verdict(V, "COMB", base="SS-G")
    say("   COMB vs SS-G: " + "  ".join(f"{b} {res2[b][1]:+.3f} (P {res2[b][3]:.2f})" for b in RB.COND + RB.VETO))

    # robustness of SS-G
    say("\n## SS-G robustness (diagnostic): paired diff vs v2 by base cycle (FBR+-Sat: 9 shifts pooled)")
    d, w = V["FBR+-Sat"]
    d = d.join(DS.annotate(d)[["cyc", "prayer", "now_ph", "grp", "base_rec"]])
    tot = np.sum(w * np.abs(d.y - d.ref_score))
    for k, q in d.groupby("cyc"):
        wq = q.w.values
        say(f"   {k:28s} ref share {np.sum(wq * np.abs(q.y - q.ref_score)) / tot:.3f}  v2 {S.ratio(q, 'v2', wq):.3f}  SS-G {S.ratio(q, 'SS-G', wq):.3f}"
            f"  contribution to the gain {(np.sum(wq * np.abs(q.y - q['SS-G'])) - np.sum(wq * np.abs(q.y - q.v2))) / tot:+.4f}")
    sh = d.recording.str.extract(r"@Sat([+-]\d+)?$")[0].fillna("+0")
    say("   by layout shift (FBR+-Sat, both recordings): " + "  ".join(
        f"{s}:{S.ratio(q, 'SS-G', q.w.values) - S.ratio(q, 'v2', q.w.values):+.3f}" for s, q in d.groupby(sh)))
    for name in ("Jrich-Sat", "J-Sat", "T-Sat", "J-Fri", "T-Fri", "FBR+-Fri"):
        q, wq = V[name]
        q = q.join(DS.annotate(q)[["prayer", "grp"]])
        wq = np.ones(len(q)) if wq is None else wq
        q = q.assign(_w=wq)
        say(f"   {name:10s} by prayer: " + "  ".join(
            f"{p} {S.ratio(g, 'SS-G', g._w.values) - S.ratio(g, 'v2', g._w.values):+.3f}" for p, g in q.groupby("prayer") if len(g) > 50)
            + "  | by group: " + "  ".join(
            f"{p} {S.ratio(g, 'SS-G', g._w.values) - S.ratio(g, 'v2', g._w.values):+.3f}" for p, g in q.groupby("grp")))

    # sensitivities
    say("\n## sensitivities (not selectable): ratio diff vs v2")
    say(f"{'variant':16s}" + "".join(f"{b:>11s}" for b in RB.COND + RB.VETO + ["Jrich-Sat"]))
    rows = {"SS-G (lambda .5, sigma 3)": "SS-G", "SS share .3": "SS-G30", "SS share .7": "SS-G70", "SS alone in window": "SS"}
    for lab, c in rows.items():
        say(f"{lab:16s}" + "".join(f"{S.ratio(V[b][0], c, V[b][1]) - S.ratio(V[b][0], 'v2', V[b][1]):+11.3f}" for b in RB.COND + RB.VETO + ["Jrich-Sat"]))
    for sig in (2.0, 5.0):
        for b in ("D", "J", "T"):
            x = surge_rerun(RB.NAMES[b], sig)
            ss = x.SS.reindex(B[b].id).values
            B[b][f"SSs{sig:g}"] = np.where(np.isfinite(ss), RB.geo(B[b].v2, ss, 0.5), B[b].v2)
        V = RB.views(B)
        c = f"SSs{sig:g}"
        say(f"{'prior width ' + str(sig):16s}" + "".join(f"{S.ratio(V[b][0], c, V[b][1]) - S.ratio(V[b][0], 'v2', V[b][1]):+11.3f}" for b in RB.COND + RB.VETO + ["Jrich-Sat"]))

    # real test
    R = B["R"]
    say("\n## real test: forecast rows changed by SS-G (cameras A-H), per cycle; mean |change| in people and log")
    for lay in ("Sat", "Fri"):
        q = R[R.layout == lay] if "layout" in R else R[R.recording == ev.LAYOUTS[lay]]
        for n, g in q.groupby("now_minute_of_day"):
            ch = np.abs(g["SS-G"] - g.v2) > 1e-9
            if ch.any():
                say(f"   {lay} now {int(n // 60)}:{int(n % 60):02d} x_now {g.x_now.iloc[0]:+5.0f}: {ch.sum():3d} of {len(g)} rows, "
                    f"mean |change| {np.mean(np.abs(g['SS-G'] - g.v2)[ch]):6.1f}, mean log change {np.mean(np.log(g['SS-G'][ch] / g.v2[ch])):+.3f}; "
                    f"onset estimate - E: " + ", ".join(f"{u[-1]} {o:+.0f}" for u, o in g[ch].groupby("unit").ss_o_x.first().items()))
    # audit: SS on the real test with the future scrambled
    say("\n## forward-rule audit of SS on the real test (view after `now` scrambled x U(0.2, 5) and 10% blanked)")
    a = surge_rerun("real", 3.0, "scrambled")
    t = surge_rerun("real", 3.0, "truncated")
    base = R.set_index("id").SS_x
    for lab, x in (("scrambled", a), ("rerun truncated", t)):
        diff = np.nanmax(np.abs(x.SS.reindex(base.index).values - base.values))
        nn = int(np.isfinite(base).sum())
        same_nan = bool((np.isfinite(x.SS.reindex(base.index).values) == np.isfinite(base.values)).all())
        say(f"   {lab:16s}: max |SS change| = {diff:.2e} on {nn} rows with an SS value; same coverage: {same_nan}")
    pd.to_pickle(B, os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
