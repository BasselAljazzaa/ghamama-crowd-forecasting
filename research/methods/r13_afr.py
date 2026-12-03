"""
Round 13, wave 2: AFR, hidden-future from the visible cameras' v2 forecasts x the hidden camera's prayer-aligned
ratio to them over the same 15 minutes on allowed source days (reports/round_13_designs.md, section 3b).

Reads: v2's forecast predictions at the same `now` (computed by the harness from the view truncated at `now`),
the allowed sources (training days and earlier days; r10_level.hf_sources_ok) at the warped minutes. No row of
the target day after `now` is read (the target minutes only locate the window on the SOURCE days).
Output: cache/r13_afr__{J,T,D,R}.pkl, then scored with methods/r13_hf_bench.py's rule.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r13_hf_bench as HB  # noqa: E402
from methods import r13_hf_ideas as HI  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_afr.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def afr_target(t, srcs, fc):
    """fc: forecast rows of this target (recording, now, unit, horizon, v2)."""
    hf = t.holes[(t.holes.kind == "hidden-future") & t.holes.unit.isin(ev.SCORED_UNITS)]
    src = [S_ for S_ in srcs if LV.hf_sources_ok(S_, t.view)]
    out = pd.Series(np.nan, index=hf.id.values)
    for now, g in hf.groupby("now_minute_of_day"):
        now = int(now)
        f = fc[fc.now_minute_of_day == now]
        if not len(f):
            continue
        Mw = np.arange(now + 1, now + 16)
        for u, gu in g.groupby("unit"):
            rows = []
            for Y, fy in f.groupby("unit"):
                if Y == u:
                    continue
                r = LV.source_ratios(Mw, t.view.day, t.view.weekday, u, Y, src, 8)
                if r:
                    rows.append((0, Y, 0.0, r))
            if not rows:
                continue
            var = LV.pooled_var(rows)
            c = {Y: float(np.mean(r)) for _, Y, _, r in rows}
            w = {Y: 1.0 / (var[Y] + LV.V0) if Y in var else np.nan for Y in c}
            fill = np.nanmedian([x for x in w.values() if np.isfinite(x)]) if any(np.isfinite(x) for x in w.values()) else 1.0
            w = {Y: (x if np.isfinite(x) else fill) for Y, x in w.items()}
            piv = f[f.unit.isin(list(c))].pivot_table(index="horizon", columns="unit", values="v2")
            for h, row in gu.set_index("horizon").iterrows():
                if h not in piv.index:
                    continue
                vals = piv.loc[h].dropna()
                vals = vals[vals > 0]
                if not len(vals):
                    continue
                ws = np.array([w[Y] for Y in vals.index])
                a = np.array([np.log(vals[Y]) + c[Y] for Y in vals.index])
                out[row.id] = float(np.exp(np.sum(ws * a) / ws.sum()))
    return out


def run(b):
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))[b]
    fc_all = P[(P.kind == "forecast") & P.unit.isin(ev.SCORED_UNITS)][["recording", "now_minute_of_day", "unit", "horizon", "v2"]]
    parts = []
    for f, t, srcs in HI.targets_of(b):
        fc = fc_all[fc_all.recording == t.view.name]
        if t.holes.kind.eq("hidden-future").any():
            parts.append(afr_target(t, srcs, fc))
    s = pd.concat(parts)
    return s[~s.index.duplicated()]


def main():
    A = {b: run(b) for b in ("J", "T", "D", "R")}
    pd.to_pickle(A, os.path.join(ev.CACHE_DIR, "r13_afr.pkl"))
    P = pd.read_pickle(HB.PARTS)
    B, R = P["B"], P["R"]
    for b in ("J", "T", "D"):
        x = A[b].reindex(B[b].id).values
        B[b]["AFR_x"] = x
        B[b]["AFR"] = np.where(np.isfinite(x), HB.geo(B[b].v2, x), B[b].v2)
        B[b]["AFR alone"] = np.where(np.isfinite(x), x, B[b].v2)
    x = A["R"].reindex(R.id).values
    R["AFR_x"], R["AFR"] = x, np.where(np.isfinite(x), HB.geo(R.v2, x), R.v2)
    V = HB.views(B)
    say("# Round 13 wave 2: AFR (designs section 3b), same rule as section 3")
    say("coverage (share of HF holes with an AFR value): " + "  ".join(f"{b} {np.isfinite(V[b].AFR_x).mean():.2f}" for b in HB.COND + HB.VETO))
    ok, harm, res = HB.verdict(V, "AFR")
    say(f"\nAFR: {'ACCEPTED' if ok else 'rejected'}" + (f" (harm: {', '.join(harm)})" if harm else ""))
    for b in HB.COND + HB.VETO:
        say(f"   {b:9s} {S.fmt(res[b])}")
    say("   AFR alone (diagnostic): " + "  ".join(f"{b} {S.ratio(V[b], 'AFR alone') - S.ratio(V[b], 'v2'):+.3f}" for b in HB.COND + HB.VETO))
    for b in ("J-Sat", "T-Fri", "FBR+-Sat"):
        q = V[b]
        say(f"   {b} by horizon: " + "  ".join(f"{k} {S.ratio(g, 'AFR') - S.ratio(g, 'v2'):+.3f}" for k, g in q.groupby("hb")))
    say("   real test rows with AFR: " + "  ".join(f"{lay} {np.isfinite(R[R.layout == lay].AFR_x).sum()}/{(R.layout == lay).sum()}, mean log change "
                                                 f"{np.nanmean(np.log(R[R.layout == lay].AFR / R[R.layout == lay].v2.clip(.5))):+.3f}" for lay in ("Fri", "Sat")))
    P["acc"]["AFR"] = ok
    pd.to_pickle(P, HB.PARTS)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
