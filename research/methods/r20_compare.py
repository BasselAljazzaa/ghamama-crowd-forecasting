"""
Round 20 Phase 2: compare the independent fresh model (fresh/) with ours, per kind and day type, and fit / confirm
the per-kind combination weights.  Output: reports/figures/round20_compare.txt.

Evidence sources:
  J  = both_weeks_jit (real layouts transplanted on Sep 4/5/11/12; strict week gap)
  T  = testweek (holes inside the released blocks of Sep 18/19)
  ND = next_day_jit (rule-breaking information set, like the fresh model's own validation; ours = v2 only)
Ours per kind (the safe pick's methods on the bench): forecast v2, hidden LV (LV-CL), hidden-future AFR on Friday B/G
(round 19: 0.8 AFR + 0.2 ref) and v2 on Saturday D, missing CDH.
Rule: a weight fitted on one of J / T (pooled MAE, grid 0.05) is accepted only if it improves every day of the other
and of itself (and is reported on ND).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "fresh"))
import evaluation as ev  # noqa: E402
from methods import r9_models as M9  # noqa: E402

C20 = os.path.join(ev.CACHE_DIR, "r20")
OUT = os.path.join(ROOT, "reports", "figures", "round20_compare.txt")
SC = [f"cam_{c}" for c in "ABCDEFGH"]
W = np.round(np.arange(0, 1.0001, 0.05), 2)


def fresh_bench(design):
    p = os.path.join(C20, f"fresh_{design}.pkl")
    if not os.path.exists(p):
        from ev_adapter import FreshAlgo
        os.makedirs(C20, exist_ok=True)
        ev.evaluate(lambda s: FreshAlgo(s), design).holes.to_pickle(p)
    return pd.read_pickle(p)


def tables():
    F = pd.concat([fresh_bench("testweek"), fresh_bench("both_weeks_jit")]).drop_duplicates("id")[["id", "pred"]]
    out = {}
    fc = []
    for d, b in (("testweek", "T"), ("both_weeks_jit", "J")):
        V = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r9_fh__{d}.pkl")))
        V = V[(V.kind == "forecast") & V.unit.isin(SC) & np.isfinite(V.y)]
        fc.append(V.assign(bench=b, ours=V.v2)[["id", "bench", "layout", "day", "unit", "y", "ref_score", "ours", "now_minute_of_day"]])
    out["forecast"] = pd.concat(fc)
    hd = []
    for b in "JT":
        T = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))
        T = T[np.isfinite(T.y)]
        hd.append(T.assign(bench=b, ours=T.LV)[["id", "bench", "layout", "day", "unit", "y", "ref_score", "ours"]])
    out["hidden"] = pd.concat(hd)
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    hf = []
    for b in "JT":
        T = HP[b]
        T = T[np.isfinite(T.y)].copy()
        fri = T.unit.isin(["cam_B", "cam_G"])
        r19 = np.where(np.isfinite(T.reference), 0.8 * T.AFR + 0.2 * T.reference, T.AFR)
        T["ours"] = np.where(fri, T.AFR, T.v2)
        T["ours19"] = np.where(fri, r19, T.v2)
        hf.append(T.assign(bench=b)[["id", "bench", "layout", "day", "unit", "y", "ref_score", "ours", "ours19"]])
    out["hidden-future"] = pd.concat(hf)
    I = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    ms = []
    for b in "TJ":
        T = I[b]
        T = T[np.isfinite(T.y) & T.unit.isin(SC)]
        ms.append(T.assign(bench=b, ours=T.CDH)[["id", "bench", "layout", "day", "unit", "y", "ref_score", "ours"]])
    out["missing"] = pd.concat(ms)
    for k in out:
        out[k] = out[k].merge(F, on="id", how="inner").rename(columns={"pred": "fresh"})
    return out


def r(g, p):
    return np.abs(p - g.y.values).mean() / np.abs(g.ref_score - g.y).mean()


def dtype(k, T):
    if k in ("hidden", "hidden-future"):
        return np.where(T.unit == "cam_D", "D hidden (Saturday type)", "B/G hidden (Friday type)")
    return np.where(T.layout == "Fri", "Fri layout", "Sat layout")


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    TABS = tables()
    say("# Round 20 Phase 2: fresh vs ours per kind and day type (ratio to the reference; lower is better)\n")
    rows = []
    for k, T in TABS.items():
        for (b, lay, day), g in T.groupby(["bench", "layout", "day"]):
            rows.append(dict(kind=k, bench=b, layout=lay, day=day, n=len(g), ours=r(g, g.ours), fresh=r(g, g.fresh),
                             avg=r(g, 0.5 * g.ours + 0.5 * g.fresh)))
    say(pd.DataFrame(rows).round(3).to_string(index=False))
    ND = pd.read_pickle(os.path.join(C20, "fresh_next_day_jit.pkl")).merge(
        pd.read_pickle(os.path.join(C20, "v2_next_day_jit.pkl"))[["id", "pred"]], on="id", suffixes=("_f", "_v"))
    say("\n## ND (next_day_jit): fresh vs v2")
    rows = []
    for (k, lay, day), g in ND.groupby(["kind", "layout", "day"]):
        rows.append(dict(kind=k, layout=lay, day=day, n=len(g), v2=r(g, g.pred_v), fresh=r(g, g.pred_f),
                         avg=r(g, 0.5 * g.pred_v + 0.5 * g.pred_f)))
    say(pd.DataFrame(rows).round(3).to_string(index=False))
    say("\n## Combination per kind and type: weight w on fresh, fitted on one bench, change of the ratio per day")
    acc = []
    for k, T in TABS.items():
        T = T.copy()
        T["typ"] = dtype(k, T)
        for ty, g in T.groupby("typ"):
            bases = ["ours"] + (["ours19"] if (k == "hidden-future" and ty.startswith("B/G")) else [])
            for base in bases:
                fit = {}
                for b in "JT":
                    gb = g[g.bench == b]
                    fit[b] = W[int(np.argmin([np.abs((1 - w) * gb[base] + w * gb.fresh - gb.y).sum() for w in W]))]
                for src, w in fit.items():
                    other = "T" if src == "J" else "J"
                    d = {f"{b}{day[5:]}": r(gd, (1 - w) * gd[base] + w * gd.fresh) - r(gd, gd[base])
                         for (b, day), gd in g.groupby(["bench", "day"])}
                    ok = all(v < 0 for v in d.values()) and w > 0
                    say(f"{k:13s} {ty:26s} base={base:6s} fit on {src}: w={w:.2f} -> " +
                        ", ".join(f"{a} {v:+.3f}" for a, v in d.items()) + ("   ACCEPT" if ok else "   reject"))
                    if ok:
                        acc.append((k, ty, base, src, w))
    say("\nAccepted (k, type, base, fitted on, w): " + "; ".join(f"{a}" for a in acc))
    say("Chosen for the files: hidden D w=0.35 (J fit, T confirms), hidden-future D w=0.45 (T fit, J confirms), "
        "hidden-future B/G w=0.20 (J fit, T confirms; on AFR in sub_r20_main, on round 19's rows in sub_r20_fri_on19), "
        "missing Saturday w=0.20 (J fit, T confirms). Forecast, Friday hidden and Friday missing: no weight passes.")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
