"""
Round 19 step 1: Friday error dissection per kind, with "what if we knew" oracles
(reports/round_19_designs.md, section 1). Bench tables only (truth known); nothing here is a prediction input.

Usage: python methods/r19_dissect.py [hidden] [hf] [forecast]  -> reports/figures/round19_dissect.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round19_dissect.txt")
lines = []
say = C.say_to(lines)


def R(q, col):
    return float(np.abs(q.y - q[col]).sum() / np.abs(q.y - q.ref_score).sum())


def phase(day, m):
    p = ev.prayer_times(day)
    best = None
    for k in ("dhuhr", "asr", "maghrib", "isha"):
        d = m - p[k]
        if d >= -45 and (best is None or d < best[1]):
            best = (k, d)
    if best is None:
        return "pre-dhuhr"
    k, d = best
    b = "-45..0" if d < 0 else "0..30" if d < 30 else "30..60" if d < 60 else "60+"
    return f"{k} {b}"


def hidden():
    say("# HIDDEN, Friday-type benches (B/G hidden). Base column LV = H6 + LV-CL block level = the safe pick's hidden")
    say("# method before the real-Friday-only factors (B x0.9274, Jumu'ah-window B x1.0451, G x1.1174).")
    for b in ("J", "T"):
        d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))
        d = d[d.unit.isin(["cam_B", "cam_G"]) & np.isfinite(d.y)].reset_index(drop=True)
        if not len(d):
            continue
        d["key"] = d.recording + "|" + d.unit + "|" + d.blk.astype(int).astype(str)
        d["dkey"] = d.recording + "|" + d.unit
        g = d.groupby("key")
        ym, pm, rm = g.y.transform("mean"), g.LV.transform("mean"), g.ref_score.transform("mean")
        d["O-blocklev"] = d.LV * ym / pm
        d["O-blockflat"] = ym
        d["O-refshape"] = d.ref_score * ym / rm.where(rm > 0, np.nan)
        gd = d.groupby("dkey")
        d["O-daylev"] = d.LV * gd.y.transform("sum") / gd.LV.transform("sum")
        d["ph"] = [phase(a, m) for a, m in zip(d.day, d.minute_of_day)]
        name = {"J": "HJ-Fri", "T": "HT-BG19"}[b]
        cols = ["H6", "LV", "O-daylev", "O-blocklev", "O-blockflat", "O-refshape"]
        for day, q in d.groupby("day"):
            say(f"\n## {name} {day}: n={len(q)}")
            say("   ratio  " + "  ".join(f"{c} {R(q, c):.3f}" for c in cols))
            den0 = np.abs(q.y - q.ref_score).sum()
            for u, qu in q.groupby("unit"):
                say(f"   {u}: ref-MAE share {np.abs(qu.y - qu.ref_score).sum() / den0:.2f}; "
                    + "  ".join(f"{c} {R(qu, c):.3f}" for c in cols)
                    + f"; level LV/truth {qu.LV.sum() / qu.y.sum():.3f}, ref/truth {qu.ref_score.sum() / qu.y.sum():.3f}")
                fs = np.exp(np.linspace(-0.4, 0.4, 81))
                e = [np.abs(qu.y - f * qu.LV).sum() for f in fs]
                ws = np.linspace(0, 1, 21)
                e2 = [np.abs(qu.y - (w * qu.LV + (1 - w) * qu.ref_score)).sum() for w in ws]
                den = np.abs(qu.y - qu.ref_score).sum()
                say(f"      hindsight: best factor {fs[int(np.argmin(e))]:.3f} -> {min(e) / den:.3f}; best blend w(LV) "
                    f"{ws[int(np.argmin(e2))]:.2f} -> {min(e2) / den:.3f}")
            t = q.assign(e=np.abs(q.y - q.LV), r=np.abs(q.y - q.ref_score), eo=np.abs(q.y - q["O-blocklev"]))
            tt = t.groupby("ph")[["e", "r", "eo"]].sum() / den0
            say("   by phase (contrib = our error / the day's ref MAE):")
            for ph, x in tt.sort_values("e", ascending=False).iterrows():
                say(f"      {ph:16s} contrib {x.e:.3f} ref_share {x.r:.3f} ratio {x.e / x.r:.3f} | block-level oracle {x.eo / x.r:.3f}")
        say(f"\n## {name} pooled: " + "  ".join(f"{c} {R(d, c):.3f}" for c in cols))


def hf():
    say("\n\n# HIDDEN-FUTURE, Friday-type benches (B/G). Base column AFR = the safe pick's HF method on Friday B/G")
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    for b, lay in (("J", "Fri"), ("T", "Sat")):
        d = HP[b]
        d = d[d.unit.isin(["cam_B", "cam_G"]) & np.isfinite(d.y) & (d.layout == lay)].reset_index(drop=True)
        if not len(d):
            continue
        say(f"\n## {b}-{lay}: n={len(d)}, days {sorted(d.day.unique())}")
        key = d.recording + "|" + d.unit + "|" + d.now_minute_of_day.astype(int).astype(str)
        g = d.assign(k=key).groupby("k")
        d["O-cyclev"] = d.AFR * g.y.transform("mean") / g.AFR.transform("mean")
        d["O-flat"] = g.y.transform("mean")
        cols = [c for c in ["v2", "AFR", "O-now", "O-lev15", "O-cyclev", "O-flat"] if c in d]
        for day, q in d.groupby("day"):
            say(f"   {day}: " + "  ".join(f"{c} {R(q, c):.3f}" for c in cols)
                + f"; level AFR/truth {q.AFR.sum() / q.y.sum():.3f}, v2/truth {q.v2.sum() / q.y.sum():.3f}, "
                  f"ref/truth {q.ref_score.sum() / q.y.sum():.3f}")
            den0 = np.abs(q.y - q.ref_score).sum()
            for u, qu in q.groupby("unit"):
                say(f"      {u}: share {np.abs(qu.y - qu.ref_score).sum() / den0:.2f} "
                    + "  ".join(f"{c} {R(qu, c):.3f}" for c in cols) + f"; AFR/truth {qu.AFR.sum() / qu.y.sum():.3f}")
        hz = d.assign(hb=pd.cut(d.horizon, [0, 5, 10, 15]).astype(str))
        say("   by horizon: " + "  ".join(f"{k}: AFR {R(x, 'AFR'):.3f} cyc-lev {R(x, 'O-cyclev'):.3f}" for k, x in hz.groupby("hb")))


def forecast():
    say("\n\n# FORECAST, Friday-type benches. Base column v2 (the safe pick's forecast)")
    for b, f in (("J", "both_weeks_jit"), ("T", "testweek")):
        x = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r16_bench__{f}.pkl"))["df"]
        x = x[(x.kind == "forecast") & x.unit.isin(ev.SCORED_UNITS) & np.isfinite(x.y) & (x.layout == "Fri")]
        x = x.reset_index(drop=True)
        key = x.recording + "|" + x.unit + "|" + x.now_minute_of_day.astype(int).astype(str)
        g = x.assign(k=key).groupby("k")
        x["O-cyclev"] = x.v2 * g.y.transform("mean") / g.v2.transform("mean")
        x["O-flat"] = g.y.transform("mean")
        x["ph"] = [phase(a, m) for a, m in zip(x.day, x.now_minute_of_day)]
        for day, q in x.groupby("day"):
            den = np.abs(q.y - q.ref_score).sum()
            say(f"\n## {b}-Fri {day}: n={len(q)} v2 {R(q, 'v2'):.3f}  O-cyclev {R(q, 'O-cyclev'):.3f}  O-flat {R(q, 'O-flat'):.3f}")
            t = q.assign(e=np.abs(q.y - q.v2), r=np.abs(q.y - q.ref_score), eo=np.abs(q.y - q["O-cyclev"]))
            for nm, kk in (("unit", "unit"), ("phase of now", "ph")):
                tt = t.groupby(kk)[["e", "r", "eo"]].sum() / den
                say(f"   by {nm}: " + "; ".join(f"{i} {r_.e:.3f}/{r_.r:.3f} (ratio {r_.e / r_.r:.2f}, cyc-lev {r_.eo / r_.r:.2f})"
                                                for i, r_ in tt.sort_values("e", ascending=False).iterrows()))


if __name__ == "__main__":
    steps = sys.argv[1:] or ["hidden", "hf", "forecast"]
    for s in steps:
        globals()[s]()
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
