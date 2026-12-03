"""
Round 29, F2: Friday B/G HIDDEN (static kind) in the Jumu'ah window aligned to the observed Jumu'ah onset.

Pick 1's hidden pipeline (H6 = 0.5 v2 + 0.5 `prayer` family, then LV-CL block levels) predicted with the target day's
Jumu'ah clock moved by s minutes (v2, the prayer family and LV-CL's prayer warp all under r16_common.clock, as round
16's LV_s / round 28's hidden variants). Only rows of the Jumu'ah window W-D (our Jumu'ah adhan -90 .. +90, round 14)
are compared. Hidden holes may use the whole released table, so the onset is fitted on the whole released view
("fitw", r15 A3 template, leaders) and the shift = fitted onset - prior (mean Jumu'ah onset of the full training Fridays).
Cells:
  T  Fri 18 D  (test-week folds #S+0..2: D masked on Fri 18, truth known) - the test-week cell for a small camera
  J  Fri 4 / Fri 11 B, G (real Friday layout transplanted, five jitters)
Shifts: 0, +3, +5, +6, fitw (and orac = true onset - prior on J).
Output: cache/r29/jhid/<bench>_<i>.pkl; `python methods/r29_jhid.py run`, `... table`.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r29_jumua as J  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r29", "jhid")
assert os.path.abspath(OUT).startswith(ev.ROOT)
WD = (-90, 90)


def folds(bench):
    if bench == "T":
        return [(i, f) for i, f in enumerate(ev.build_testweek_folds()) if "#S+" in f.name and f.targets[0].layout == "Fri"]
    return [(i, f) for i, f in enumerate(ev.build_folds("both_weeks_jit"))]


def hidden_lv(v2, pr, t, h, src):
    hc = h[ev.HOLE_COLUMNS]
    vv = np.asarray(v2.predict(t.view, hc), float)
    pp = np.asarray(pr.predict(t.view, hc), float)
    h6 = 0.5 * vv + 0.5 * pp
    lv = np.full(len(h), np.nan)
    for u in h.unit.unique():
        m = (h.unit == u).values
        lv[m] = LV.hidden_variants(t.view, h[m], u, h6[m], src)["LV-CL"].values
    return lv


def job(args):
    bench, i = args
    path = os.path.join(OUT, f"{bench}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = dict(folds(bench))[i]
    targets = [t for t in f.targets if t.layout == "Fri"]
    v2 = V2Algorithm(0).fit(f.train)
    pr = H.HiddenAlgorithm(0, hidden="prayer", partner_fc=False).fit(f.train)
    prior = J.jum_prior(f.train.full)
    out = []
    for t in targets:
        day = t.view.day
        P = R._ORIG_PT(day)
        h = t.holes[(t.holes.kind == "hidden") & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        h = h.reset_index(drop=True)
        src = LV.hidden_sources(f, t)
        fitw = J.jum_fit(t.view.values, day, f.train.full, 1439)
        true_on = J.jum_true(t.truth)
        shifts = {"s+0": 0.0, "s+3": 3.0, "s+5": 5.0, "s+6": 6.0,
                  "fitw": (fitw - prior) if np.isfinite(fitw) else 0.0,
                  "orac": (true_on - prior) if np.isfinite(true_on) else 0.0}
        for nm, s in shifts.items():
            with R.clock_fixref({day: {"dhuhr": s}}):
                h[nm] = hidden_lv(v2, pr, t, h, src)
        rel = h.minute_of_day - P["dhuhr"]
        h["inwd"] = (rel >= WD[0]) & (rel < WD[1])
        h["rel"] = rel
        h["prior"], h["fit_on"], h["true_on"] = prior, fitw, true_on
        h["s_fitw"], h["s_orac"] = shifts["fitw"], shifts["orac"]
        h["bench"], h["fold"], h["target"] = bench, f.name, t.view.name
        out.append(h)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    df.to_pickle(path)
    return path, time.time() - t0


def run(workers=10):
    os.makedirs(OUT, exist_ok=True)
    jobs = [("T", i) for i, _ in folds("T")] + [("J", i) for i, f in folds("J") if any(t.layout == "Fri" for t in f.targets)]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def table():
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "*.pkl")))], ignore_index=True)
    M = M[M.ref_score.notna()]
    lines = ["# Round 29 F2: Friday hidden in the Jumu'ah window (W-D) under a moved Jumu'ah clock; change of the ratio vs s+0"]
    on = M.groupby(["bench", "target"]).agg(prior=("prior", "first"), fit_on=("fit_on", "first"), true_on=("true_on", "first")).round(1)
    lines.append(on.to_string())
    cols = ["s+3", "s+5", "s+6", "fitw", "orac"]
    for (bn, u), q in M.groupby(["bench", "unit"]):
        for lab, g in (("W-D rows", q[q.inwd]), ("whole day", q)):
            base = ratio(g, "s+0")
            per = {tg: {c: round(ratio(gg, c) - ratio(gg, "s+0"), 3) for c in cols} for tg, gg in g.groupby("target")}
            lines.append(f"\n## {bn} {u} {lab}: n {len(g)}, LV-CL {base:.3f}; " + "  ".join(f"{c} {ratio(g, c) - base:+.3f}" for c in cols))
            lines.append(pd.DataFrame(per).T.to_string())
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(ev.ROOT, "reports", "figures", "round29_jhid.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif sys.argv[1] == "table":
        table()
    elif sys.argv[1] == "one":
        print(job((sys.argv[2], int(sys.argv[3]))))
