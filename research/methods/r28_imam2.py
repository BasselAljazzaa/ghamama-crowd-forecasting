"""
Round 28, task C (my amended brief, Nov 14 17:51): the supplementary variants.
  a_isha     round 27's predict-only clock shift, Isha only (forward kinds; TL Sat 19 folds and J Saturdays)
  hidden     the same imam timing for HIDDEN holes (static kind), through pick 1's pipeline H6 + LV-CL with v2, the
             `prayer` half and LV-CL's warp all under the target's shifted clock (as round 16's "LV_s"):
             cells J Sat 12 D / J Sat 5 D (real Saturday layout, D hidden) and T Sat 19 B/G (test-week Saturday, the
             cameras hidden on the other test day). Variants all prayers (h_all) and Isha only (h_isha).
Delays and the imam-expected value: methods/r28_imam.py (earlier days only; Sat 19 from Fri 18 and Sat 5).
Output: cache/r28/imam/sup_<bench>_<i>.pkl
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import r12_surge as SS  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r28_imam as I  # noqa: E402

OUT = I.OUT


def folds(bench):
    if bench in ("TL", "J"):
        return I.bench_folds(bench)
    return [(i, f) for i, f in enumerate(ev.build_testweek_folds()) if "#S+" in f.name and f.targets[0].layout == "Sat"]


def job(args):
    bench, i = args
    path = os.path.join(OUT, f"sup_{bench}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = dict(folds(bench))[i]
    targets = [t for t in f.targets if t.layout == "Sat"]
    D = I.day_table(f, targets)
    pri = R.exit_priors(f.train.full)
    v2 = V2Algorithm(0).fit(f.train)
    pr = H.HiddenAlgorithm(0, hidden="prayer", partner_fc=False).fit(f.train) if bench != "TL" else None
    out = []
    for t in targets:
        day = t.view.day
        E = I.expected(day, D)
        sa = {p: E[p] - R.prior_of(pri, SS.pclass(p, "Sat"), "Sat") for p in E
              if np.isfinite(R.prior_of(pri, SS.pclass(p, "Sat"), "Sat"))}
        si = {p: v for p, v in sa.items() if p == "isha"}
        h = t.holes[t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        h = h[h.kind.isin(ev.FORWARD_KINDS) | (h.kind == "hidden")].reset_index(drop=True)
        tt = ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings)
        fw = h.kind.isin(ev.FORWARD_KINDS).values
        if fw.any():
            tf = ev.Target(t.view, t.truth, h[fw].reset_index(drop=True), t.layout, t.sources, t.rankings)
            h.loc[fw, "v2"] = ev.predict_target(v2, tf)
            with R.clock({day: si}):
                h.loc[fw, "a_isha"] = ev.predict_target(v2, tf)
        hid = (h.kind == "hidden").values
        if hid.any() and pr is not None:
            src = LV.hidden_sources(f, t)
            for nm, sh in (("h_base", {}), ("h_all", sa), ("h_isha", si)):
                with R.clock({day: sh} if sh else None):
                    hc = h[hid][ev.HOLE_COLUMNS]
                    vv = np.asarray(v2.predict(t.view, hc), float)
                    pp = np.asarray(pr.predict(t.view, hc), float)
                    h6 = 0.5 * vv + 0.5 * pp
                    lv = np.full(hid.sum(), np.nan)
                    for u in h.unit[hid].unique():
                        m = (h.unit[hid] == u).values
                        hu = h[hid][m]
                        lv[m] = LV.hidden_variants(t.view, hu, u, h6[m], src)["LV-CL"].values
                    h.loc[hid, nm] = lv
                    h.loc[hid, nm + "_v2"] = vv
        h["bench"], h["fold"], h["shift_all"], h["shift_isha"] = bench, f.name, str(sa), str(si)
        out.append(h)
    df = pd.concat(out, ignore_index=True)
    df.to_pickle(path)
    return path, time.time() - t0


def run(workers=10):
    jobs = [(b, i) for b in ("TL", "J", "T") for i, _ in folds(b)]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
