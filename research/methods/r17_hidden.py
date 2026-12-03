"""
Round 17, hidden ideas I4 (LV-WD) and I5 (W1) (reports/round_17_designs.md, section 3).

Per bench fold (J = both_weeks_jit, T = testweek, and the real test) and per hidden camera of each target view:
  LVWD   LV-CL (r10_level.hidden_variants, lambda 0.5, re-centred to H6's day sum) with the anchor ratios read from
         source days of the SAME weekday type only, in every block.
  w1_f   idea W1's log path: mean over same-weekday source days S (other weeks) of
         sum_Y w_Y [log Y~_T(t) + log u~_S(tau) - log Y~_S(tau)] / sum w_Y, ~ = +-3 smoothing (hidden.centered),
         tau = prayer warp t -> S, Y = every scored camera visible on the target, w_Y = LV-CL's anchor weights
         (pooled across-source variance over all allowed sources, as round 16's B1). NaN where no source covers t.
The shape step itself (p' = p exp(0.5 (f_c - log p_c)) per block, block sum kept) is applied in r17_loop.py, on
whatever the cumulative hidden version is.
Rules: hidden holes may use the whole released table, so sources are every training day and every other released
view (r10_level.hidden_sources); the real test reads train.csv and the other test day. sample_submission.csv is not read.
Output: cache/r17_hidden__{J,T,R}.pkl
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402,F401  (data cache)
import evaluation as ev  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r10_level as LV  # noqa: E402

SCORED = ev.SCORED_UNITS
DES = {"J": "both_weeks_jit", "T": "testweek", "R": "real"}


def same_wd(S, view) -> bool:
    return LV.is_fri(S.weekday) == LV.is_fri(view.weekday)


def folds_of(b):
    if b == "R":
        return [ev.real_fold()]
    return list(ev.build_folds(DES[b]))


def sources_of(fold, t, b):
    if b == "R":
        full, rel, _ = ev.load_data()
        return list(full.values()) + [rel[x] for x in ev.LAYOUTS.values() if x != t.view.name]
    return LV.hidden_sources(fold, t)


def w1_path(view, hu, u, sources):
    t = hu.minute_of_day.values.astype(int)
    out = np.full(len(t), np.nan)
    ju = ev.UI[u]
    wd = [S for S in sources if same_wd(S, view) and S.day != view.day and ev.week_of(S.day) != ev.week_of(view.day)
          and np.isfinite(S.values[:, ju]).any()]
    if not wd:
        return out, 0
    Vt = view.values
    St = H.centered(Vt)
    anchors = [c for c in SCORED if c != u and np.isfinite(Vt[:, ev.UI[c]]).any()]
    bi = LV.blocks_of_holes(view, t)
    sets = sorted(set(bi[bi >= 0]))
    msets = [t[bi == s] for s in sets]
    other = [x for x in sources if x.day != view.day]
    rows = LV.anchor_table(Vt, view.day, view.weekday, u, msets, other, anchors, 5)
    var = LV.pooled_var(rows)
    w = {Y: 1.0 / (var[Y] + LV.V0) if Y in var else np.nan for Y in anchors}
    fin = [x for x in w.values() if np.isfinite(x)]
    fill = float(np.median(fin)) if fin else 1.0
    w = {Y: (x if np.isfinite(x) else fill) for Y, x in w.items()}
    acc = np.zeros(len(t))
    cnt = np.zeros(len(t))
    for S in wd:
        Ss = H.centered(S.values)
        tp = np.rint(ev.prayer_warp(view.day, S.day, t)).astype(int).clip(0, 1439)
        num = np.zeros(len(t))
        den = np.zeros(len(t))
        b = Ss[tp, ju]
        for Y in anchors:
            j = ev.UI[Y]
            a, c = St[t, j], Ss[tp, j]
            ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (a > 0) & (b > 0) & (c > 0)
            num[ok] += w[Y] * (np.log(a[ok]) + np.log(b[ok]) - np.log(c[ok]))
            den[ok] += w[Y]
        ok = (den > 0) & (bi >= 0)
        acc[ok] += num[ok] / den[ok]
        cnt[ok] += 1
    out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    return out, len(wd)


def run_fold(args):
    b, fi = args
    t0 = time.time()
    fold = folds_of(b)[fi]
    R16 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r16_bench__{ {'J': 'both_weeks_jit', 'T': 'testweek', 'R': 'real'}[b]}.pkl"))["df"]
    out = []
    for t in fold.targets:
        h = R16[(R16.recording == t.view.name) & (R16.kind == "hidden")]
        if b != "R":
            h = h[h.fold == fold.name]
        if not len(h):
            continue
        src = sources_of(fold, t, b)
        wd_src = [S for S in src if same_wd(S, t.view)]
        for u, hu in h.groupby("unit"):
            hu = hu.copy()
            V = LV.hidden_variants(t.view, hu, u, hu.H6.values, wd_src)
            hu["LVWD"] = V["LV-CL"].values
            hu["w1_f"], hu["w1_nsrc"] = w1_path(t.view, hu, u, src)
            out.append(hu[["id", "recording", "day", "unit", "minute_of_day", "layout", "y", "ref_score", "blk",
                           "H6", "LV", "LVWD", "w1_f", "w1_nsrc"]])
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    df.attrs["sec"] = round(time.time() - t0)
    return df


def run(b, workers=12):
    n = len(folds_of(b))
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_fold, [(b, i) for i in range(n)]))
    df = pd.concat([r for r in res if len(r)], ignore_index=True)
    df = df.drop_duplicates("id")
    pd.to_pickle(df, os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))
    print(b, len(df), [r.attrs.get("sec") for r in res], flush=True)
    return df


if __name__ == "__main__":
    for x in sys.argv[1:]:
        run(x)
