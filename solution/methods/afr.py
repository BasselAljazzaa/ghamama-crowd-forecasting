"""
AFR: hidden-future of the Friday cam_B / cam_G holes (rounds 13 and 13b).

Copied from the project: afr_target is methods/r13_afr.py's function, unchanged; afr_friday and the AFR blend follow
methods/r13b_files.py (afr_friday, run_afr), with v2's forecasts passed in instead of read from a cache.

AFR_x for a hidden-future hole (camera u, `now`, horizon h): for each visible camera Y with a v2 forecast at the same `now`,
log(v2 forecast of Y at now + h) + c_Y, where c_Y = mean log(u / Y) over the same 15 minutes (prayer-aligned) on the
allowed source days; the cameras are averaged with weights 1 / (variance of their ratio + V0). AFR = exp(0.5 log v2 +
0.5 log AFR_x).

What it reads (rules): v2's forecasts at the same `now` (computed from the view truncated at `now`), and the source days
allowed by r10_level.hf_sources_ok: training days and earlier released days of the other weekday type. For the Friday
target that excludes Saturday 19 and Friday 18 itself (asserted). The target day is used only for its date and weekday.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r10_level as LV  # noqa: E402


def geo(a, b):
    a, b = np.clip(np.asarray(a, float), 0.5, None), np.clip(np.asarray(b, float), 0.5, None)
    return np.exp(0.5 * np.log(a) + 0.5 * np.log(b))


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


def afr_friday(fc: pd.DataFrame, scramble: bool = False) -> pd.Series:
    """AFR_x on the real Friday (cam_B, cam_G hidden-future rows). fc: v2's (unrounded) forecasts of the Friday rows,
    cameras A-H, columns recording, now_minute_of_day, unit, horizon, v2.
    scramble=True: Sat 19's released values replaced by noise and every Fri 18 value scrambled (the values must not change)."""
    full, rel, holes = ev.load_data()
    fold = ev.real_fold()
    t = [x for x in fold.targets if x.view.name == ev.LAYOUTS["Fri"]][0]
    srcs = list(full.values()) + list(rel.values())
    rng = np.random.default_rng(1)
    if scramble:
        sat = rel[ev.LAYOUTS["Sat"]]
        v = sat.values.copy()
        v = np.where(np.isfinite(v), v * rng.uniform(0.2, 5, v.shape), np.nan)
        srcs = [s for s in srcs if s.name != sat.name] + [ev.Recording(sat.name, sat.day, sat.weekday, v)]
    used = [s for s in srcs if LV.hf_sources_ok(s, t.view)]
    assert not any(s.day == rel[ev.LAYOUTS["Sat"]].day for s in used), "a Saturday source reached Friday"
    assert not any(s.day == t.view.day for s in used), "the target day itself is a source"
    if scramble:
        vv = t.view.values.copy()
        vv = np.where(np.isfinite(vv), vv * rng.uniform(0.2, 5, vv.shape), np.nan)
        t = ev.Target(ev.Recording(t.view.name, t.view.day, t.view.weekday, vv), t.truth, t.holes, t.layout, t.sources, t.rankings)
    s = afr_target(t, srcs, fc)
    hf = holes[(holes.recording == ev.LAYOUTS["Fri"]) & (holes.kind == "hidden-future")]
    return s.reindex(hf.id.values)


def afr_table(fc: pd.DataFrame, v2_file: pd.Series) -> pd.DataFrame:
    """id, v2 (file value), AFR_x, AFR for the 322 Friday B/G hidden-future rows (where AFR_x is missing: v2)."""
    x = afr_friday(fc)
    vv = v2_file.reindex(x.index).values
    afr = np.where(np.isfinite(x.values), geo(vv, x.values), vv)
    return pd.DataFrame({"id": x.index, "v2": vv, "AFR_x": x.values, "AFR": afr})
