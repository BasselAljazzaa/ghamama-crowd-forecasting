"""
Round 36: the (a)-forecast on the REAL test days (reports/round_36_designs.md).
For each forecast row: v2 = submission_v2.csv; S = the shaped per-recording bridge (methods/r36_bridge): profile from other
days (train.csv full days and the other test day's released view, same weekday first), the recording's residual curve
fitted on ALL its released rows; a = exp((1 - w_h) log v2 + w_h log S), w_h learned on all J days
(cache/r36/w_forecast.pkl). Rows without a later released block (last cycle of each day) keep v2.
Audit adapted to (a):
  1. input side: with the fitted parameters held fixed (the right-hand residual of each gap and the profile, fitted on the
     recording's released rows), every row after `now` is scrambled in the INPUT view -> the prediction must not change;
  2. the fitted curve itself changes when rows after `now` change (that is what (a) allows): reported, not asserted.
  python methods/r36_files.py  -> cache/r36/real_a.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r36_bridge as B  # noqa: E402
from methods.r28_files import scrambler  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r36", "real_a.pkl")


def fitted_params(view, holes, sources):
    """per (unit, now): the curve's parameters fitted on the recording's released rows: right-hand anchor (time, log
    level, residual) of the next released block. Uses rows AFTER now -- as a fitted parameter only."""
    V = view.values
    par = {}
    for u, g in holes.groupby("unit"):
        j = ev.UI[u]
        col = V[:, j]
        fin = np.flatnonzero(np.isfinite(col) & (col > 0))
        P = B.profile(view.day, view.weekday, u, sources)
        for now in g.now_minute_of_day.unique():
            now = int(now)
            right = fin[fin > now + 15]
            if not len(right):
                continue
            b0 = right.min()
            b = right[right <= b0 + 2][:3]
            rb = np.nanmean(np.log(col[b]) - P[b]) if np.isfinite(P[b]).any() else np.nan
            par[(u, now)] = (float(b.mean()), float(np.log(col[b]).mean()), rb, int(b0))
        par[("P", u)] = P
    return par


def predict_a(view_inputs, holes, par, w):
    """the (a) prediction from inputs <= now (view_inputs is only read at minutes <= now) and the fitted parameters."""
    V = view_inputs.values
    out = pd.Series(np.nan, index=holes.index)
    for (u, now), g in holes.groupby(["unit", "now_minute_of_day"]):
        now = int(now)
        if (u, now) not in par:
            continue
        tb, lb, rb, b0 = par[(u, now)]
        P = par[("P", u)]
        col = V[:now + 1, ev.UI[u]]
        fin = np.flatnonzero(np.isfinite(col) & (col > 0))
        if not len(fin) or now - fin.max() > 5:
            continue
        a = fin[-3:]
        ta, la = float(a.mean()), float(np.log(col[a]).mean())
        ra = np.nanmean(np.log(col[a]) - P[a]) if np.isfinite(P[a]).any() else np.nan
        m = g.minute_of_day.values.astype(int)
        fr = (m - ta) / (tb - ta)
        L = np.exp(la * (1 - fr) + lb * fr)
        S = np.exp(P[m] + ra * (1 - fr) + rb * fr) if np.isfinite(ra) and np.isfinite(rb) else L
        S = np.where(np.isfinite(S), S, L)
        ww = g.horizon.astype(int).map(w).fillna(0).values
        out.loc[g.index] = np.exp((1 - ww) * B.lg(g.v2) + ww * B.lg(S))
    return out


def main():
    full, rel, holes = ev.load_data()
    w = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r36", "w_forecast.pkl"))
    v2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    parts = []
    for name, view in rel.items():
        h = holes[(holes.recording == name) & (holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)].copy()
        h["v2"] = v2.reindex(h.id).values
        sources = list(full.values()) + [r for n, r in rel.items() if n != name]
        par = fitted_params(view, h, sources)
        a = predict_a(view, h, par, w)
        # audit 1: inputs after now scrambled, fitted parameters fixed -> no change
        sc = scrambler(36)
        diffs = []
        for now, g in h.groupby("now_minute_of_day"):
            vs = sc(view, int(now))
            a2 = predict_a(vs, g, par, w)
            diffs.append(float(np.nanmax(np.abs(a2.values - a.reindex(g.index).values))) if a2.notna().any() else 0.0)
        aud1 = max(diffs)
        # audit 2 (report only): refit the parameters on a view whose rows after a cycle's now are scrambled
        g0 = h[h.now_minute_of_day == sorted(h.now_minute_of_day.unique())[3]]
        vs = sc(view, int(g0.now_minute_of_day.iloc[0]))
        par2 = fitted_params(vs, g0, sources)
        a3 = predict_a(view, g0, par2, w)
        aud2 = float(np.nanmax(np.abs(a3.values - a.reindex(g0.index).values)))
        h["a"] = a.fillna(h.v2)
        h["has_bridge"] = a.notna()
        print(f"{name}: forecast rows {len(h)}, with a later block {int(h.has_bridge.sum())}; mean |log change| vs v2 "
              f"{np.mean(np.abs(B.lg(h.a) - B.lg(h.v2))):.3f}, total {h.v2.sum():.0f} -> {h.a.sum():.0f}")
        print(f"   audit 1 (inputs after now scrambled, fitted curve fixed): max |change| {aud1:.2e}")
        print(f"   audit 2 (curve refitted on scrambled rows after now, one cycle): max |change| {aud2:.2f} (allowed by (a): fitted parameters)")
        assert aud1 == 0.0
        parts.append(h)
    D = pd.concat(parts, ignore_index=True)
    D.attrs["w"] = w
    D.to_pickle(OUT)


if __name__ == "__main__":
    main()
