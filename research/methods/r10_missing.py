"""
Round 10, secondary: M-SW, missing from the same camera's shape on the other day of the same week
(reports/round_10_designs.md, section 4).

For a gap of camera u on target view T (minutes a+1 .. a+L, released at a and a+L+1): the gap and its
two ends are moved to the other day O of the same week by the prayer warp. If O has u released at all
of those minutes, O's shape deviation is
    dev(t) = Os(t') - line_O(t'),   Os = O's 3-minute centred mean of u,
    line_O = straight line between Os at the two warped ends,
scaled by s = (T's mean at its two ends) / (Os at the two warped ends), and
    M-SW = base + 0.5 * s * dev        (base = the current missing part, M4 + CDH)
Elsewhere M-SW = base. Missing holes may use the whole released table, so O may be later or earlier.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods.hidden import window_means  # noqa: E402

BETA = 0.5


def other_day(views: dict, view) -> np.ndarray | None:
    """Merged values of the other day of the same week (other weekday type), or None."""
    best, meta = None, None
    for n, r in views.items():
        if r.day == view.day or ev.week_of(r.day) != ev.week_of(view.day):
            continue
        if r.weekday[:3] == view.weekday[:3]:
            continue
        best = r.values.copy() if best is None else np.where(np.isfinite(best), best, r.values)
        meta = r.day
    return (best, meta) if best is not None else (None, None)


def msw(view, rows: pd.DataFrame, base: np.ndarray, Vo, day_o) -> np.ndarray:
    """M-SW for the missing rows of one target view (rows: unit, minute_of_day)."""
    out = np.asarray(base, float).copy()
    if Vo is None:
        return out
    Vt = view.values
    Os = window_means(Vo, -1, 1)
    r = rows.reset_index(drop=True)
    order = r.sort_values(["unit", "minute_of_day"]).index
    rs = r.loc[order]
    run = (rs.groupby("unit").minute_of_day.diff() != 1).cumsum()
    for _, g in rs.groupby(run):
        u = g.unit.iloc[0]
        j = ev.UI[u]
        a, e = int(g.minute_of_day.min()) - 1, int(g.minute_of_day.max()) + 1
        if not (0 <= a and e < 1440 and np.isfinite(Vt[a, j]) and np.isfinite(Vt[e, j])):
            continue
        t = np.arange(a, e + 1)
        tp = np.rint(ev.prayer_warp(view.day, day_o, t)).astype(int)
        if tp.min() < 0 or tp.max() >= 1440 or not np.isfinite(Vo[tp, j]).all():
            continue
        oa, oe = Os[tp[0], j], Os[tp[-1], j]
        if not (np.isfinite(oa) and np.isfinite(oe)) or oa + oe <= 0:
            continue
        frac = (t - a) / (e - a)
        line = oa + (oe - oa) * frac
        dev = Os[tp, j] - line
        s = (Vt[a, j] + Vt[e, j]) / (oa + oe)
        add = BETA * s * dev[1:-1]
        idx = g.index.values
        mins = g.minute_of_day.values.astype(int)
        out[idx] = np.maximum(0.0, out[idx] + add[mins - a - 1])
    return out


def run_bench(M: pd.DataFrame, design: str, base_col: str = "M-CDH") -> pd.Series:
    folds = ev.build_testweek_folds() if design == "testweek" else ev.build_folds(design)
    full, rel, _ = ev.load_data()
    res = pd.Series(np.nan, index=M.index)
    for fold in folds:
        views = dict(fold.train.released)
        if design == "testweek":
            views.update(rel)
        for t in fold.targets:
            g = M[(M.recording == t.view.name) & (M.kind == "missing")]
            if not len(g):
                continue
            Vo, day_o = other_day({k: v for k, v in views.items() if k != t.view.name}, t.view)
            res.loc[g.index] = msw(t.view, g[["unit", "minute_of_day"]], g[base_col].values, Vo, day_o)
    return res


def run_real(base: pd.Series) -> pd.Series:
    full, rel, holes = ev.load_data()
    h = holes[(holes.kind == "missing")].copy()
    h["base"] = base.reindex(h.id).values
    out = []
    for r, g in h.groupby("recording"):
        Vo, day_o = other_day({k: v for k, v in rel.items() if k != r}, rel[r])
        out.append(pd.Series(msw(rel[r], g[["unit", "minute_of_day"]], g.base.values, Vo, day_o), index=g.id.values))
    return pd.concat(out)


def main():
    """Score M-SW on the missing benches (rule: reports/round_10_designs.md, section 2) and write
    reports/figures/round10_missing.txt."""
    from methods import r8_stats as St
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    lines, res = [], {}
    for nm, design in (("T", "testweek"), ("J", "both_weeks_jit")):
        X = P["MS"][nm].copy()
        X["M-SW"] = run_bench(X, design)
        touched = (X["M-SW"] - X["M-CDH"]).abs() > 1e-9
        for lay in ("Sat", "Fri"):
            g = X[X.layout == lay]
            res[f"{nm}-{lay}"] = p = St.paired(g, "M-SW", "M-CDH")
            lines.append(f"{nm}-{lay}: M-CDH {St.ratio(g, 'M-CDH'):.4f}  M-SW {St.fmt(p)}  share of holes changed "
                         f"{touched[g.index].mean():.2f}")
    ok = res["T-Sat"][1] < 0
    harms = [k for k in ("T-Fri", "J-Sat", "J-Fri") if St.harm(res[k])]
    lines.append(f"VERDICT M-SW: predicted about equal; condition {'met' if ok else 'NOT met'}; harm: "
                 f"{', '.join(harms) or 'none'} -> {'ACCEPTED' if ok and not harms else 'rejected'}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(ev.ROOT, "reports", "figures", "round10_missing.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
