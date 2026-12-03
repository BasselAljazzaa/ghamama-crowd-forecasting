"""
Round 16 bench runner (reports/round_16_designs.md, sections 1-3).

Per fold (designs both_weeks_jit = J, testweek = T, and the real test):
  * v2 (V2Algorithm, refitted on the fold exactly as in every earlier round) predicts every hole twice:
    clock as usual ("v2") and with the prayer clock of the target day moved by the day's observed onset ("v2_s",
    method R, designs 1.3). Hidden / missing: delta from the whole released view. Forecast / hidden-future: per
    `now`, delta from minutes <= now only, used only when the fitted onset is <= now - 3.
  * H6's `prayer` half (HiddenAlgorithm, family "prayer", no partner forecasts): "pr" and "pr_s" (same shift),
    and "pr_lag" (idea B2: partners read at t + lag, fitted and predicted that way).
  * LV-CL on top of each H6 (r10_level.hidden_variants; under the shifted clock for the shifted H6), with the block
    diagnostics L (anchor level), lh6 (H6 level), and Lsw (same-week-only anchor level, idea B3).
  * idea B1: the same-week other day's shape of the hidden camera through the big anchors ("b1_f", log level).
Output: cache/r16_bench__<design>.pkl (one table of holes with all columns) and the delta diagnostics.
Nothing here reads sample_submission.csv. The real fold's targets have no truth (y = NaN).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r16_common as R  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r10_level as LV  # noqa: E402

SCORED = ev.SCORED_UNITS
_CENTERED = H.centered          # the original +-3 smoothing (LagHidden patches H.centered while predicting)


# ---------------------------------------------------------------------------------------------- folds
def folds_of(design: str):
    if design == "real":
        return [ev.real_fold()]
    return list(ev.build_folds(design))


# ---------------------------------------------------------------------------------------------- B2
class LagHidden(H.HiddenAlgorithm):
    """H6's `prayer` family with each group partner's smoothed series read at t + lag(partner -> target)
    (round 15 A1 lags from the fold's full days; Jumu'ah lags inside the Friday Dhuhr +-90 window)."""

    def __init__(self, seed, lags: dict, target: str):
        super().__init__(seed, hidden="prayer", partner_fc=False)
        self.lags, self.u = lags, target

    def _S(self, V, day, wd):
        S = _CENTERED(V).copy()
        dh = R._ORIG_PT(day)["dhuhr"]
        t = np.arange(S.shape[0])
        jw = wd.startswith("Fri") & (t >= dh - 90) & (t < dh + 90)
        for c in H.GROUP[self.u]:
            j = ev.UI[c]
            lo = self.lags.get((self.u, c, "ord"), 0)
            lj = self.lags.get((self.u, c, "jum"), lo)
            S[:, j] = np.where(jw, R.shift_col(S[:, j], lj), R.shift_col(S[:, j], lo))
        return S

    def fit(self, train):
        self.train = train
        self.full = list(train.full.values())
        recs = self.full + list(train.released.values())
        self.data = []
        for r in recs:
            m, p = H.adhan_position(r.day, np.arange(1440))
            self.data.append((r.values, self._S(r.values, r.day, r.weekday), H.is_fri(r.weekday), m, p))
        self._models, self._supp, self._src = {}, {}, {}
        return self

    def predict(self, rec, holes):
        orig = H.centered
        H.centered = lambda V: self._S(V, rec.day, rec.weekday)
        try:
            return super().predict(rec, holes)
        finally:
            H.centered = orig


# ---------------------------------------------------------------------------------------------- B1 / Lsw
def same_week_sources(sources, view, u):
    """Released views of the same week, other day, where the hidden camera u is visible."""
    return [S for S in sources if ev.week_of(S.day) == ev.week_of(view.day) and S.day != view.day
            and np.isfinite(S.values[:, ev.UI[u]]).any()]


def b1_shape(view, hu: pd.DataFrame, u: str, sources: list) -> np.ndarray:
    """Idea B1: log level of u at each hole minute from the same-week other day's u/anchor ratio path (smoothed +-3,
    prayer-warped) times the target's own anchors (smoothed +-3), LV-CL anchor weights; NaN where not available or
    in a midday block."""
    t = hu.minute_of_day.values.astype(int)
    out = np.full(len(t), np.nan)
    sw = same_week_sources(sources, view, u)
    if not sw:
        return out
    S = sw[0]
    Vt = view.values
    St = _CENTERED(Vt)
    Ss = _CENTERED(S.values)
    anchors = [c for c in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")
               if np.isfinite(Vt[:, ev.UI[c]]).any() and np.isfinite(S.values[:, ev.UI[c]]).any()]
    bi = LV.blocks_of_holes(view, t)
    sets = sorted(set(bi[bi >= 0]))
    msets = [t[bi == s] for s in sets]
    other = [x for x in sources if x.day != view.day]
    rows = LV.anchor_table(Vt, view.day, view.weekday, u, msets, other, anchors, 5)
    var = LV.pooled_var(rows)
    w = {Y: 1.0 / (var[Y] + LV.V0) if Y in var else np.nan for Y in anchors}
    fill = np.nanmedian(list(w.values())) if np.isfinite(list(w.values())).any() else 1.0
    w = {Y: (v if np.isfinite(v) else fill) for Y, v in w.items()}
    tp = np.rint(ev.prayer_warp(view.day, S.day, t)).astype(int).clip(0, 1439)
    ju = ev.UI[u]
    for i in range(len(t)):
        if bi[i] < 0 or LV.midday(view.day, int(msets[sets.index(bi[i])].min())):
            continue
        num, den = 0.0, 0.0
        for Y in anchors:
            j = ev.UI[Y]
            a, b, c = St[t[i], j], Ss[tp[i], ju], Ss[tp[i], j]
            if np.isfinite(a) and np.isfinite(b) and np.isfinite(c) and a > 0 and b > 0 and c > 0:
                num += w[Y] * (np.log(a) + np.log(b) - np.log(c))
                den += w[Y]
        if den > 0:
            out[i] = num / den
    return out


def lsw_level(view, hu, u, sources, bi_col):
    """Same-week-only anchor level per hole's block (NaN if none): idea B3's third estimator."""
    t = hu.minute_of_day.values.astype(int)
    bi = bi_col
    sets = sorted(set(bi[bi >= 0]))
    msets = [t[bi == s] for s in sets]
    Vt = view.values
    hidden_cams = [c for c in SCORED if not np.isfinite(Vt[:, ev.UI[c]]).any()]
    anchors = [c for c in SCORED if c not in hidden_cams]
    other = [x for x in sources if x.day != view.day]
    rows = LV.anchor_table(Vt, view.day, view.weekday, u, msets, other, anchors, 5)
    sw = [S for S in other if ev.week_of(S.day) == ev.week_of(view.day)]
    rows_sw = LV.anchor_table(Vt, view.day, view.weekday, u, msets, sw, anchors, 5)
    Lsw, _, _ = LV.combine(rows_sw, len(sets), var=LV.pooled_var(rows) or {})
    j_of = {s: j for j, s in enumerate(sets)}
    return np.array([Lsw[j_of[s]] if s >= 0 else np.nan for s in bi])


# ---------------------------------------------------------------------------------------------- one fold
def _hidden_sources(fold, t, design):
    if design == "real":
        full, rel, _ = ev.load_data()
        return list(full.values()) + [rel[x] for x in ev.LAYOUTS.values() if x != t.view.name]
    return LV.hidden_sources(fold, t)


def run_fold(args):
    design, fi = args
    t0 = time.time()
    from baselines import V2Algorithm
    fold = folds_of(design)[fi]
    full = fold.train.full
    R.exit_priors(full)
    R.templates(full)                      # built outside any clock shift
    lags = R.partner_lags(full)
    v2 = V2Algorithm(0).fit(fold.train)
    pr = H.HiddenAlgorithm(0, hidden="prayer", partner_fc=False).fit(fold.train)
    lagm = {}
    out, diag = [], []
    for t in fold.targets:
        h = t.holes.copy()
        if "y" not in h:
            h["y"] = np.nan
        if "layout" not in h:
            h["layout"] = t.layout
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        h = h[h.unit.isin(SCORED)].reset_index(drop=True)
        view = t.view
        hc = h[ev.HOLE_COLUMNS]
        for c in ("v2", "v2_s", "pr", "pr_s", "pr_lag", "dlt"):
            h[c] = np.nan
        d_full = R.day_deltas(view, full, diag=diag)
        sh_full = {view.day: d_full}
        st = (~h.kind.isin(ev.FORWARD_KINDS)).values
        if st.any():
            idx = np.flatnonzero(st)
            h.loc[idx, "v2"] = np.asarray(v2.predict(view, hc.iloc[idx]), float)
            with R.clock(sh_full):
                h.loc[idx, "v2_s"] = np.asarray(v2.predict(view, hc.iloc[idx]), float)
            h.loc[idx, "dlt"] = 0.0
            for p, d in d_full.items():
                pass
        hid = (h.kind == "hidden").values
        if hid.any():
            idx = np.flatnonzero(hid)
            h.loc[idx, "pr"] = np.asarray(pr.predict(view, hc.iloc[idx]), float)
            with R.clock(sh_full):
                h.loc[idx, "pr_s"] = np.asarray(pr.predict(view, hc.iloc[idx]), float)
            for u in h.unit[hid].unique():
                if u not in lagm:
                    lagm[u] = LagHidden(0, lags, u).fit(fold.train)
                ii = np.flatnonzero(hid & (h.unit == u).values)
                h.loc[ii, "pr_lag"] = np.asarray(lagm[u].predict(view, hc.iloc[ii]), float)
        fwd = h[h.kind.isin(ev.FORWARD_KINDS)]
        for now, g in fwd.groupby("now_minute_of_day"):
            tv = view.truncated(int(now))
            ii = g.index.values
            h.loc[ii, "v2"] = np.asarray(v2.predict(tv, hc.loc[ii]), float)
            dn = R.day_deltas(tv, full, upto=int(now), diag=diag)
            if dn:
                with R.clock({view.day: dn}):
                    h.loc[ii, "v2_s"] = np.asarray(v2.predict(tv, hc.loc[ii]), float)
                h.loc[ii, "dlt"] = float(list(dn.values())[0])
            else:
                h.loc[ii, "v2_s"] = h.loc[ii, "v2"].values
                h.loc[ii, "dlt"] = 0.0
        # hidden: H6 and LV-CL variants, B1, Lsw
        if hid.any():
            src = _hidden_sources(fold, t, design)
            h["H6"] = 0.5 * h.pr + 0.5 * h.v2
            h["H6_s"] = 0.5 * h.pr_s + 0.5 * h.v2_s
            h["H6_lag"] = 0.5 * h.pr_lag + 0.5 * h.v2
            for c in ("LV", "LV_s", "LV_lag", "L", "lh6", "blk", "nA", "Lsw", "b1_f"):
                h[c] = np.nan
            for u in h.unit[hid].unique():
                ii = np.flatnonzero(hid & (h.unit == u).values)
                hu = h.iloc[ii]
                V0 = LV.hidden_variants(view, hu, u, hu.H6.values, src)
                h.loc[ii, "LV"] = V0["LV-CL"].values
                h.loc[ii, "L"] = V0["L"].values
                h.loc[ii, "lh6"] = V0["lh6"].values
                h.loc[ii, "blk"] = V0["blk"].values
                h.loc[ii, "nA"] = V0["nA"].values
                h.loc[ii, "LV_lag"] = LV.hidden_variants(view, hu, u, hu.H6_lag.values, src)["LV-CL"].values
                with R.clock(sh_full):
                    h.loc[ii, "LV_s"] = LV.hidden_variants(view, hu, u, hu.H6_s.values, src)["LV-CL"].values
                h.loc[ii, "Lsw"] = lsw_level(view, hu, u, src, V0["blk"].values.astype(int))
                h.loc[ii, "b1_f"] = b1_shape(view, hu, u, src)
        h["fold"] = fold.name
        out.append(h)
    df = pd.concat(out, ignore_index=True)
    dg = pd.DataFrame(diag)
    dg["fold"] = fold.name
    df.attrs["info"] = dict(fold=fold.name, sec=round(time.time() - t0), lags=lags)
    return df, dg


def run(design: str, workers: int = 12):
    n = len(folds_of(design))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_fold, [(design, i) for i in range(n)]))
    df = pd.concat([r[0] for r in res], ignore_index=True)
    dg = pd.concat([r[1] for r in res], ignore_index=True)
    info = [r[0].attrs["info"] for r in res]
    print(design, len(df), f"{time.time() - t0:.0f}s", [i["sec"] for i in info], flush=True)
    pd.to_pickle(dict(df=df, diag=dg, info=info), os.path.join(ev.CACHE_DIR, f"r16_bench__{design}.pkl"))
    return df


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)
