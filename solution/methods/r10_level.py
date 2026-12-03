"""
Round 10: the LEVEL of the hidden camera (reports/round_10_designs.md, section 3).

Building block: an anchor level for a hidden camera u over a set of target minutes M (one released
block for hidden holes; the 5 minutes up to `now` for hidden-future holes).

  anchors  Y   scored cameras A-H visible on the target and released on >= min_n minutes of M
  sources  S   recordings the hole may read (training days, other released views; see below).
               M is moved to S by the prayer warp; S counts for (u, Y) if u and Y are both observed
               on >= min_n of the warped minutes; r_S = log(mean u / mean Y) over those minutes.
  weekday      blocks starting before Dhuhr + 80 min use only sources of the same weekday type.
  c_Y          mean of r_S over the sources (one value per source recording)
  a_Y          log(mean of Y on the target over M) + c_Y
  L            sum_Y w_Y a_Y / sum_Y w_Y,  w_Y = 1 / (v_Y + 0.005), v_Y = across-source variance of
               r_S pooled over the target day's blocks (equal weights if no anchor has 2 sources)

Hidden candidates (on H6):      LV-CL, LV-SW, LV-PW, LV-IM (+ sensitivities)
Hidden-future candidates (v2):  HF-LV, HF-LVc

What each part reads (rules): hidden holes may use the whole released table, so their sources are
every training day and every other released view. Hidden-future holes read the target view truncated
at `now` (the caller passes `view.truncated(now)`; the code only reads rows <= now) and sources that are
training days or EARLIER days (a Saturday hole may read Friday of the same week; a Friday hole never
reads Saturday); never a later recording of the same day.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

SCORED = ev.SCORED_UNITS
IM = ("cam_I", "cam_J", "cam_K", "cam_L", "cam_M")
MIDDAY_END = 80          # blocks starting before Dhuhr + 80 min: same weekday type only
V0 = 0.005               # added to each anchor's variance
LAMBDA = 0.5
H6_VAR = 0.04            # H6's block error variance (designs F1), for LV-PW
HF_WIN = 5               # hidden-future: anchor window = the 5 minutes up to `now`
HF_MIN = 3


def is_fri(wd: str) -> bool:
    return wd.startswith("Fri")


def midday(day: str, start: int) -> bool:
    return start < ev.prayer_times(day)["dhuhr"] + MIDDAY_END


# ---------------------------------------------------------------------------------------
# The building block
# ---------------------------------------------------------------------------------------
def source_ratios(minutes, day_t, wd_t, u, Y, sources, min_n, weekday_rule=True):
    """List of log(mean u / mean Y) on each source over the warped minutes."""
    out = []
    mid = weekday_rule and midday(day_t, int(np.min(minutes)))
    for S in sources:
        if mid and is_fri(S.weekday) != is_fri(wd_t):
            continue
        tp = np.rint(ev.prayer_warp(day_t, S.day, minutes)).astype(int)
        tp = tp[(tp >= 0) & (tp < 1440)]
        a, b = S.values[tp, ev.UI[u]], S.values[tp, ev.UI[Y]]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < min_n:
            continue
        ma, mb = a[ok].mean(), b[ok].mean()
        if ma > 0 and mb > 0:
            out.append(float(np.log(ma / mb)))
    return out


def anchor_table(Vt, day_t, wd_t, u, minute_sets, sources, anchors, min_n, weekday_rule=True):
    """rows: (set index, anchor, log target mean of the anchor, list of source ratios)."""
    rows = []
    for i, M in enumerate(minute_sets):
        M = np.asarray(M, int)
        for Y in anchors:
            y = Vt[M, ev.UI[Y]]
            ok = np.isfinite(y)
            if ok.sum() < min_n or y[ok].mean() <= 0:
                continue
            r = source_ratios(M, day_t, wd_t, u, Y, sources, min_n, weekday_rule)
            if r:
                rows.append((i, Y, float(np.log(y[ok].mean())), r))
    return rows


def pooled_var(rows) -> dict:
    """anchor -> across-source variance of r, pooled over the sets with >= 2 sources."""
    num, den = {}, {}
    for _, Y, _, r in rows:
        if len(r) >= 2:
            num[Y] = num.get(Y, 0.0) + np.var(r, ddof=1) * (len(r) - 1)
            den[Y] = den.get(Y, 0) + len(r) - 1
    return {Y: num[Y] / den[Y] for Y in num}


def combine(rows, n_sets, var=None, extra_w=None):
    """Per set: (L, min anchor variance, n anchors). var: anchor -> variance (pooled_var by default).
    extra_w: anchor -> fixed weight (for anchors without a variance estimate)."""
    var = pooled_var(rows) if var is None else var
    L = np.full(n_sets, np.nan)
    vmin = np.full(n_sets, np.nan)
    nA = np.zeros(n_sets, int)
    by = {}
    for i, Y, ly, r in rows:
        by.setdefault(i, []).append((Y, ly + float(np.mean(r))))
    for i, lst in by.items():
        if extra_w and any(Y in extra_w for Y, _ in lst):
            w = np.array([extra_w.get(Y, 1.0 / (var.get(Y, np.nan) + V0)) for Y, _ in lst])
        elif var:
            w = np.array([1.0 / (var[Y] + V0) if Y in var else np.nan for Y, _ in lst])
        else:
            w = np.ones(len(lst))
        if not np.isfinite(w).all():
            fill = np.nanmedian(w) if np.isfinite(w).any() else 1.0
            w = np.where(np.isfinite(w), w, fill)
        a = np.array([x for _, x in lst])
        L[i] = float(np.sum(w * a) / np.sum(w))
        vs = [var[Y] for Y, _ in lst if Y in var]
        vmin[i] = min(vs) if vs else np.nan
        nA[i] = len(lst)
    return L, vmin, nA


# ---------------------------------------------------------------------------------------
# Hidden: block corrections of H6
# ---------------------------------------------------------------------------------------
def blocks_of_holes(view, minutes):
    """Index of the released block of `view` that contains each minute (-1 if none)."""
    bl = ev.released_blocks(view)
    idx = np.full(len(minutes), -1)
    for i, b in enumerate(bl):
        idx[np.isin(minutes, b)] = i
    return idx


def hidden_variants(view, hu: pd.DataFrame, u: str, h6: np.ndarray, sources: list, im_sources=None) -> pd.DataFrame:
    """All hidden variants for the hidden holes `hu` (one camera, one target view).
    sources: Recordings the hole may read (target's own view excluded by the caller)."""
    t = hu.minute_of_day.values.astype(int)
    bi = blocks_of_holes(view, t)
    sets = sorted(set(bi[bi >= 0]))
    msets = [t[bi == s] for s in sets]
    Vt = view.values
    hidden_cams = [c for c in SCORED if not np.isfinite(Vt[:, ev.UI[c]]).any()]
    anchors = [c for c in SCORED if c not in hidden_cams]
    out = pd.DataFrame(index=hu.index)
    h6 = np.asarray(h6, float)
    lh = np.array([np.log(np.mean(h6[bi == s])) for s in sets])

    def apply(L, lam, center=True):
        lk = np.where(np.isfinite(L), lam * (L - lh), 0.0)
        k = np.ones(len(t))
        for j, s in enumerate(sets):
            k[bi == s] = np.exp(lk[j])
        p = h6 * k
        if center:
            p = p * h6.sum() / p.sum()
        return p

    other_wk = [S for S in sources if S.day != view.day]
    rows = anchor_table(Vt, view.day, view.weekday, u, msets, other_wk, anchors, 5)
    L, vmin, nA = combine(rows, len(sets))
    Leq, _, _ = combine(rows, len(sets), var={})
    out["LV-CL"] = apply(L, LAMBDA)
    for lam in (0.25, 0.75, 1.0):
        out[f"LV-CL{lam:g}"] = apply(L, lam)
    out["LV-CLu"] = apply(L, LAMBDA, center=False)
    out["LV-CLeq"] = apply(Leq, LAMBDA)
    lam_b = H6_VAR / (H6_VAR + np.where(np.isfinite(vmin), vmin, np.inf))
    lk = np.where(np.isfinite(L), lam_b * (L - lh), 0.0)
    k = np.ones(len(t))
    for j, s in enumerate(sets):
        k[bi == s] = np.exp(lk[j])
    p = h6 * k
    out["LV-PW"] = p * h6.sum() / p.sum()
    # same-week other day only (midday blocks: no source of the same weekday -> unchanged)
    sw = [S for S in sources if ev.week_of(S.day) == ev.week_of(view.day) and S.day != view.day]
    rows_sw = anchor_table(Vt, view.day, view.weekday, u, msets, sw, anchors, 5)
    Lsw, _, _ = combine(rows_sw, len(sets), var=pooled_var(rows) or {})
    out["LV-SW"] = apply(Lsw, LAMBDA)
    # I-M anchors (ratios from im_sources only: the other test day)
    if im_sources:
        rows_im = anchor_table(Vt, view.day, view.weekday, u, msets, im_sources,
                               [c for c in IM if np.isfinite(Vt[:, ev.UI[c]]).any()], 5)
        var = pooled_var(rows)
        wmed = float(np.median([1.0 / (v + V0) for v in var.values()])) if var else 1.0
        Lim, _, _ = combine(rows + rows_im, len(sets), var=var, extra_w={c: wmed for c in IM})
        out["LV-IM"] = apply(Lim, LAMBDA)
    else:
        out["LV-IM"] = out["LV-CL"]
    # diagnostics per hole
    j_of = {s: j for j, s in enumerate(sets)}
    out["blk"] = bi
    out["L"] = [L[j_of[s]] if s >= 0 else np.nan for s in bi]
    out["lh6"] = [lh[j_of[s]] if s >= 0 else np.nan for s in bi]
    out["nA"] = [nA[j_of[s]] if s >= 0 else 0 for s in bi]
    return out


def hidden_sources(fold, target):
    """Recordings a hidden hole of `target` may read in this fold (its own view excluded)."""
    srcs = list(fold.train.full.values())
    srcs += [r for n, r in fold.train.released.items() if n != target.view.name]
    return [s for s in srcs if not (s.day == target.view.day)]


def run_hidden_bench(H: pd.DataFrame, design: str) -> pd.DataFrame:
    """H: bench hidden rows with column H6 (r9_parts FJ / FT). Adds the variants."""
    folds = ev.build_folds(design) if design != "testweek" else ev.build_testweek_folds()
    parts = []
    for fold in folds:
        for t in fold.targets:
            g = H[H.recording == t.view.name]
            if not len(g):
                continue
            src = hidden_sources(fold, t)
            for u, gu in g.groupby("unit"):
                parts.append(pd.concat([gu, hidden_variants(t.view, gu, u, gu.H6.values, src)], axis=1))
    return pd.concat(parts)


def run_hidden_real(h6: pd.Series) -> pd.DataFrame:
    """Hidden holes of the real test (cameras A-H) with every variant; h6: id -> H6 (unadjusted)."""
    full, rel, holes = ev.load_data()
    h = holes[(holes.kind == "hidden") & holes.unit.isin(SCORED)].copy()
    h["H6"] = h6.reindex(h.id).values
    parts = []
    for r, g in h.groupby("recording"):
        other = [rel[x] for x in ev.LAYOUTS.values() if x != r]
        src = list(full.values()) + other
        for u, gu in g.groupby("unit"):
            parts.append(pd.concat([gu, hidden_variants(rel[r], gu, u, gu.H6.values, src, im_sources=other)], axis=1))
    return pd.concat(parts)


# ---------------------------------------------------------------------------------------
# Hidden-future: level at `now`
# ---------------------------------------------------------------------------------------
def hf_sources_ok(S, view) -> bool:
    """A hidden-future hole may read training days and EARLIER days; never the same day or later
    days of the same week (on the bench, released views of other weeks play the training days)."""
    if S.day == view.day:
        return False
    if ev.week_of(S.day) == ev.week_of(view.day) and S.day > view.day:
        return False
    return True


def hf_factor(tview, u: str, now: int, v2_h13: float, sources: list) -> tuple:
    """(log k, L_now, n anchors) from a view TRUNCATED at now. Reads only rows <= now."""
    assert tview.now is not None and tview.now == now, "pass view.truncated(now)"
    V = tview.values
    M = np.arange(now - HF_WIN + 1, now + 1)
    hidden_cams = [c for c in SCORED if not np.isfinite(V[:, ev.UI[c]]).any()]
    anchors = [c for c in SCORED if c not in hidden_cams]
    rows = anchor_table(V, tview.day, tview.weekday, u, [M], sources, anchors, HF_MIN)
    if not rows:
        return 0.0, np.nan, 0
    L, _, nA = combine(rows, 1)
    if not (np.isfinite(L[0]) and v2_h13 > 0):
        return 0.0, np.nan, 0
    return float(L[0] - np.log(v2_h13)), float(L[0]), int(nA[0])


def hf_variants(view, hf: pd.DataFrame, u: str, v2: np.ndarray, sources: list, view_fn=None) -> pd.DataFrame:
    """HF-LV and HF-LVc for one camera's hidden-future rows on one target view.
    view_fn(view, now) -> the view the cycle may read (default: view.truncated(now))."""
    out = pd.DataFrame(index=hf.index)
    v2 = pd.Series(np.asarray(v2, float), index=hf.index)
    src = [S for S in sources if hf_sources_ok(S, view)]
    lks, past = {}, []
    lk_c = {}
    for now in sorted(hf.now_minute_of_day.unique()):
        g = hf[hf.now_minute_of_day == now]
        h13 = float(v2[g.index[g.horizon <= 3]].mean()) if (g.horizon <= 3).any() else float(v2[g.index].mean())
        tv = view.truncated(int(now)) if view_fn is None else view_fn(view, int(now))
        lk, Lnow, nA = hf_factor(tv, u, int(now), h13, src)
        lks[now] = lk
        past.append(lk if nA else np.nan)
        m = np.nanmean(past) if np.isfinite(past).any() else 0.0
        lk_c[now] = (lk - m) if nA else 0.0
    nn = hf.now_minute_of_day
    out["HF-LV"] = v2 * np.exp(LAMBDA * nn.map(lks).values)
    out["HF-LVc"] = v2 * np.exp(LAMBDA * nn.map(lk_c).values)
    out["hf_lk"] = nn.map(lks).values
    return out


def smooth_hf(df: pd.DataFrame, col: str, w: int = 9) -> pd.Series:
    """HF-SM: centred rolling mean over the horizon within each (recording, unit, now) cycle."""
    d = df.sort_values(["recording", "unit", "now_minute_of_day", "horizon"])
    s = d.groupby(["recording", "unit", "now_minute_of_day"])[col].transform(
        lambda x: x.rolling(w, center=True, min_periods=1).mean())
    return s.reindex(df.index)


def _hf_bench_one(args):
    design, fi = args
    if design == "dense":
        from methods import r9_models as M9
        fold = M9.dense_fold()
    elif design == "testweek":
        fold = ev.build_testweek_folds()[fi]
    else:
        fold = ev.build_folds(design)[fi]
    return fold


def hf_bench_sources(fold, target, design):
    srcs = list(fold.train.full.values()) + [r for n, r in fold.train.released.items() if n != target.view.name]
    if design == "dense" and target.layout == "Sat":
        # the real Saturday may read Friday of its week: give the rich Saturday targets their Friday
        full, _, _ = ev.load_data()
        jit = int(target.view.name.split("@Sat")[1] or 0) if "@Sat" in target.view.name else 0
        v, _ = ev.transplant(full["20260904_1105"], "Fri", "prayer", jit)
        srcs.append(v)
    return srcs


def run_hf_bench(X: pd.DataFrame, design: str) -> pd.DataFrame:
    """X: bench rows (r9_parts J / D / T) with column v2; hidden-future rows get HF-LV, HF-LVc."""
    if design == "dense":
        from methods import r9_models as M9
        folds = [M9.dense_fold()]
    elif design == "testweek":
        folds = ev.build_testweek_folds()
    else:
        folds = ev.build_folds(design)
    hf = X[X.kind == "hidden-future"]
    parts = []
    for fold in folds:
        for t in fold.targets:
            g = hf[hf.recording == t.view.name]
            if not len(g):
                continue
            src = hf_bench_sources(fold, t, design)
            for u, gu in g.groupby("unit"):
                parts.append(pd.concat([gu, hf_variants(t.view, gu, u, gu.v2.values, src)], axis=1))
    return pd.concat(parts)


def run_hf_real(v2: pd.Series, view_fn=None) -> pd.DataFrame:
    """Hidden-future holes of the real test with HF-LV / HF-LVc; v2: id -> v2 file value."""
    full, rel, holes = ev.load_data()
    h = holes[(holes.kind == "hidden-future") & holes.unit.isin(SCORED)].copy()
    h["v2"] = v2.reindex(h.id).values
    parts = []
    for r, g in h.groupby("recording"):
        src = list(full.values()) + [rel[x] for x in ev.LAYOUTS.values() if x != r]
        for u, gu in g.groupby("unit"):
            parts.append(pd.concat([gu, hf_variants(rel[r], gu, u, gu.v2.values, src, view_fn)], axis=1))
    return pd.concat(parts)
