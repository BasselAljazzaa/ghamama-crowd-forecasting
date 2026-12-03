"""
Round 13b: Friday <-> Saturday relations (reports/round_13b_designs.md).

  study     section 1-2: Saturday/Friday ratios per camera x prayer window x week pair; week shifts; C-D question
  validate  section 3-4: the SR estimator (level of a hidden camera from its own level on the other day of the week
            x its historical other-day ratio, optionally corrected by the visible cameras' week shift) on V1 (J-Fri MAE),
            V2 (mirror, J-Sat MAE), V3 (test week, pseudo-hidden visible cameras, window level)
  real      the real-test SR levels: Friday B/G (for the file) and Saturday D (evidence)

What it reads (rules): SR for a Friday HIDDEN hole reads Saturday Sep 19's released rows ("Hidden and missing holes may
use the whole released table"); it is never used for a forecast or hidden-future hole. train.csv full days give the
historical ratios. sample_submission.csv is never read.
Outputs: reports/figures/round13b_study.txt, round13b_validate.txt, cache/r13b.pkl
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import growth as G  # noqa: E402
from methods import r8_stats as St  # noqa: E402
from methods import r10_level as LV  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
CACHE = os.path.join(ev.CACHE_DIR, "r13b.pkl")
FRI_D, SAT_D = "2026-09-18", "2026-09-19"
WINDOWS = ("W-D", "W-A", "W-M", "W-I")
VIS = ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")        # released on both test days
IM = ("cam_I", "cam_J", "cam_K", "cam_L", "cam_M")
WEEKS = {0: ("2026-09-04", "2026-09-05"), 1: ("2026-09-11", "2026-09-12"), 2: (FRI_D, SAT_D)}
MIN_U = 10        # minutes of the hidden camera needed on each side of a historical pair
MIN_Y = 5         # minutes of an anchor needed on every side
VARIANTS = ("S0", "S1", "Sh")


class Out:
    def __init__(self):
        self.b = io.StringIO()

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.b.write(s + "\n")

    def save(self, name):
        with open(os.path.join(FIG, name), "w", encoding="utf-8") as f:
            f.write(self.b.getvalue())


# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------
def grids():
    """day -> 1440 x 13 grid: training days (full truth, recordings of a day merged) and the two released test views."""
    full, rel, _ = ev.load_data()
    out = {d: V for d, (_, V) in G.day_grid(full.values()).items()}
    out[FRI_D] = rel[ev.LAYOUTS["Fri"]].values
    out[SAT_D] = rel[ev.LAYOUTS["Sat"]].values
    return out


def window_of(day: str, minutes) -> np.ndarray:
    """Window index 0..3 (W-D, W-A, W-M, W-I) of each minute; -1 before Dhuhr - 90."""
    p = ev.prayer_times(day)
    m = np.asarray(minutes, float)
    cuts = [p["dhuhr"] - 90, p["dhuhr"] + 90, p["asr"] + 75, p["maghrib"] + 60]
    return np.searchsorted(cuts, m, side="right") - 1


def warp(fr: str, to: str, minutes) -> np.ndarray:
    t = np.rint(ev.prayer_warp(fr, to, np.asarray(minutes, float))).astype(int)
    return t[(t >= 0) & (t < 1440)]


def lmean(V, t, u, need):
    """log mean of camera u over minutes t (finite only); nan if fewer than `need` finite or mean <= 0."""
    t = np.asarray(t, int)
    if not len(t):
        return np.nan
    x = V[t, ev.UI[u]]
    x = x[np.isfinite(x)]
    if len(x) < need or x.mean() <= 0:
        return np.nan
    return float(np.log(x.mean()))


# ---------------------------------------------------------------------------------------
# Section 1: the ratio study
# ---------------------------------------------------------------------------------------
def both_released_minutes():
    """Fri 18 minutes (in any released block) whose prayer-warped Sat 19 minute is also in a released block."""
    _, rel, _ = ev.load_data()
    tf = np.flatnonzero(np.isfinite(rel[ev.LAYOUTS["Fri"]].values).any(1))
    ts = set(np.flatnonzero(np.isfinite(rel[ev.LAYOUTS["Sat"]].values).any(1)).tolist())
    tw = np.rint(ev.prayer_warp(FRI_D, SAT_D, tf)).astype(int)
    keep = np.array([x in ts for x in tw])
    return tf[keep], tw[keep]


def pair_ratio(Gr, wk, u, tf, ts):
    """log(mean Sat / mean Fri) of u over the matched minutes (Fri 18 minute tf <-> Sat 19 minute ts) moved to week wk;
    only minutes finite on both days count."""
    fd, sd = WEEKS[wk]
    a = np.rint(ev.prayer_warp(FRI_D, fd, tf)).astype(int)
    b = np.rint(ev.prayer_warp(SAT_D, sd, ts)).astype(int)
    if fd not in Gr or sd not in Gr:
        return np.nan, 0
    x, y = Gr[fd][a, ev.UI[u]], Gr[sd][b, ev.UI[u]]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_U or x[ok].mean() <= 0 or y[ok].mean() <= 0:
        return np.nan, int(ok.sum())
    return float(np.log(y[ok].mean() / x[ok].mean())), int(ok.sum())


def full_window_ratio(Gr, wk, u, w):
    """log(mean Sat / mean Fri) over the whole window on the full training days (not only the released minutes)."""
    fd, sd = WEEKS[wk]
    if wk == 2:
        return np.nan
    t = np.arange(1440)
    a, b = Gr[fd][:, ev.UI[u]], Gr[sd][:, ev.UI[u]]
    ma, mb = (window_of(fd, t) == w) & np.isfinite(a), (window_of(sd, t) == w) & np.isfinite(b)
    if ma.sum() < MIN_U or mb.sum() < MIN_U:
        return np.nan
    return float(np.log(b[mb].mean() / a[ma].mean()))


def study(say):
    Gr = grids()
    tf, ts = both_released_minutes()
    wf = window_of(FRI_D, tf)
    rows = []
    for u in ev.UNITS:
        for w in range(4):
            sel = wf == w
            for wk in (0, 1, 2):
                r, n = pair_ratio(Gr, wk, u, tf[sel], ts[sel])
                rows.append(dict(unit=u, w=WINDOWS[w], wk=wk, lr=r, n=n, lr_full=full_window_ratio(Gr, wk, u, w)))
    R = pd.DataFrame(rows)
    say("# Round 13b, section 1: Saturday/Friday ratio per camera x prayer window x week pair")
    say(f"matched minutes released on both test days: {len(tf)}; per window " +
        ", ".join(f"{WINDOWS[w]} {int((wf == w).sum())}" for w in range(4)))
    say("(ratio = mean Sat / mean Fri over those minutes moved to each week by the prayer warp; '.' = < 10 minutes)")
    tab = R.assign(r=np.exp(R.lr)).pivot_table(index="unit", columns=["w", "wk"], values="r")
    tab = tab.reindex(columns=pd.MultiIndex.from_product([WINDOWS, (0, 1, 2)]))
    say("\n" + tab.round(2).to_string(na_rep="."))
    # amendment 1b.2: W-D on the minutes covered on all six days (per camera; test week = released)
    sel = wf == 0
    say("\nW-D on the COMMON minutes (covered on all six days for that camera): ratio wk0 / wk1 / wk2, n minutes")
    com = {}
    for u in ev.SCORED_UNITS:
        a, b = tf[sel], ts[sel]
        ok = np.ones(len(a), bool)
        for wk, (fd, sd) in WEEKS.items():
            ok &= np.isfinite(Gr[fd][wmap(FRI_D, fd, a), ev.UI[u]]) if wk < 2 else np.ones(len(a), bool)
            ok &= np.isfinite(Gr[sd][wmap(SAT_D, sd, b), ev.UI[u]]) if wk < 2 else np.ones(len(a), bool)
        vis2 = np.isfinite(Gr[FRI_D][a, ev.UI[u]]) & np.isfinite(Gr[SAT_D][b, ev.UI[u]])
        m = (ok & vis2) if vis2.any() else ok
        r = [pair_ratio(Gr, wk, u, a[m], b[m])[0] for wk in (0, 1)]
        r2 = pair_ratio(Gr, 2, u, a[m], b[m])[0]
        com[u] = (r[0], r[1], r2, int((ok & vis2).sum()) if vis2.any() else int(ok.sum()))
        say(f"   {u}: " + " / ".join("." if not np.isfinite(x) else f"{np.exp(x):.2f}" for x in (r[0], r[1], r2))
            + f"   n {int(ok.sum())} (both test days released: {int((ok & vis2).sum())})"
            + (f"   s01 {100 * (r[1] - r[0]):+.0f}" if np.isfinite(r[0]) and np.isfinite(r[1]) else ""))
    say("\nwhole-window ratios on the full training days (all minutes of the window, wk0 / wk1):")
    tf2 = R[R.wk < 2].assign(r=np.exp(R.lr_full)).pivot_table(index="unit", columns=["w", "wk"], values="r")
    say(tf2.round(2).to_string(na_rep="."))
    # shifts
    P = R.pivot_table(index=["unit", "w"], columns="wk", values="lr")
    P = P.reindex(columns=[0, 1, 2])
    P["s01"], P["s12"] = P[1] - P[0], P[2] - P[1]
    say("\n# Section 2: week shifts s = log ratio(later week) - log ratio(earlier week)   (x100 ~ percent)")
    sh = P[["s01", "s12"]].unstack("w")
    say((100 * sh).round(0).to_string(na_rep="."))
    # stability verdict per camera / window (T01)
    say("\nusable (|s01| <= 0.10) per camera and window (only W-D has wk0 data): " + ", ".join(
        f"{u[-1]}:{'yes' if abs(P.loc[(u, 'W-D'), 's01']) <= 0.10 else 'no'}" for u in ev.SCORED_UNITS
        if (u, "W-D") in P.index and np.isfinite(P.loc[(u, "W-D"), "s01"])))
    # persistence (A, C, F, H in W-D)
    d = P.xs("W-D", level="w")
    cams = [c for c in ("cam_A", "cam_C", "cam_F", "cam_H") if np.isfinite(d.loc[c, ["s01", "s12"]]).all()]
    if len(cams) >= 3:
        cc = np.corrcoef(d.loc[cams, "s01"], d.loc[cams, "s12"])[0, 1]
        say(f"\npersistence: corr(s01, s12) across {', '.join(c[-1] for c in cams)} in W-D = {cc:+.2f} (n = {len(cams)})")
    # shared shift in T01 (W-D): hidden cameras vs visible-mean
    vis01 = d.loc[[c for c in ("cam_A", "cam_C", "cam_F", "cam_H") if np.isfinite(d.loc[c, "s01"])], "s01"]
    say(f"T01 (W-D): visible A,C,F,H shifts {', '.join(f'{c[-1]} {100 * v:+.0f}' for c, v in vis01.items())}; "
        f"mean {100 * vis01.mean():+.0f}, median {100 * vis01.median():+.0f}")
    for u in ("cam_B", "cam_G", "cam_D"):
        s = d.loc[u, "s01"]
        say(f"   {u}: own shift {100 * s:+.0f}; error of S0 (no shift) {100 * abs(s):.0f}, of S1 (mean) {100 * abs(s - vis01.mean()):.0f}, "
            f"of Sh {100 * abs(s - 0.5 * vis01.mean()):.0f}; closest single camera "
            f"{min(vis01.index, key=lambda c: abs(vis01[c] - s))[-1]}")
    # C-D: pairs
    s01 = d.s01.dropna()
    cams01 = list(s01.index)
    pairs = [(a, b) for i, a in enumerate(cams01) for b in cams01[i + 1:]]
    gap = sorted(((abs(s01[a] - s01[b]), a[-1] + b[-1]) for a, b in pairs))
    top2 = s01.sort_values().index[-2:]
    say(f"\nC-D: T01 shifts of every camera in W-D: " + ", ".join(f"{c[-1]} {100 * v:+.0f}" for c, v in s01.items()))
    say(f"   two largest shifts: {top2[0][-1]}, {top2[1][-1]}; chance that the two largest are one given pair = 1/{len(pairs)} "
        f"= {1 / len(pairs):.3f} (but the pair was chosen after looking)")
    say(f"   |s_C - s_D| = {100 * abs(s01['cam_C'] - s01['cam_D']):.0f}; rank among {len(pairs)} pairs: "
        f"{[g[1] for g in gap].index('CD') + 1}")
    c12 = P.xs("cam_C", level="unit").s12
    say("   C's T12 shift by window: " + ", ".join(f"{w} {100 * v:+.0f}" for w, v in c12.items()))
    vis12 = P.loc[[(c, w) for c in VIS for w in WINDOWS if (c, w) in P.index], "s12"].unstack()
    say("   T12 shifts of the visible cameras by window (x100):\n" + (100 * vis12).round(0).to_string(na_rep="."))
    say("   T12 mean of A,E,F,H (no C) by window: " + ", ".join(
        f"{w} {100 * vis12.loc[['cam_A', 'cam_E', 'cam_F', 'cam_H'], w].mean():+.0f}" for w in vis12.columns))
    # I-M (test week only)
    say("\nI-M on the test week (Sat 19 / Fri 18, no earlier week exists): " + ", ".join(
        f"{u[-1]} " + "/".join("." if not np.isfinite(R[(R.unit == u) & (R.w == w) & (R.wk == 2)].lr.iloc[0]) else
                               f"{np.exp(R[(R.unit == u) & (R.w == w) & (R.wk == 2)].lr.iloc[0]):.2f}" for w in WINDOWS) for u in IM)
        + "  (W-D/W-A/W-M/W-I)")
    return R, P


# ---------------------------------------------------------------------------------------
# Section 3: the SR estimator
# ---------------------------------------------------------------------------------------
def wmap(fr: str, to: str, minutes) -> np.ndarray:
    """Prayer-warped minute of each input minute (clipped to the day; same length as the input)."""
    return np.clip(np.rint(ev.prayer_warp(fr, to, np.asarray(minutes, float))).astype(int), 0, 1439)


def covered(Vx, t, Vh, th, u):
    """Minutes t (with their warped twins th) where camera u is finite on both grids."""
    t, th = np.asarray(t, int), np.asarray(th, int)
    if not len(t):
        return t, th
    ok = np.isfinite(Vx[t, ev.UI[u]]) & np.isfinite(Vh[th, ev.UI[u]])
    return t[ok], th[ok]


def lm(V, t, u):
    x = V[np.asarray(t, int), ev.UI[u]]
    x = x[np.isfinite(x)]
    return float(np.log(x.mean())) if len(x) and x.mean() > 0 else np.nan


def sr(Gr, u, T, M, C, Mp, hist, anchors, gT=None, gC=None):
    """SR level of u on day T over minutes M, from u on day C (same week, other weekday) over minutes Mp.
    hist: list of (T_h, C_h) day pairs (same weekday types as T, C). Amendment 1b: every pair uses its own consistent
    minute sets (the minutes covered on that pair's days), the counterpart level is read on the same set.
    Returns dict with L for S0, S1, Sh, SC (C's shift alone), and the anchor shifts."""
    VT = Gr[T] if gT is None else gT
    VC = Gr[C] if gC is None else gC
    M, Mp = np.asarray(M, int), np.asarray(Mp, int)
    Ls, ok_pairs = [], []
    for Th, Ch in hist:
        # target side: minutes of M covered on T_h (u's truth on T is unknown: only T_h's coverage matters)
        mh = wmap(T, Th, M)
        okT = np.isfinite(Gr[Th][mh, ev.UI[u]])
        mc, mch = covered(VC, Mp, Gr[Ch], wmap(C, Ch, Mp), u)
        if okT.sum() < MIN_U or len(mc) < MIN_U:
            continue
        a = lm(Gr[Th], mh[okT], u)
        b = lm(Gr[Ch], mch, u)
        c = lm(VC, mc, u)
        if np.isfinite(a) and np.isfinite(b) and np.isfinite(c):
            Ls.append(c + a - b)
            ok_pairs.append((Th, Ch))
    if not Ls:
        return None
    L0 = float(np.mean(Ls))
    shifts = {}
    for Y in anchors:
        if Y == u:
            continue
        hs = []
        for Th, Ch in ok_pairs:
            t1, t1h = covered(VT, M, Gr[Th], wmap(T, Th, M), Y)
            t2, t2h = covered(VC, Mp, Gr[Ch], wmap(C, Ch, Mp), Y)
            if len(t1) < MIN_Y or len(t2) < MIN_Y:
                continue
            v = (lm(VT, t1, Y) - lm(VC, t2, Y)) - (lm(Gr[Th], t1h, Y) - lm(Gr[Ch], t2h, Y))
            if np.isfinite(v):
                hs.append(v)
        if hs:
            shifts[Y] = float(np.mean(hs))
    s1 = float(np.mean(list(shifts.values()))) if shifts else 0.0
    return dict(S0=L0, S1=L0 + s1, Sh=L0 + 0.5 * s1, SC=L0 + shifts.get("cam_C", np.nan), n_hist=len(Ls),
                n_anchor=len(shifts), shift=s1, **{f"s_{Y[-1]}": v for Y, v in shifts.items()})


def windows_col(df) -> np.ndarray:
    out = np.empty(len(df), object)
    for d in df.day.unique():
        m = (df.day == d).values
        out[m] = [WINDOWS[i] if i >= 0 else "pre" for i in window_of(d, df.minute_of_day.values[m])]
    return out


def pairs_for(target_is_fri: bool, weeks):
    return [(WEEKS[w][0], WEEKS[w][1]) if target_is_fri else (WEEKS[w][1], WEEKS[w][0]) for w in weeks]


# ---------------------------------------------------------------------------------------
# V3: test week, pseudo-hidden visible cameras (window level)
# ---------------------------------------------------------------------------------------
def v3(Gr, side):
    """side 'Fri': Y on Fri 18 from Sat 19; 'Sat': Y on Sat 19 from Fri 18. Comparator: LV-CL anchor level."""
    full, rel, _ = ev.load_data()
    T, C = (FRI_D, SAT_D) if side == "Fri" else (SAT_D, FRI_D)
    tv = rel[ev.LAYOUTS[side]]
    ov = rel[ev.LAYOUTS["Sat" if side == "Fri" else "Fri"]]
    hist = pairs_for(side == "Fri", (0, 1))
    srcs = [s for s in list(full.values()) + [ov] if s.day != T]
    rows = []
    for Y in VIS:
        tY = np.flatnonzero(np.isfinite(Gr[T][:, ev.UI[Y]]))
        cY = np.flatnonzero(np.isfinite(Gr[C][:, ev.UI[Y]]))
        wT, wC = window_of(T, tY), window_of(C, cY)
        sets = [tY[wT == w] for w in range(4)]
        # comparator: LV-CL anchors (visible on T except Y and the hidden cameras)
        hidden = [c for c in ev.SCORED_UNITS if not np.isfinite(Gr[T][:, ev.UI[c]]).any()]
        anchors = [c for c in ev.SCORED_UNITS if c not in hidden and c != Y]
        Vm = Gr[T].copy()
        Vm[:, ev.UI[Y]] = np.nan
        tab = LV.anchor_table(Vm, T, "Fri" if side == "Fri" else "Sat", Y, [s for s in sets if len(s)], srcs, anchors, 5)
        nz = [w for w in range(4) if len(sets[w])]
        Lcl, _, _ = LV.combine(tab, len(nz))
        Lcl = dict(zip(nz, Lcl))
        for w in range(4):
            M, Mp = sets[w], cY[wC == w]
            truth = lmean(Gr[T], M, Y, MIN_U)
            r = sr(Gr, Y, T, M, C, Mp, hist, VIS)
            if r is None or not np.isfinite(truth):
                continue
            rows.append(dict(side=side, unit=Y, w=WINDOWS[w], truth=truth, CL=Lcl.get(w, np.nan),
                             **{k: r[k] for k in ("S0", "S1", "Sh", "SC", "n_hist", "n_anchor", "shift")}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# V1 / V2: the round 10 J bench rows (truth known), midday
# ---------------------------------------------------------------------------------------
def jitter_of(rec: str) -> int:
    tail = rec.split("@")[1][3:]
    return int(tail) if tail else 0


def bench_sr(Gr, HJ, layout):
    """SR levels per (recording, unit, window) for the HJ rows of `layout` (Fri: B, G hidden; Sat: D hidden).
    Counterpart day = the other day of the target's week at the other test day's released minutes of u (warped, same
    jitter); hist = the other training week."""
    _, rel, _ = ev.load_data()
    other = "Sat" if layout == "Fri" else "Fri"
    ov = rel[ev.LAYOUTS[other]]
    o_day = ov.day
    X = HJ[HJ.layout == layout].copy()
    X["w"] = windows_col(X)
    out = []
    for (rec, u), g in X.groupby(["recording", "unit"]):
        T = g.day.iloc[0]
        wk = ev.week_of(T)
        C = WEEKS[wk][1] if layout == "Fri" else WEEKS[wk][0]
        hist = pairs_for(layout == "Fri", (1 - wk,))
        jit = jitter_of(rec)
        cu = np.flatnonzero(np.isfinite(ov.values[:, ev.UI[u]]))      # minutes u is released on the other test day
        cm = warp(o_day, C, cu) + jit
        cm = cm[(cm >= 0) & (cm < 1440) & np.isfinite(Gr[C][np.clip(cm, 0, 1439), ev.UI[u]])]
        wc = window_of(C, cm)
        anchors = ["cam_A", "cam_C", "cam_F", "cam_H"]
        for w in range(4):
            gw = g[g.w == WINDOWS[w]]
            if not len(gw):
                continue
            M = gw.minute_of_day.values.astype(int)
            r = sr(Gr, u, T, M, C, cm[wc == w], hist, anchors)
            if r is None:
                continue
            out.append(dict(recording=rec, unit=u, w=WINDOWS[w], truth=float(np.log(gw.y.mean())),
                            CL=float(np.log(gw["LV-CL"].mean())),
                            **{k: r[k] for k in ("S0", "S1", "Sh", "SC", "n_hist", "n_anchor", "shift")}))
    return X, pd.DataFrame(out)


def apply_levels(X, lev, var, lam):
    """Candidate column on bench rows X: LV-CL x exp(lam (L_var - log mean LV-CL)) per (recording, unit, window)."""
    k = pd.Series(np.exp(lam * (lev[var] - lev.CL)).values, index=lev.recording + "|" + lev.unit + "|" + lev.w)
    key = X.recording + "|" + X.unit + "|" + X.w
    return X["LV-CL"].values * key.map(k).fillna(1.0).values


def rms(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


def validate(say):
    Gr = grids()
    HJ = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))["HJ"]
    say("# Round 13b, sections 3-4: SR validation (window-level log errors; MAE on the J bench rows)")
    XF, LF = bench_sr(Gr, HJ, "Fri")
    XS, LS = bench_sr(Gr, HJ, "Sat")
    V3F, V3S = v3(Gr, "Fri"), v3(Gr, "Sat")
    cols = ["CL", "S0", "S1", "Sh", "SC"]

    def err_table(df, label):
        say(f"\n{label}: window-level log error rms (n = {len(df)}), mean error in ()")
        for c in cols:
            e = df[c] - df.truth
            say(f"   {c:3s} rms {rms(e):.3f}  ({np.nanmean(e):+.3f})")

    err_table(LF, "V1 (J-Fri, B/G hidden on Sep 4 / Sep 11; CL = the bench's LV-CL)")
    say("   by target day / unit:\n" + LF.assign(day=LF.recording.str[:8]).groupby(["day", "unit"]).apply(
        lambda g: pd.Series({c: rms(g[c] - g.truth) for c in cols} | {"n": len(g)})).round(3).to_string())
    err_table(V3F, "V3 Friday side (Y on Fri 18 from Sat 19; CL = LV-CL anchor level)")
    say(V3F.assign(**{c: (V3F[c] - V3F.truth) for c in cols})[["unit", "w"] + cols + ["n_hist", "n_anchor"]].round(3).to_string(index=False))
    say("   per camera rms:\n" + V3F.groupby("unit").apply(lambda g: pd.Series({c: rms(g[c] - g.truth) for c in cols})).round(3).to_string())
    err_table(LS, "V2 (J-Sat, D hidden on Sep 5 / Sep 12; CL = the bench's LV-CL)")
    err_table(V3S, "V3 Saturday side (Y on Sat 19 from Fri 18)")
    say(V3S.assign(**{c: (V3S[c] - V3S.truth) for c in cols})[["unit", "w"] + cols].round(3).to_string(index=False))
    say("   per camera rms:\n" + V3S.groupby("unit").apply(lambda g: pd.Series({c: rms(g[c] - g.truth) for c in cols})).round(3).to_string())

    # ---- pre-registered choice (Friday side: V1 + V3F pooled)
    pool = pd.concat([LF[cols + ["truth"]], V3F[cols + ["truth"]]])
    r = {c: rms(pool[c] - pool.truth) for c in cols}
    var = min(VARIANTS, key=lambda c: r[c])
    v_cur, v_sr = r["CL"] ** 2, r[var] ** 2
    lam = v_cur / (v_cur + v_sr)
    say(f"\nPOOLED Friday side (V1 + V3F, n = {len(pool)}): " + "  ".join(f"{c} {r[c]:.3f}" for c in cols))
    say(f"chosen shift variant (lowest pooled rms among S0/S1/Sh): {var};  lambda = v_cur/(v_cur+v_SR) = {v_cur:.4f}/({v_cur:.4f}+{v_sr:.4f}) = {lam:.3f}")
    comb = lam * pool[var] + (1 - lam) * pool.CL
    say(f"combined level rms: {rms(comb - pool.truth):.3f} (CL {r['CL']:.3f}, {var} {r[var]:.3f})")

    # ---- A1: J-Fri MAE
    XF["SRc"] = apply_levels(XF, LF, var, lam)
    XF["SR1"] = apply_levels(XF, LF, var, 1.0)
    jf = XF
    p = St.paired(jf, "SRc", "LV-CL")
    p1 = St.paired(jf, "SR1", "LV-CL")
    say(f"\nA1  J-Fri hidden ratio: LV-CL {St.ratio(jf, 'LV-CL'):.3f}; SR combined (lambda {lam:.2f}) {St.fmt(p)}; SR alone {St.fmt(p1)}")
    for d, g in jf.groupby(jf.recording.str[:8]):
        say(f"     target {d}: LV-CL {St.ratio(g, 'LV-CL'):.3f}  SRc {St.ratio(g, 'SRc'):.3f}  SR alone {St.ratio(g, 'SR1'):.3f}"
            f"   rows changed {(np.abs(g.SRc - g['LV-CL']) > 1e-9).mean():.2f}")
    a1 = p[1] < 0 and p[3] >= 0.80
    # share of reference error in W-D on the Sep 11 targets (proxy for the real Friday share)
    s11 = jf[jf.recording.str.startswith("20260911")]
    share = float(np.abs(s11.y - s11.ref_score)[s11.w == "W-D"].sum() / np.abs(s11.y - s11.ref_score).sum())
    # MAE-per-log-error slope on V1: (change of the ratio) / (change of mean |log error|) per changed window
    e_cl = np.abs(LF.CL - LF.truth).mean()
    e_c = np.abs(lam * LF[var] + (1 - lam) * LF.CL - LF.truth).mean()
    slope = (St.ratio(jf, "SRc") - St.ratio(jf, "LV-CL")) / (e_c - e_cl) if abs(e_c - e_cl) > 1e-9 else np.nan
    # ---- A2: V3 Friday side
    cv = lam * V3F[var] + (1 - lam) * V3F.CL
    a2_pool = rms(cv - V3F.truth) < rms(V3F.CL - V3F.truth)
    per = V3F.groupby("unit").apply(lambda g: rms(g[var] - g.truth) < rms(g.CL - g.truth))
    a2 = a2_pool and per.sum() >= 3
    say(f"A2  V3 Friday side: combined rms {rms(cv - V3F.truth):.3f} vs CL {rms(V3F.CL - V3F.truth):.3f}; {var} alone better on "
        f"{int(per.sum())}/5 cameras ({', '.join(u[-1] for u, v in per.items() if v)}) -> {'met' if a2 else 'NOT met'}")
    d_v3 = rms(cv - V3F.truth) - rms(V3F.CL - V3F.truth)
    say(f"A1  -> {'met' if a1 else 'NOT met'};  W-D share of the J-Fri reference error (Sep 11 targets): {share:.2f};"
        f" V1 slope (ratio change per unit of mean |log error| change) {slope:.2f}")
    res = dict(var=var, lam=lam, a1=a1, a2=a2, p=p, share=share, slope=slope, d_v3=d_v3, LF=LF, LS=LS, V3F=V3F, V3S=V3S,
               XF=XF, rms_pool=r)

    # ---- section 4: mirror (J-Sat MAE; V3S)
    for vv in VARIANTS + ("SC",):
        XS[f"m_{vv}"] = apply_levels(XS, LS.dropna(subset=[vv]), vv, 1.0)
    say("\nSection 4 (mirror, D on Saturday): J-Sat hidden ratio LV-CL "
        f"{St.ratio(XS, 'LV-CL'):.3f}; " + "; ".join(f"SR-{vv} alone {St.fmt(St.paired(XS, f'm_{vv}', 'LV-CL'))}" for vv in VARIANTS + ("SC",)))
    res["XS"] = XS
    return res


# ---------------------------------------------------------------------------------------
# Real test
# ---------------------------------------------------------------------------------------
def real_levels(u: str, side: str, minutes_by_window: dict, gr=None) -> pd.DataFrame:
    """SR levels of hidden camera u on the real test day `side` per window. minutes_by_window: w -> target minutes.
    Friday side reads Sat 19's released rows (hidden holes only)."""
    Gr = grids() if gr is None else gr
    T, C = (FRI_D, SAT_D) if side == "Fri" else (SAT_D, FRI_D)
    cu = np.flatnonzero(np.isfinite(Gr[C][:, ev.UI[u]]))
    wc = window_of(C, cu)
    hist = pairs_for(side == "Fri", (0, 1))
    rows = []
    for w, M in minutes_by_window.items():
        r = sr(Gr, u, T, np.asarray(M, int), C, cu[wc == WINDOWS.index(w)], hist, VIS)
        if r is not None:
            rows.append(dict(unit=u, w=w, **{k: v for k, v in r.items()}))
    return pd.DataFrame(rows)


def real_hidden_frame(file="probe_r11_lvcl_fri.csv"):
    _, _, holes = ev.load_data()
    h = holes[(holes.kind == "hidden") & holes.unit.isin(ev.SCORED_UNITS)].copy()
    h["cur"] = pd.read_csv(os.path.join(ev.ROOT, "submissions", file)).set_index("id").people.reindex(h.id).values
    v2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    h["v2"] = v2.reindex(h.id).values
    h["w"] = windows_col(h)
    return h


def real_factors(s: pd.Series, ids, unit: str, side: str, var: str, lam: float) -> pd.Series:
    """Per-row factor k_w = exp(lam (L_SR,var - log mean s over the window's rows)) for the real hidden rows `ids` of
    `unit` on `side`; s = the current composed series (id -> people)."""
    _, _, holes = ev.load_data()
    h = holes.set_index("id").loc[ids]
    day = h.day.iloc[0]
    wi = window_of(day, h.minute_of_day.values)
    wn = np.array([WINDOWS[i] if i >= 0 else "pre" for i in wi])
    mins = {w: h.minute_of_day.values[wn == w].astype(int) for w in WINDOWS if (wn == w).any()}
    L = real_levels(unit, side, mins).set_index("w")
    f = pd.Series(1.0, index=ids)
    for w in mins:
        if w in L.index and np.isfinite(L.loc[w, var]):
            cur = float(np.log(s.loc[ids[wn == w]].mean()))
            f.loc[ids[wn == w]] = float(np.exp(lam * (L.loc[w, var] - cur)))
    return f


def real(say, res):
    h = real_hidden_frame()
    hz = real_hidden_frame("sub_r13_nocomb_hedge.csv")
    var, lam = res["var"], res["lam"]
    say(f"\n# Real test (variant {var}, lambda {lam:.3f})")
    out = {}
    for side, u in (("Fri", "cam_B"), ("Fri", "cam_G"), ("Sat", "cam_D")):
        g = h[(h.recording == ev.LAYOUTS[side]) & (h.unit == u)]
        mins = {w: gg.minute_of_day.values.astype(int) for w, gg in g.groupby("w")}
        L = real_levels(u, side, mins)
        gh = hz[(hz.recording == ev.LAYOUTS[side]) & (hz.unit == u)]
        L["cur"] = [float(np.log(g[g.w == w].cur.mean())) for w in L.w]
        L["v2"] = [float(np.log(g[g.w == w].v2.mean())) for w in L.w]
        L["hedge"] = [float(np.log(gh[gh.w == w].cur.mean())) for w in L.w]
        L["n_rows"] = [int((g.w == w).sum()) for w in L.w]
        out[(side, u)] = L
        say(f"\n{side} {u}: SR level vs the current file (ratio exp(L - log current)); v2 and hedge levels for reference")
        show = pd.DataFrame({"w": L.w, "rows": L.n_rows, "n_hist": L.n_hist, "anchors": L.n_anchor,
                             "shift%": (100 * L["shift"]).round(0)})
        for c in ("S0", "S1", "Sh", "SC"):
            show[f"{c}/cur"] = np.exp(L[c] - L.cur).round(3)
        show["cur/v2"] = np.exp(L.cur - L.v2).round(3)
        show["hedge/v2"] = np.exp(L.hedge - L.v2).round(3)
        for c in ("S0", "S1", "Sh", "SC"):
            show[f"{c}/v2"] = np.exp(L[c] - L.v2).round(3)
        say(show.to_string(index=False))
        # day-level (row-weighted sums)
        wts = L.n_rows.values
        for c in ("S0", "S1", "Sh", "SC", "cur", "hedge"):
            tot = np.sum(wts * np.exp(L[c].values)) if np.isfinite(L[c]).all() else np.nan
            say(f"   day level {c:5s} / v2 = {tot / np.sum(wts * np.exp(L.v2.values)):.3f}")
    return out


def main():
    import sys as _s
    what = _s.argv[1:] or ["study", "validate"]
    store = {}
    if "study" in what:
        o = Out()
        store["R"], store["P"] = study(o)
        o.save("round13b_study.txt")
    if "validate" in what:
        o = Out()
        res = validate(o)
        store["res"] = res
        store["real"] = real(o, res)
        o.save("round13b_validate.txt")
    old = pd.read_pickle(CACHE) if os.path.exists(CACHE) else {}
    old.update(store)
    pd.to_pickle(old, CACHE)


if __name__ == "__main__":
    main()
