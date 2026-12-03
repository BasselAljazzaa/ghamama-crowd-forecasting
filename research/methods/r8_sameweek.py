"""
Round 8, Idea 1: the hidden camera from its relation to the big cameras on the OTHER day of the same
week ("SW"). Reasons and predicted directions: reports/round_08_designs.md, section 3.

On the real test, Saturday Sep 19 hides cam_D, which is released on Friday Sep 18; Friday hides
cam_B and cam_G, which are released on Saturday Sep 19. Hidden holes may use the whole released
table ("Hidden and missing holes may use the whole released table"), so a hidden hole of one test
day may read the other test day. Hidden-future holes are NOT handled here (a Friday hidden-future
hole may not read Saturday; see the designs file for the conditional Saturday follow-up).

Algorithm, for target day T with hidden camera u and the other day O of the same week:
  S        big cameras A, C, E, F, H visible on both days (I-M excluded: absent on training days)
  rho_x    log u - log x on O, centred +-3-minute means, at O's minutes where u and x are released
  R_day_x  median of rho_x outside O's Jumu'ah window (Fridays: Dhuhr - 45 .. Dhuhr + 75)
  R_x(t)   triangular-kernel mean (|tau - t'| <= 15) of rho_x around t' = prayer-aligned minute of t
           on O, shrunk toward R_day_x with n0 = 10 minutes; only R_day_x if t' is in O's window
  SW-F(t)  exp( sum_x v_x (log xbar_T(t) + R_x(t)) / sum_x v_x ),  v_x = 1 / var(rho_x on O)
           Friday target minutes inside their own Jumu'ah window keep H6.
  SW-D     H6 x k_day,  k_day = exp(median over the camera's hidden minutes outside the Jumu'ah
           windows of log(SW-F / H6))
  SW-B     H6 x k_block per released block, log k shrunk toward log k_day by n / (n + 10)
  SW-M     0.5 SW-F + 0.5 H6
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods.hidden import window_means  # noqa: E402

BIG = ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")
JUMUAH = (-45, 75)
HALF = 3
KERNEL = 15
N0 = 10
NB = 10
OUT = os.path.join(ev.ROOT, "reports", "figures", "round8_sameweek.txt")
VARIANTS = ("SW-F", "SW-D", "SW-B", "SW-M")


def jumuah(day, weekday, t):
    t = np.asarray(t)
    if not weekday.startswith("Fri"):
        return np.zeros(t.shape, bool)
    d = ev.prayer_times(day)["dhuhr"]
    return (t >= d + JUMUAH[0]) & (t <= d + JUMUAH[1])


def sw_estimate(Vt, day_t, wd_t, Vo, day_o, wd_o, u, minutes):
    """SW-F at the target minutes (NaN where it does not apply) and a flag 'in a Jumu'ah window'."""
    j = ev.UI[u]
    Ct, Co = window_means(Vt, -HALF, HALF), window_means(Vo, -HALF, HALF)
    S = [x for x in BIG if np.isfinite(Vt[:, ev.UI[x]]).any() and np.isfinite(Vo[:, ev.UI[x]]).any()]
    tau_all = np.arange(1440)
    Jo = jumuah(day_o, wd_o, tau_all)
    rel = {}
    for x in S:
        k = ev.UI[x]
        ok = np.isfinite(Vo[:, j]) & np.isfinite(Vo[:, k]) & np.isfinite(Co[:, j]) & np.isfinite(Co[:, k])
        ok &= (Co[:, j] > 0) & (Co[:, k] > 0)
        if ok.sum() < 30:
            continue
        rho = np.full(1440, np.nan)
        rho[ok] = np.log(Co[ok, j]) - np.log(Co[ok, k])
        outside = ok & ~Jo
        if outside.sum() < 20:
            continue
        rel[x] = (rho, float(np.median(rho[outside])), float(np.var(rho[outside])))
    minutes = np.asarray(minutes, int)
    tprime = np.rint(ev.prayer_warp(day_t, day_o, minutes)).astype(int)
    in_win = jumuah(day_t, wd_t, minutes) | jumuah(day_o, wd_o, np.clip(tprime, 0, 1439))
    est = np.full(len(minutes), np.nan)
    for i, (t, tp) in enumerate(zip(minutes, tprime)):
        if jumuah(day_t, wd_t, [t])[0]:
            continue                                   # Friday target inside Jumu'ah: keep H6
        num = den = 0.0
        for x, (rho, rday, var) in rel.items():
            lx = Ct[t, ev.UI[x]]
            if not (np.isfinite(lx) and lx > 0):
                continue
            if 0 <= tp < 1440 and Jo[tp]:
                R = rday
            else:
                lo, hi = max(0, tp - KERNEL), min(1439, tp + KERNEL)
                tau = np.arange(lo, hi + 1)
                r = rho[lo:hi + 1]
                kk = np.where(np.isfinite(r), np.maximum(0.0, 1 - np.abs(tau - tp) / (KERNEL + 1)), 0.0)
                n = kk.sum()
                R = (np.nansum(kk * np.nan_to_num(r)) + N0 * rday) / (n + N0)
            v = 1.0 / max(var, 1e-4)
            num += v * (np.log(lx) + R)
            den += v
        if den > 0:
            est[i] = np.exp(num / den)
    return est, in_win


def other_day_view(views: dict, rec_name: str, day: str, weekday: str, u: str):
    """The released view of the other day of the same week where u is visible (None if absent)."""
    wk = ev.week_of(day)
    best = None
    for name, r in views.items():
        if name == rec_name or r.day == day or ev.week_of(r.day) != wk or r.weekday[:3] == weekday[:3]:
            continue
        if np.isfinite(r.values[:, ev.UI[u]]).any():
            # a day can have two recordings (Sep 5 midday + evening): merge them
            best = r.values.copy() if best is None else np.where(np.isfinite(best), best, r.values)
            best_meta = (r.day, r.weekday)
    return (best, *best_meta) if best is not None else (None, None, None)


def variants_for_target(view, holes_u, h6, views, u):
    """SW-F/D/B/M for the hidden holes of camera u on one target view. h6: H6 at those holes."""
    Vo, day_o, wd_o = other_day_view(views, view.name, view.day, view.weekday, u)
    t = holes_u.minute_of_day.values.astype(int)
    out = pd.DataFrame(index=holes_u.index)
    if Vo is None:
        for v in VARIANTS:
            out[v] = h6
        out["sw_used"] = False
        out["in_win"] = False
        return out
    est, in_win = sw_estimate(view.values, view.day, view.weekday, Vo, day_o, wd_o, u, t)
    used = np.isfinite(est)
    swf = np.where(used, est, h6)
    lr = np.log(swf / h6)
    valid = used & ~in_win
    k_day = float(np.exp(np.median(lr[valid]))) if valid.sum() >= 5 else 1.0
    swb = h6 * k_day
    for b in ev.released_blocks(view):
        m = np.isin(t, b)
        mv = m & valid
        n = int(mv.sum())
        if n:
            lk = (n * np.median(lr[mv]) + NB * np.log(k_day)) / (n + NB)
            swb = np.where(m, h6 * np.exp(lk), swb)
    out["SW-F"] = swf
    out["SW-D"] = h6 * k_day
    out["SW-B"] = swb
    out["SW-M"] = 0.5 * swf + 0.5 * h6
    out["sw_used"] = used
    out["in_win"] = in_win
    out["k_day"] = k_day
    return out


# ---------------------------------------------------------------------------------------
# Bench (J = both_weeks_jit) and real test
# ---------------------------------------------------------------------------------------
def h6_bench(design="both_weeks_jit") -> pd.DataFrame:
    """Hidden holes of the bench with v2 and H6 (= 0.5 prayer family + 0.5 v2, as round 5)."""
    v2 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"v2__{design}__fold_full__s0.pkl"))
    _, store = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r4_hidden__{design}.pkl"))
    h = v2.holes[v2.holes.kind == "hidden"].copy().rename(columns={"pred": "v2"})
    h["prayer"] = [store[i]["prayer"] for i in h.id]
    h["H6"] = 0.5 * h.prayer + 0.5 * h.v2
    return h


def bench(design="both_weeks_jit") -> pd.DataFrame:
    h = h6_bench(design)
    parts = []
    for fold in ev.build_folds(design):
        views = dict(fold.train.released)
        for t in fold.targets:
            g = h[h.recording == t.view.name]
            for u, gu in g.groupby("unit"):
                V = variants_for_target(t.view, gu, gu.H6.values, views, u)
                parts.append(pd.concat([gu, V], axis=1))
    return pd.concat(parts)


def real(h6: pd.Series) -> pd.DataFrame:
    """SW on the real test hidden holes; h6: Series id -> H6 (unadjusted)."""
    full, rel, holes = ev.load_data()
    h = holes[holes.kind == "hidden"].copy()
    h["H6"] = h6.reindex(h.id).values
    parts = []
    for r, g in h.groupby("recording"):
        for u, gu in g.groupby("unit"):
            if u not in ev.SCORED_UNITS:
                continue
            V = variants_for_target(rel[r], gu, gu.H6.values, rel, u)
            parts.append(pd.concat([gu, V], axis=1))
    return pd.concat(parts)
