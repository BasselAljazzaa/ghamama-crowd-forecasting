"""Round 3, task B: prayer-pattern figures and numbers.

Run from the project root:  python methods/prayer_report.py
Writes reports/figures/fig7_prayer_shapes.png, fig8_week_stability.png and
reports/figures/prayer_numbers.txt. Uses train.csv, the released rows of test.csv and our
prayer-time formula only.
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods.prayer import PRAYERS, PRE, WIN, PrayerCurves, day_windows, two_way_shape, wd_type  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
FIG = os.path.join(ev.ROOT, "reports", "figures")
OUT = open(os.path.join(FIG, "prayer_numbers.txt"), "w", encoding="utf-8")
C1, C2, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "lines.linewidth": 1.6, "legend.frameon": False,
                     "axes.prop_cycle": matplotlib.cycler(color=[C1, C2, "#1baf7a"])})
GROUPS = {"A+E+F+H": ["cam_A", "cam_E", "cam_F", "cam_H"], "B+D+G": ["cam_B", "cam_D", "cam_G"], "C": ["cam_C"]}
CORE = ["cam_A", "cam_C", "cam_F", "cam_H"]


def say(*a):
    print(*a)
    print(*a, file=OUT)


full, released, holes = ev.load_data()
RECS = list(full.values()) + list(released.values())
say("Prayer times:")
for d in sorted({r.day for r in RECS}):
    say(" ", d, {k: f"{int(v)//60:02d}:{int(v)%60:02d}" for k, v in ev.prayer_times(d).items()})


def group_series(rec, prayer, cams):
    """Log of the group's summed count over the prayer window (NaN where any camera is missing)."""
    P = ev.prayer_times(rec.day)[prayer]
    t = np.rint(P + WIN).astype(int)
    ok = (t >= 0) & (t < 1440)
    x = np.full(len(WIN), np.nan)
    cams = [c for c in cams if np.isfinite(rec.values[:, ev.UI[c]]).any()]   # cameras that exist that day
    if not cams:
        return np.full(len(WIN), np.nan)
    V = rec.values[:, [ev.UI[c] for c in cams]]
    s = np.where(np.isfinite(V).all(1), V.sum(1), np.nan)
    x[ok] = s[t[ok]]
    with np.errstate(divide="ignore"):
        return np.log(x)


# ---------------------------------------------------------------------------------------
# 1-2. Shapes per prayer, weekday type and camera group, with the day-to-day variation
# ---------------------------------------------------------------------------------------
say("\n== 1-2. Shapes: multiplicative change relative to the 10 minutes before the adhan (group sums) ==")
rows, per_day = [], []
fig, axes = plt.subplots(3, 5, figsize=(16, 8.5), sharex=True)
for gi, (gname, cams) in enumerate(GROUPS.items()):
    for pi, p in enumerate(PRAYERS):
        ax = axes[gi, pi]
        for w, col in (("Fri", C1), ("Sat", C2)):
            series, names = [], []
            for r in RECS:
                if wd_type(r.weekday) != w:
                    continue
                x = group_series(r, p, cams)
                if np.isfinite(x).sum() >= 20:
                    series.append(x); names.append(r.name)
            if not series:
                continue
            shape, n = two_way_shape(series)
            # each day on the pooled scale: subtract its own level (fitted against the shape)
            for x, nm in zip(series, names):
                c = np.nanmean(x - shape)
                ax.plot(WIN, np.exp(x - c), color=col, lw=.6, alpha=.45)
                cov = np.isfinite(x)
                per_day.append(dict(group=gname, prayer=p, wd=w, rec=nm, minutes=int(cov.sum()),
                                    pre_covered=int(cov[PRE].sum())))
            cur = np.exp(shape)
            ax.plot(WIN, cur, color=col, lw=2.2, label=f"{w} (mean of {n} day{'s' if n > 1 else ''})")
            # characterise the pooled shape
            m = WIN
            dip_zone = (m >= 0) & (m <= 25)
            i_dip = np.flatnonzero(dip_zone)[np.argmin(cur[dip_zone])]
            pk_zone = (m >= 10) & (m <= 90)
            i_pk = np.flatnonzero(pk_zone)[np.argmax(cur[pk_zone])]
            half_up = cur[i_dip] + .5 * (cur[i_pk] - cur[i_dip])
            up = np.flatnonzero((m > m[i_dip]) & (m <= m[i_pk]) & (cur >= half_up))
            half_down = 1 + .5 * (cur[i_pk] - 1)
            dn = np.flatnonzero((m > m[i_pk]) & (cur <= half_down))
            rows.append(dict(group=gname, prayer=p, wd=w, days=n, before_m30=cur[m == -30][0],
                             dip=cur[i_dip], dip_at=int(m[i_dip]), surge_half_at=int(m[up[0]]) if len(up) else np.nan,
                             peak=cur[i_pk], peak_at=int(m[i_pk]),
                             half_decay_after_peak=int(m[dn[0]] - m[i_pk]) if len(dn) and cur[i_pk] > 1.1 else np.nan,
                             plateau_60_90=cur[(m >= 60)].mean()))
        ax.axvline(0, color=INK2, lw=.7, ls="--"); ax.axhline(1, color=INK2, lw=.5)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g")); ax.yaxis.set_minor_formatter(FormatStrFormatter(""))
        if gi == 0:
            ax.set_title(p.capitalize(), loc="left")
        if pi == 0:
            ax.set_ylabel(f"{gname}\n(x level before adhan)")
        if gi == 0 and pi in (1, 0):
            ax.legend(fontsize=7, loc="upper left")
for ax in axes[-1]:
    ax.set_xlabel("minutes from adhan")
fig.suptitle("Crowd change around each adhan (thick: mean shape; thin: individual days, placed on the same scale)", x=.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_prayer_shapes.png"), dpi=130); plt.close(fig)
SH = pd.DataFrame(rows)
with pd.option_context("display.width", 250, "display.max_rows", 100):
    say(SH.round(2).to_string(index=False))
say("Coverage (minutes of the 151-minute window per day; pre = of the 10 minutes before the adhan):")
PD = pd.DataFrame(per_day)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    say(PD[PD.group == "A+E+F+H"].pivot_table(index=["prayer", "wd"], columns="rec", values="minutes").fillna(0).astype(int).to_string())

# ---------------------------------------------------------------------------------------
# 3. my table and the hypotheses
# ---------------------------------------------------------------------------------------
say("\n== 3. Core sum (A, C, F, H): peak in [-30, +60] (minutes where all four are observed), level before, plateau ==")
rows = []
for r in RECS:
    for p in PRAYERS:
        x = np.exp(group_series(r, p, CORE))
        win = (WIN >= -30) & (WIN <= 60)
        if np.isfinite(x[win]).sum() < 15:
            continue
        rows.append(dict(rec=r.name, day=r.day, wd=wd_type(r.weekday), prayer=p, minutes=int(np.isfinite(x[win]).sum()),
                         peak=np.nanmax(x[win]), before=np.nanmean(x[PRE]) if np.isfinite(x[PRE]).sum() >= 3 else np.nan,
                         min_0_20=np.nanmin(x[(WIN >= 0) & (WIN <= 20)]) if np.isfinite(x[(WIN >= 0) & (WIN <= 20)]).any() else np.nan,
                         mean_m60_m30=np.nanmean(x[(WIN >= -60) & (WIN < -30)]) if np.isfinite(x[(WIN >= -60) & (WIN < -30)]).sum() >= 5 else np.nan,
                         plateau_60_90=np.nanmean(x[WIN >= 60]) if np.isfinite(x[WIN >= 60]).sum() >= 5 else np.nan))
BT = pd.DataFrame(rows)
with pd.option_context("display.width", 250):
    say(BT.round(0).to_string(index=False))
# Sep 11 cam_F gap check
F = full["20260911_1100"].values[:, ev.UI["cam_F"]]
miss = np.flatnonzero(~np.isfinite(F[660:1275])) + 660
say(f"Sep 11 cam_F unobserved minutes: {len(miss)}, {miss.min()//60:02d}:{miss.min()%60:02d} to {miss.max()//60:02d}:{miss.max()%60:02d}"
    " (most in one run) -> the Sep 11 Asr core sum is missing cam_F there.")

# ---------------------------------------------------------------------------------------
# 4. Week-to-week stability (Sep 11 vs 18, Sep 12 vs 19, prayer-aligned, released rows)
# ---------------------------------------------------------------------------------------
say("\n== 4. Week-to-week: log ratio (week 2 / week 1) of the group sum at the same minutes from adhan ==")
PHASES = {"before [-60,0)": (-60, -1), "dip [0,20]": (0, 20), "surge [21,50]": (21, 50), "after [51,90]": (51, 90)}
rows = []
fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharey=True)
for wi, (d1, d2) in enumerate([("20260911_1100", "20260918_1100"), ("20260912_1100", "20260919_1100")]):
    r1, r2 = full[d1], released[d2]
    for pi, p in enumerate(ev.DAY_PRAYERS):
        ax = axes[wi, pi]
        for gname, cams in GROUPS.items():
            cams = [c for c in cams if np.isfinite(r2.values[:, ev.UI[c]]).any() and np.isfinite(r1.values[:, ev.UI[c]]).any()]
            if not cams:
                continue
            lr = group_series(r2, p, cams) - group_series(r1, p, cams)
            ok = np.isfinite(lr)
            if ok.sum() < 10:
                continue
            ax.plot(WIN[ok], np.exp(lr[ok]), ".", ms=3, label=f"{gname} ({''.join(c[-1] for c in cams)})")
            r = dict(pair=f"{d2[:8]}/{d1[:8]}", prayer=p, group="".join(c[-1] for c in cams), n=int(ok.sum()),
                     overall=np.exp(np.nanmean(lr)))
            for ph, (a, b) in PHASES.items():
                z = ok & (WIN >= a) & (WIN <= b)
                r[ph] = np.exp(lr[z].mean()) if z.sum() >= 4 else np.nan
            rows.append(r)
        ax.axhline(1, color=INK2, lw=.6); ax.axvline(0, color=INK2, lw=.6, ls="--"); ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g")); ax.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
        ax.set_title(f"{p.capitalize()}: {d2[4:8]} / {d1[4:8]}", loc="left")
        if pi == 0:
            ax.set_ylabel("week 2 / week 1")
        if wi == 1:
            ax.set_xlabel("minutes from adhan")
axes[0, 0].legend(fontsize=7)
fig.suptitle("Is the weekly growth a level shift (flat line) or a change of shape?", x=.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_week_stability.png"), dpi=130); plt.close(fig)
WS = pd.DataFrame(rows)
with pd.option_context("display.width", 250):
    say(WS.round(2).to_string(index=False))
say("Spread of the phase ratios within a prayer (max/min) - 1 means level-only growth:")
ph = WS[list(PHASES)]
say((ph.max(1) / ph.min(1)).round(2).describe().round(2).to_dict())

# shape correlation week 1 vs week 2 for the per-camera fitted shapes (allowed: all data)
pc1 = PrayerCurves().fit([full["20260911_1100"], full["20260912_1100"]])
pc2 = PrayerCurves().fit([released["20260918_1100"], released["20260919_1100"]])
rows = []
for (u, w, p), s1 in pc1.shapes.items():
    if w == "all" or u not in ev.SCORED_UNITS:
        continue
    s2 = pc2.shapes.get((u, w, p))
    if s2 is None:
        continue
    rows.append(dict(unit=u, wd=w, prayer=p, corr=np.corrcoef(s1, s2)[0, 1],
                     mean_abs_diff=np.mean(np.abs(np.exp(s1) - np.exp(s2)))))
SC = pd.DataFrame(rows)
say("Per-camera shape agreement, week 1 (Sep 11/12 full) vs week 2 (Sep 18/19 released rows):")
say(SC.groupby(["wd", "prayer"])[["corr", "mean_abs_diff"]].median().round(2).to_string())
OUT.close()
