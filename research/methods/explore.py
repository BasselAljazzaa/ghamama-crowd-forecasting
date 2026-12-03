"""Round 2 data exploration: figures for reports/round_02_exploration.md.

Run from the project root:  python methods/explore.py
Writes reports/figures/*.png and reports/figures/exploration_numbers.txt (the numbers quoted
in the exploration report). Uses only train.csv, the released rows of test.csv and our own
prayer-time formula.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
os.makedirs(FIG, exist_ok=True)
OUT = open(os.path.join(FIG, "exploration_numbers.txt"), "w", encoding="utf-8")

# reference palette (dataviz skill): fixed categorical order, text in ink colours
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "lines.linewidth": 1.6, "legend.frameon": False})
PK = ["dhuhr", "asr", "maghrib", "isha"]
CORE = ["cam_A", "cam_C", "cam_F", "cam_H"]          # present on every recording
AH = ev.SCORED_UNITS


def say(*a):
    print(*a)
    print(*a, file=OUT)


def hhmm(m):
    return f"{int(m)//60:02d}:{int(m)%60:02d}"


full, released, holes = ev.load_data()
DAYS = {}                                             # day -> 1440 x 13 grid (all recordings of the day)
for src in (full, released):
    for r in src.values():
        v = DAYS.setdefault(r.day, np.full((1440, len(ev.UNITS)), np.nan))
        ok = np.isfinite(r.values)
        v[ok] = r.values[ok]
WD = {d: pd.Timestamp(d).day_name()[:3] for d in DAYS}
P = {d: ev.prayer_times(d) for d in DAYS}
say("Prayer times (our formula):")
for d in sorted(DAYS):
    say(" ", d, WD[d], {k: hhmm(v) for k, v in P[d].items()})


def col(d, u):
    return DAYS[d][:, ev.UI[u]]


def smooth(x, w=5):
    return pd.Series(x).rolling(w, center=True, min_periods=max(1, w // 2)).mean().values


def core_mean(d):
    with np.errstate(all="ignore"):
        V = DAYS[d][:, [ev.UI[u] for u in CORE]]
        return np.where(np.isfinite(V).all(1), V.mean(1), np.nan)


# ---------------------------------------------------------------------------------------
# 1. Daily shape per camera
# ---------------------------------------------------------------------------------------
say("\n== 1. Daily shape (cameras A-H; 15-min means; full days Sep 11/12, released Sep 18/19) ==")
fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharex=True)
t = np.arange(1440)
spec = [("2026-09-11", C1, "-", "Fri Sep 11 (full)"), ("2026-09-12", C2, "-", "Sat Sep 12 (full)"),
        ("2026-09-18", C1, ":", "Fri Sep 18 (released rows)"), ("2026-09-19", C2, ":", "Sat Sep 19 (released rows)")]
for ax, u in zip(axes.ravel(), AH):
    for d, c, ls, lab in spec:
        x = col(d, u)
        if ls == "-":
            ax.plot(t / 60, smooth(x, 9), color=c, ls=ls, label=lab)
        else:
            ax.plot(t / 60, x, ".", color=c, ms=2.2, alpha=.7, label=lab)
    for k in PK:
        ax.axvline(P["2026-09-11"][k] / 60, color=INK2, lw=.6, ls="--")
    ax.set_title(u, loc="left", fontsize=10)
    ax.set_xlim(10.9, 21.4)
for ax in axes[-1]:
    ax.set_xlabel("clock hour (dashed: Dhuhr, Asr, Maghrib, Isha on Sep 11)")
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.suptitle("People per camera through the day", x=.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_daily_shape.png"), dpi=130); plt.close(fig)

rows = []
for d in ["2026-09-11", "2026-09-12"]:
    for u in AH:
        x = smooth(col(d, u), 15)
        if not np.isfinite(x).any():
            continue
        i = int(np.nanargmax(x)); lo = int(np.nanargmin(np.where(t >= 690, x, np.nan)))
        rows.append(dict(day=d, unit=u, mean=np.nanmean(col(d, u)), peak=hhmm(i), peak_val=x[i],
                         low_after_1130=hhmm(lo), low_val=x[lo]))
tab = pd.DataFrame(rows)
say(tab.round(1).to_string(index=False))
hourly = {}
for d in ["2026-09-11", "2026-09-12", "2026-09-18", "2026-09-19"]:
    cm = core_mean(d)
    hourly[d] = [np.nanmean(cm[h * 60:(h + 1) * 60]) if np.isfinite(cm[h * 60:(h + 1) * 60]).any() else np.nan
                 for h in range(11, 22)]
say("Core-camera mean (A, C, F, H) per clock hour:")
say(pd.DataFrame(hourly, index=[f"{h}:00" for h in range(11, 22)]).round(0).to_string())

# ---------------------------------------------------------------------------------------
# 5 (first, the groups are used by section 2). Camera relationships
# ---------------------------------------------------------------------------------------
say("\n== 5. Camera relationships ==")


def changes(d, lag=5):
    V = DAYS[d][:, [ev.UI[u] for u in AH]]
    S = pd.DataFrame(V, columns=AH).rolling(3, center=True).mean()
    return S.shift(-lag) - S


lvl = pd.concat([pd.DataFrame(DAYS[d][:, [ev.UI[u] for u in AH]], columns=AH) for d in ["2026-09-11", "2026-09-12"]])
chg = pd.concat([changes(d) for d in ["2026-09-11", "2026-09-12"]])
C_lvl, C_chg = lvl.corr(), chg.corr()
say("Correlation of levels (Sep 11+12):"); say(C_lvl.round(2).to_string())
say("Correlation of 5-minute changes (3-min smoothed; Sep 11+12):"); say(C_chg.round(2).to_string())
Z = linkage(squareform(1 - C_chg.values, checks=False), "average")
groups = fcluster(Z, 3, "maxclust")
GROUPS = {}
for u, g in zip(AH, groups):
    GROUPS.setdefault(int(g), []).append(u)
say("Hierarchical clustering (average linkage, distance 1 - corr of changes), 3 groups:", GROUPS)
stab = {}
for d in ["2026-09-11", "2026-09-12", "2026-09-04", "2026-09-05"]:
    c = changes(d).dropna(axis=1, how="all").corr()
    zz = linkage(squareform(1 - c.values, checks=False), "average")
    stab[d] = dict(zip(c.columns, fcluster(zz, 3, "maxclust")))
say("Groups per day (labels are arbitrary per day; compare memberships):")
for d, m in stab.items():
    gg = {}
    for u, g in m.items():
        gg.setdefault(int(g), []).append(u[-1])
    say(" ", d, sorted("".join(v) for v in gg.values()))
# test days: include cameras I-M (released rows only)
for d in ["2026-09-18", "2026-09-19"]:
    V = pd.DataFrame(DAYS[d], columns=ev.UNITS).dropna(axis=1, how="all")
    S = V.rolling(3, center=True).mean(); cc = (S.shift(-5) - S).corr()
    say(f"  {d} correlation of 5-min changes incl. I-M (released rows):")
    say(cc.round(2).to_string())

fig, axs = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw=dict(width_ratios=[1, 1, .9]))
for ax, M, title in [(axs[0], C_lvl, "levels"), (axs[1], C_chg, "5-minute changes")]:
    im = ax.imshow(M.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(8), [u[-1] for u in AH]); ax.set_yticks(range(8), [u[-1] for u in AH]); ax.grid(False)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M.values[i, j]) > .6 else INK)
    ax.set_title(f"Correlation of {title}, Sep 11+12", loc="left")
dendrogram(Z, labels=[u[-1] for u in AH], ax=axs[2], color_threshold=0, above_threshold_color=INK2)
axs[2].set_title("Camera tree (1 - corr of changes)", loc="left"); axs[2].grid(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_camera_relationships.png"), dpi=130); plt.close(fig)

say("Best single explainer of each camera (Sep 11+12; scale = sum ratio; MAE relative to the camera's mean):")
best_rows = []
for u in AH:
    y = lvl[u].values; res = []
    for c in AH:
        if c == u:
            continue
        x = lvl[c].values; ok = np.isfinite(x) & np.isfinite(y)
        k = y[ok].sum() / x[ok].sum(); res.append((np.abs(y[ok] - k * x[ok]).mean() / y[ok].mean(), c, C_chg.loc[u, c]))
    res.sort()
    best_rows.append(dict(unit=u, best_level=res[0][1], rel_mae=res[0][0],
                          best_change=C_chg.loc[u].drop(u).idxmax(), corr_change=C_chg.loc[u].drop(u).max()))
say(pd.DataFrame(best_rows).round(2).to_string(index=False))

# ---------------------------------------------------------------------------------------
# 2. Prayers
# ---------------------------------------------------------------------------------------
say("\n== 2. Prayer-aligned behaviour (Sep 11, 12 full days; each camera divided by its day mean) ==")
W = np.arange(-60, 76)
gnames = {g: "+".join(u[-1] for u in us) for g, us in GROUPS.items()}
fig, axes = plt.subplots(len(GROUPS), 4, figsize=(13, 2.6 * len(GROUPS)), sharex=True)
prow = []
for gi, (g, us) in enumerate(sorted(GROUPS.items())):
    for pi, k in enumerate(PK):
        ax = axes[gi, pi]
        for d, c in [("2026-09-11", C1), ("2026-09-12", C2), ("2026-09-18", C1), ("2026-09-19", C2)]:
            curves = []
            for u in us:
                x = col(d, u); m = np.nanmean(DAYS["2026-09-11" if d < "2026-09-15" else d][:, ev.UI[u]])
                if not np.isfinite(x).any():
                    continue
                tt = np.rint(P[d][k] + W).astype(int)
                curves.append(x[tt] / np.nanmean(x))
            if not curves:
                continue
            with np.errstate(all="ignore"):
                cv = np.nanmean(np.vstack(curves), 0)
            if d in ("2026-09-11", "2026-09-12"):
                ax.plot(W, smooth(cv, 3), color=c, label=f"{WD[d]} {d[5:]}")
                pre = np.nanmean(cv[(W >= -45) & (W < -30)]); dur = np.nanmean(cv[(W >= 0) & (W < 15)])
                aft = np.nanmean(cv[(W >= 20) & (W < 40)]); late = np.nanmean(cv[(W >= 50) & (W < 75)])
                pk = W[np.nanargmax(smooth(cv, 5))]
                prow.append(dict(group=gnames[g], prayer=k, day=d, before_45_30=pre, adhan_0_15=dur,
                                 after_20_40=aft, after_50_75=late, peak_min=int(pk), peak=np.nanmax(smooth(cv, 5))))
            else:
                ax.plot(W, cv, ".", color=c, ms=2, alpha=.6, label=f"{WD[d]} {d[5:]} (released)")
        ax.axvline(0, color=INK2, lw=.7, ls="--")
        if gi == 0:
            ax.set_title(k.capitalize(), loc="left")
        if pi == 0:
            ax.set_ylabel(f"group {gnames[g]}\n(count / day mean)")
for ax in axes[-1]:
    ax.set_xlabel("minutes from adhan")
axes[0, 0].legend(fontsize=7, loc="upper left")
fig.suptitle("Crowd around each prayer, by camera group", x=.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_prayer_aligned.png"), dpi=130); plt.close(fig)
pt = pd.DataFrame(prow)
say(pt.round(2).to_string(index=False))

# surge duration on the core mean: minutes the 5-min smoothed core mean stays above its value
# 45 minutes before the adhan + 25% of it
say("Core mean around each prayer (Sep 11/12): level 45-30 min before, peak, minute of peak, minutes above 1.25 x before-level")
for d in ["2026-09-11", "2026-09-12"]:
    cm = smooth(core_mean(d), 5)
    for k in PK:
        tt = np.rint(P[d][k] + W).astype(int); cv = cm[tt]
        pre = np.nanmean(cv[(W >= -45) & (W < -30)]); above = int(np.nansum(cv > 1.25 * pre))
        say(f"  {d} {WD[d]} {k:8s} before {pre:6.1f}  peak {np.nanmax(cv):6.1f} at {W[np.nanargmax(cv)]:+d} min  above1.25x {above} min")

# ---------------------------------------------------------------------------------------
# 3. Friday vs Saturday
# ---------------------------------------------------------------------------------------
say("\n== 3. Friday vs Saturday (same week, prayer-aligned windows) ==")
WINDOWS = [("11:00 to Dhuhr-30", None, ("dhuhr", -30)), ("Dhuhr-30 to Dhuhr+75 (Jumu'ah)", ("dhuhr", -30), ("dhuhr", 75)),
           ("Dhuhr+75 to Asr", ("dhuhr", 75), ("asr", 0)), ("Asr to Asr+60", ("asr", 0), ("asr", 60)),
           ("Asr+60 to Maghrib", ("asr", 60), ("maghrib", 0)), ("Maghrib to Isha", ("maghrib", 0), ("isha", 0)),
           ("Isha to Isha+60", ("isha", 0), ("isha", 60))]


def window_minutes(d, a, b):
    lo = 660 if a is None else P[d][a[0]] + a[1]
    hi = 1275 if b is None else P[d][b[0]] + b[1]
    return np.arange(int(np.ceil(lo)), int(np.floor(hi)))


def wmean(d, u, a, b):
    x = col(d, u)[window_minutes(d, a, b)]
    return np.nanmean(x) if np.isfinite(x).sum() >= 5 else np.nan


rows = []
for fri, sat in [("2026-09-11", "2026-09-12"), ("2026-09-18", "2026-09-19"), ("2026-09-04", "2026-09-05")]:
    for name, a, b in WINDOWS:
        r = dict(pair=f"{fri[5:]}/{sat[5:]}", window=name)
        for u in AH:
            f_, s_ = wmean(fri, u, a, b), wmean(sat, u, a, b)
            r[u[-1]] = f_ / s_ if np.isfinite(f_) and np.isfinite(s_) and s_ > 0 else np.nan
        cf = np.nanmean(core_mean(fri)[window_minutes(fri, a, b)]); cs = np.nanmean(core_mean(sat)[window_minutes(sat, a, b)])
        r["core_fri"], r["core_sat"], r["core_ratio"] = cf, cs, cf / cs
        rows.append(r)
fs = pd.DataFrame(rows)
say("Friday / Saturday ratio of the window mean, per camera, and the core mean (A, C, F, H):")
with pd.option_context("display.width", 250):
    say(fs.round(2).to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (fri, sat) in zip(axs, [("2026-09-11", "2026-09-12"), ("2026-09-18", "2026-09-19")]):
    for d, c in [(fri, C1), (sat, C2)]:
        tt = np.arange(660, 1275); ali = ev.prayer_warp(d, "2026-09-11", tt)
        cm = core_mean(d)[tt]
        if d in ("2026-09-11", "2026-09-12"):
            ax.plot(ali / 60, smooth(cm, 9), color=c, label=f"{WD[d]} {d[5:]}")
        else:
            ax.plot(ali / 60, cm, ".", color=c, ms=2.5, label=f"{WD[d]} {d[5:]} (released rows)")
    for k in PK:
        ax.axvline(P["2026-09-11"][k] / 60, color=INK2, lw=.6, ls="--")
    ax.set_title(f"Core mean (A, C, F, H): {fri[5:]} vs {sat[5:]}", loc="left"); ax.legend(fontsize=8)
    ax.set_xlabel("hour on the Sep 11 prayer clock (each day shifted so prayers line up)")
axs[0].set_ylabel("people per camera")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_friday_vs_saturday.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------------------
# 4. Week-to-week growth
# ---------------------------------------------------------------------------------------
say("\n== 4. Week-to-week growth: ratio of window means, same weekday, prayer-aligned windows ==")
rows = []
for wd, days in [("Fri", ["2026-09-04", "2026-09-11", "2026-09-18"]), ("Sat", ["2026-09-05", "2026-09-12", "2026-09-19"])]:
    for name, a, b in WINDOWS:
        r = dict(weekday=wd, window=name)
        vals = {}
        for d in days:
            # only minutes observed (released) on every day being compared -> use positions
            vals[d] = core_mean(d)[window_minutes(d, a, b)]
        for (d0, d1) in [(days[0], days[1]), (days[1], days[2])]:
            x0, x1 = vals[d0], vals[d1]
            n = min(len(x0), len(x1)); x0, x1 = x0[:n], x1[:n]
            ok = np.isfinite(x0) & np.isfinite(x1)
            r[f"{d1[5:]}/{d0[5:]}"] = x1[ok].mean() / x0[ok].mean() if ok.sum() >= 5 else np.nan
            r[f"n_{d1[5:]}"] = int(ok.sum())
        rows.append(r)
gr = pd.DataFrame(rows)
with pd.option_context("display.width", 250):
    say(gr.round(2).to_string(index=False))
say("Per camera, whole released overlap, Sep 18 vs 11 and Sep 19 vs 12 (prayer-aligned minute pairs):")
for d0, d1 in [("2026-09-11", "2026-09-18"), ("2026-09-12", "2026-09-19")]:
    tt = np.flatnonzero(np.isfinite(DAYS[d1]).any(1))
    t0 = np.rint(ev.prayer_warp(d1, d0, tt)).astype(int)
    r = {}
    for u in AH:
        a_, b_ = col(d0, u)[t0], col(d1, u)[tt]; ok = np.isfinite(a_) & np.isfinite(b_)
        r[u[-1]] = round(float(b_[ok].mean() / a_[ok].mean()), 2) if ok.sum() > 30 else None
    say(f"  {d1[5:]}/{d0[5:]}", r)

fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (wd, days) in zip(axs, [("Fri", ["2026-09-04", "2026-09-11", "2026-09-18"]), ("Sat", ["2026-09-05", "2026-09-12", "2026-09-19"])]):
    for d, c in zip(days, [C3, C1 if wd == "Fri" else C2, C4]):
        tt = np.arange(240, 1320); ali = ev.prayer_warp(d, "2026-09-11", tt); cm = core_mean(d)[tt]
        style = dict(ls="-") if d not in ("2026-09-18", "2026-09-19") else dict(ls="none", marker=".", ms=2.5)
        ax.plot(ali / 60, smooth(cm, 9) if style.get("ls") == "-" else cm, color=c, label=d, **style)
    for k in PK:
        ax.axvline(P["2026-09-11"][k] / 60, color=INK2, lw=.6, ls="--")
    ax.set_xlim(10.9, 21.6); ax.set_title(f"{dict(Fri='Fridays', Sat='Saturdays')[wd]}, three weeks (core mean)", loc="left"); ax.legend(fontsize=8)
    ax.set_xlabel("hour on the Sep 11 prayer clock")
axs[0].set_ylabel("people per camera")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_week_growth.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------------------
# 6. Short-term behaviour
# ---------------------------------------------------------------------------------------
say("\n== 6. Short-term behaviour (Sep 11+12): median |x(t+k) - x(t)| / camera mean, and counter noise ==")
rows = []
lags = [1, 2, 5, 10, 15, 30]
for u in AH:
    r = dict(unit=u)
    xs = [col(d, u) for d in ["2026-09-11", "2026-09-12"]]
    mean = np.nanmean(np.concatenate(xs))
    r["mean"] = mean
    for k in lags:
        dd = np.concatenate([np.abs(x[k:] - x[:-k]) for x in xs]); r[f"lag{k}"] = np.nanmedian(dd) / mean
    # counter noise: e(t) = x(t) - (x(t-1) + x(t+1)) / 2 removes any locally straight signal;
    # for white noise of sd s, e has sd s * sqrt(1.5). Robust sd via the median absolute deviation.
    e = np.concatenate([x[1:-1] - (x[:-2] + x[2:]) / 2 for x in xs]); e = e[np.isfinite(e)]
    sd = 1.4826 * np.median(np.abs(e - np.median(e))) / np.sqrt(1.5)
    r["noise_sd"] = sd; r["noise_rel"] = sd / mean
    # what even a perfect method still pays on a white-noise counter: mean |noise| = sd * sqrt(2/pi)
    r["noise_mae"] = sd * np.sqrt(2 / np.pi)
    # interpolation error over a 9-minute gap (simulated on the full days)
    errs = []
    for x in xs:
        for s in range(661, 1260, 3):
            a_, b_ = s - 1, s + 9
            if np.isfinite(x[a_]) and np.isfinite(x[b_]):
                tt = np.arange(s, s + 9); itp = x[a_] + (x[b_] - x[a_]) * (tt - a_) / (b_ - a_)
                errs.append(np.nanmean(np.abs(x[tt] - itp)))
    r["interp9_mae"] = np.nanmean(errs)
    rows.append(r)
st = pd.DataFrame(rows)
say(st.round(3).to_string(index=False))
say("noise_sd: white-noise part of the counter (robust second difference); noise_mae = sd*sqrt(2/pi) is the floor"
    " any method pays; interp9_mae: MAE of linear interpolation across a 9-minute gap.")
say("Share of the 9-minute interpolation error that is counter noise (noise_mae / interp9_mae):",
    dict(zip(st.unit, (st.noise_mae / st.interp9_mae).round(2))))

fig, ax = plt.subplots(figsize=(7, 3.8))
cols = [C1, C2, C3, C4, "#e87ba4", "#008300", "#eda100", "#e34948"]
for (_, r), c in zip(st.iterrows(), cols):
    ax.plot(lags, [r[f"lag{k}"] for k in lags], "o-", color=c, ms=4, label=r.unit)
ax.set_xscale("log"); ax.set_xticks(lags, [str(k) for k in lags])
ax.set_xlabel("minutes ahead (k)"); ax.set_ylabel("median |change| / camera mean")
ax.set_title("How much a camera changes in k minutes (Sep 11+12)", loc="left")
ax.legend(ncol=4, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_short_term_change.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------------------
# 7. Other checks
# ---------------------------------------------------------------------------------------
say("\n== 7. Other checks ==")
for d in sorted(DAYS):
    V = DAYS[d][:, :8]
    say(f"  {d}: min {np.nanmin(V):.2f}  share of non-integer values {np.mean((V[np.isfinite(V)] % 1) != 0):.2f}  "
        f"zeros {int((V == 0).sum())}")
say("  missing holes on the test days per camera:", holes[holes.kind == "missing"].groupby(["recording", "unit"]).size().unstack(0).fillna(0).astype(int).T.to_dict("index"))
OUT.close()
