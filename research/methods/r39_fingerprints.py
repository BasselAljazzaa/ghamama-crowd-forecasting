"""
Round 39, task 1: camera fingerprints.
Sources: every train recording (Sep 4 Jumu'ah block, Sep 5 Fajr / Dhuhr / Isha blocks, Sep 11 and Sep 12 full days) and
the released blocks of Fri 18 / Sat 19 (released minutes only).
Per camera u, day d, prayer p (adhan a from ev.prayer_times; Friday dhuhr = Jumu'ah), on tau = minute - a in [-60, +90]:
  s        5-minute centred mean of the counts (min 3 finite minutes)
  base     median s on [-60, -45]                      (quiet level before the inflow)
  pre_pk   max s on [-45, +5], t_pre = its tau         (inflow peak)
  t_rise   first tau in [-45, t_pre] with s >= base + 0.5 (pre_pk - base)   (half-rise of the inflow)
  plat     median s on [+5, +15]                       (level while the prayer runs)
  ex_pk    max s on [+10, +60] (+10..+75 for Jumu'ah), t_ex = its tau      (exit peak)
  t_exr    first tau in [+5, t_ex] with s >= trough + 0.5 (ex_pk - trough), trough = min s on [+5, t_ex] (exit half-rise)
  t_dec    minutes after t_ex until s <= post + 0.5 (ex_pk - post), post = median s on [t_ex+25, t_ex+40] (half-decay)
  exit/in  ex_pk / pre_pk ; area ratio = sum (s - base)+ on [+10, +60] / sum (s - base)+ on [-45, 0]
A window statistic needs >= 60% finite minutes in its window, else NaN.
Noise: rel = median |x - s| / s (s > 1); dlog = std of the first difference of log(x + 1); ac1 = lag-1 autocorrelation
of the residual x - s.
    python methods/r39_fingerprints.py -> reports/figures/round39_fingerprints.txt, round39_fp_cam_<X>.png,
                                          cache/r39/fingerprints.pkl
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r14_common  # noqa: E402,F401

warnings.simplefilter("ignore")
FIG = os.path.join(ev.ROOT, "reports", "figures")
OUTC = os.path.join(ev.CACHE_DIR, "r39")
for p in (FIG, OUTC):
    assert os.path.abspath(p).startswith(ev.ROOT)
PRAYERS = ("fajr", "dhuhr", "asr", "maghrib", "isha")
TAU = np.arange(-60, 91)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def recordings():
    full, released, holes = ev.load_data()
    recs = list(full.values()) + list(released.values())
    return recs, full, released


def day_values(recs):
    """day -> 1440 x 13 array (union of that day's recordings)."""
    out = {}
    for r in recs:
        V = r.values
        if r.day not in out:
            out[r.day] = np.full_like(V, np.nan)
        out[r.day] = np.where(np.isfinite(V), V, out[r.day])
    return out


def smooth(x):
    return pd.Series(x).rolling(5, center=True, min_periods=3).mean().values


def frac_ok(v):
    return np.isfinite(v).mean() if len(v) else 0.0


def window_stats(x, prayer, friday):
    """x: counts on TAU (151 values). Returns dict of statistics."""
    s = smooth(x)
    T = TAU

    def sel(a, b):
        m = (T >= a) & (T <= b)
        return s[m], T[m], x[m]

    o = {}
    v, _, xr = sel(-60, -45)
    o["base"] = np.nanmedian(v) if frac_ok(xr) >= 0.6 else np.nan
    v, tt, xr = sel(-45, 5)
    if frac_ok(xr) >= 0.6 and np.isfinite(v).any():
        i = np.nanargmax(v)
        o["pre_pk"], o["t_pre"] = v[i], tt[i]
        if np.isfinite(o["base"]):
            thr = o["base"] + 0.5 * (o["pre_pk"] - o["base"])
            k = np.flatnonzero((v[: i + 1] >= thr))
            o["t_rise"] = tt[k[0]] if len(k) else np.nan
    v, _, xr = sel(5, 15)
    o["plat"] = np.nanmedian(v) if frac_ok(xr) >= 0.6 else np.nan
    hi = 75 if (prayer == "dhuhr" and friday) else 60
    v, tt, xr = sel(10, hi)
    if frac_ok(xr) >= 0.6 and np.isfinite(v).any():
        i = np.nanargmax(v)
        o["ex_pk"], o["t_ex"] = v[i], tt[i]
        v2, tt2, _ = sel(5, tt[i])
        if np.isfinite(v2).any():
            tr = np.nanmin(v2)
            thr = tr + 0.5 * (o["ex_pk"] - tr)
            k = np.flatnonzero(v2 >= thr)
            o["t_exr"] = tt2[k[0]] if len(k) else np.nan
        v3, tt3, xr3 = sel(tt[i] + 25, tt[i] + 40)
        if frac_ok(xr3) >= 0.6:
            post = np.nanmedian(v3)
            v4, tt4, _ = sel(tt[i], tt[i] + 40)
            thr = post + 0.5 * (o["ex_pk"] - post)
            k = np.flatnonzero(v4 <= thr)
            o["t_dec"] = tt4[k[0]] - tt[i] if len(k) else np.nan
    if np.isfinite(o.get("ex_pk", np.nan)) and np.isfinite(o.get("pre_pk", np.nan)) and o["pre_pk"] > 0:
        o["exit_in"] = o["ex_pk"] / o["pre_pk"]
    if np.isfinite(o.get("base", np.nan)):
        a_in, _, xa = sel(-45, 0)
        a_ex, _, xb = sel(10, 60)
        if frac_ok(xa) >= 0.6 and frac_ok(xb) >= 0.6:
            num = np.nansum(np.clip(a_ex - o["base"], 0, None))
            den = np.nansum(np.clip(a_in - o["base"], 0, None))
            o["area_ratio"] = num / den if den > 0 else np.nan
    return o, s


def noise_stats(x):
    s = smooth(x)
    ok = np.isfinite(x) & np.isfinite(s) & (s > 1)
    rel = np.nanmedian(np.abs(x[ok] - s[ok]) / s[ok]) if ok.sum() > 20 else np.nan
    lx = np.log(x + 1)
    d = np.diff(lx)
    dl = np.nanstd(d) if np.isfinite(d).sum() > 20 else np.nan
    r = x - s
    r0, r1 = r[:-1], r[1:]
    m = np.isfinite(r0) & np.isfinite(r1)
    ac = np.corrcoef(r0[m], r1[m])[0, 1] if m.sum() > 20 else np.nan
    return rel, dl, ac


def main():
    recs, full, released = recordings()
    D = day_values(recs)
    days = sorted(D)
    wd = {r.day: r.weekday for r in recs}
    L = []
    say = lambda *a: (print(*a), L.append(" ".join(str(x) for x in a)))  # noqa: E731
    say("# Round 39, task 1: camera fingerprints (methods/r39_fingerprints.py)")
    say("# days:", ", ".join(f"{d} {wd[d]}" for d in days), "| Sep 18/19 = released minutes only")

    # coverage and level
    say("\n## 1. Coverage (finite minutes per day) and level")
    cov = pd.DataFrame({d: [int(np.isfinite(D[d][:, ev.UI[u]]).sum()) for u in ev.UNITS] for d in days}, index=ev.UNITS)
    say(cov.to_string())
    say("\nMean count per finite minute, per day (NaN = camera not recorded that day):")
    lev = pd.DataFrame({d: [np.nanmean(D[d][:, ev.UI[u]]) if np.isfinite(D[d][:, ev.UI[u]]).any() else np.nan
                            for u in ev.UNITS] for d in days}, index=ev.UNITS)
    say(lev.round(1).to_string())
    say("\nPooled mean over all days (NaN-skipping per day, then mean of finite days) and median per minute on Sep 11+12:")
    pooled = pd.DataFrame({"mean_of_days": lev.mean(axis=1, skipna=True),
                           "mean_with_nan_days": lev.mean(axis=1, skipna=False),
                           "median_sep11_12": [np.nanmedian(np.r_[D["2026-09-11"][:, ev.UI[u]], D["2026-09-12"][:, ev.UI[u]]])
                                               for u in ev.UNITS]}, index=ev.UNITS)
    say(pooled.round(1).to_string())
    say("  -> E (and I-M) give NaN in a plain mean over days because E is absent on every Sep 4 / Sep 5 recording and "
        "I-M on every train day.")

    # E vs A
    say("\n## 2. E vs A (minutes where both finite)")
    for d in days:
        a, e = D[d][:, ev.UI["cam_A"]], D[d][:, ev.UI["cam_E"]]
        m = np.isfinite(a) & np.isfinite(e) & (a > 0)
        if m.sum() < 20:
            say(f"  {d}: E not recorded with A ({m.sum()} common minutes)")
            continue
        r = e[m] / a[m]
        la, le = np.log(a[m] + 1), np.log(e[m] + 1)
        da, de = np.diff(smooth(a)[m]), np.diff(smooth(e)[m])
        ok = np.isfinite(da) & np.isfinite(de)
        say(f"  {d}: n {m.sum():3d} | E/A median {np.median(r):.3f} IQR [{np.percentile(r, 25):.3f}, {np.percentile(r, 75):.3f}]"
            f" | ratio of means {e[m].mean() / a[m].mean():.3f} | corr log level {np.corrcoef(la, le)[0, 1]:.3f}"
            f" | corr of smoothed minute changes {np.corrcoef(da[ok], de[ok])[0, 1]:.3f}")

    # Friday vs Saturday
    say("\n## 3. Friday vs Saturday level (same clock minutes, both finite): ratio of means Fri / Sat")
    for f, s_ in (("2026-09-11", "2026-09-12"), ("2026-09-18", "2026-09-19"), ("2026-09-04", "2026-09-05")):
        row = []
        for u in ev.UNITS:
            a, b = D[f][:, ev.UI[u]], D[s_][:, ev.UI[u]]
            m = np.isfinite(a) & np.isfinite(b)
            row.append(f"{u[-1]} {a[m].mean() / b[m].mean():.2f}({m.sum()})" if m.sum() >= 15 and b[m].mean() > 0 else f"{u[-1]} -")
        say(f"  {f} / {s_}: " + "  ".join(row))

    # prayer windows
    say("\n## 4. Prayer windows (tau = minutes after our adhan; s = 5-min smoothed counts)")
    rows = []
    prof = {}
    for d in days:
        P = ev.prayer_times(d)
        fri = wd[d].startswith("Fri")
        for p in PRAYERS:
            a = int(round(P[p]))
            idx = a + TAU
            if idx.min() < 0 or idx.max() > 1439:
                continue
            for u in ev.UNITS:
                x = D[d][idx, ev.UI[u]]
                if np.isfinite(x).sum() < 30:
                    continue
                o, s = window_stats(x, p, fri)
                cls = "jumuah" if (p == "dhuhr" and fri) else p
                rows.append(dict(cam=u[-1], day=d, wd=wd[d][:3], prayer=cls, n=int(np.isfinite(x).sum()), **o))
                prof[(u, d, cls)] = (x, s)
    W = pd.DataFrame(rows)
    cols = ["cam", "day", "prayer", "n", "base", "t_rise", "pre_pk", "t_pre", "plat", "ex_pk", "t_exr", "t_ex", "t_dec",
            "exit_in", "area_ratio"]
    for u in ev.UNITS:
        g = W[W.cam == u[-1]]
        if not len(g):
            continue
        say(f"\n### cam_{u[-1]}")
        say(g[cols].round(2).to_string(index=False))
    say("\n## 5. Summary per camera (median over the prayer windows where defined; Maghrib/Isha/Asr/Dhuhr/Jumu'ah, Fajr excluded)")
    S = W[W.prayer != "fajr"].groupby("cam")[["t_rise", "t_pre", "t_exr", "t_ex", "t_dec", "exit_in", "area_ratio"]].median()
    S["n_windows"] = W[W.prayer != "fajr"].groupby("cam").size()
    say(S.round(2).to_string())
    say("\nPer prayer class, median exit half-rise t_exr / exit peak t_ex (minutes after adhan) per camera:")
    T2 = W.groupby(["prayer", "cam"]).agg(t_exr=("t_exr", "median"), t_ex=("t_ex", "median"),
                                          exit_in=("exit_in", "median")).unstack("cam")
    say(T2.round(1).to_string())

    # noise
    say("\n## 6. Noise per camera and day: rel = median |x - s| / s ; dlog = sd of minute log changes ; ac1 = lag-1 "
        "autocorrelation of x - s")
    nz = []
    for d in days:
        for u in ev.UNITS:
            x = D[d][:, ev.UI[u]]
            if np.isfinite(x).sum() < 30:
                continue
            rel, dl, ac = noise_stats(x)
            nz.append(dict(cam=u[-1], day=d, rel=rel, dlog=dl, ac1=ac))
    N = pd.DataFrame(nz)
    say(N.pivot(index="cam", columns="day", values="rel").round(3).to_string())
    say("dlog:")
    say(N.pivot(index="cam", columns="day", values="dlog").round(3).to_string())
    say("ac1:")
    say(N.pivot(index="cam", columns="day", values="ac1").round(2).to_string())

    # I-M recording pattern
    say("\n## 7. Cameras I-M: when are they recorded (test days only; never on train days)")
    for d in ("2026-09-18", "2026-09-19"):
        R = released[ev.LAYOUTS["Fri" if d.endswith("18") else "Sat"]]
        blocks = ev.released_blocks(R)
        for u in ["cam_I", "cam_J", "cam_K", "cam_L", "cam_M"]:
            x = D[d][:, ev.UI[u]]
            per = []
            for b in blocks:
                nb = int(np.isfinite(x[b]).sum())
                per.append(f"{int(b[0]) // 60:02d}:{int(b[0]) % 60:02d}:{nb}")
            fin = np.flatnonzero(np.isfinite(x))
            say(f"  {d} {u}: {len(fin)} min, mean {np.nanmean(x):.1f}, first {fin.min() if len(fin) else '-'} last "
                f"{fin.max() if len(fin) else '-'} | per block (start:minutes) " + " ".join(per))
    say("  Correlation of I-M with A-H on the test days (log levels, common minutes):")
    for d in ("2026-09-18", "2026-09-19"):
        V = D[d]
        lv = pd.DataFrame(np.log(V[:, :13] + 1), columns=[u[-1] for u in ev.UNITS])
        c = lv.corr(min_periods=30).loc[list("IJKLM"), list("ABCDEFGH")]
        say(f"  {d}:\n" + c.round(2).to_string())

    # test-week blocks vs the same weekday of week 2 (prayer-warped minutes)
    say("\n## 8. Test-week released blocks vs the same weekday of week 2 (Sep 11 for Fri 18, Sep 12 for Sat 19), "
        "prayer-warped minutes: ratio of block means (test / train) and corr of the 3-min smoothed log shapes")
    say("   block = start clock; tau = block start relative to the nearest earlier adhan")
    br = []
    for d, src in (("2026-09-18", "2026-09-11"), ("2026-09-19", "2026-09-12")):
        R = released[ev.LAYOUTS["Fri" if d.endswith("18") else "Sat"]]
        t = np.arange(1440)
        wp = np.rint(ev.prayer_warp(d, src, t)).astype(int).clip(0, 1439)
        P = ev.prayer_times(d)
        for b in ev.released_blocks(R):
            b = np.asarray(b, int)
            pa = [(k, v) for k, v in P.items() if v <= b[0] + 1 and k != "fajr"]
            lab = f"{max(pa, key=lambda kv: kv[1])[0]}+{b[0] - max(v for _, v in pa):.0f}" if pa else "pre-dhuhr"
            for u in ev.UNITS[:8]:
                x = D[d][b, ev.UI[u]]
                y = D[src][wp[b], ev.UI[u]]
                m = np.isfinite(x) & np.isfinite(y)
                if m.sum() < 10:
                    continue
                sx = pd.Series(np.log(x + 1)).rolling(3, center=True, min_periods=1).mean().values[m]
                sy = pd.Series(np.log(y + 1)).rolling(3, center=True, min_periods=1).mean().values[m]
                br.append(dict(day=d, block=f"{b[0] // 60:02d}:{b[0] % 60:02d}", phase=lab, cam=u[-1],
                               ratio=x[m].mean() / max(y[m].mean(), 1e-6), corr=np.corrcoef(sx, sy)[0, 1]))
    BR = pd.DataFrame(br)
    for d, g in BR.groupby("day"):
        say(f"  {d} ratio test/train:")
        say(g.pivot_table(index=["block", "phase"], columns="cam", values="ratio").round(2).to_string())
        say(f"  {d} shape corr:")
        say(g.pivot_table(index=["block", "phase"], columns="cam", values="corr").round(2).to_string())
        q = g.groupby("cam").ratio
        say("  per camera: median ratio " + "  ".join(f"{c} {v:.2f}" for c, v in q.median().items())
            + " | IQR/median " + "  ".join(f"{c} {(q.quantile(.75)[c] - q.quantile(.25)[c]) / q.median()[c]:.2f}" for c in q.median().index))
    BR.to_pickle(os.path.join(OUTC, "fp_testblocks.pkl"))

    W.to_pickle(os.path.join(OUTC, "fingerprints.pkl"))
    pd.to_pickle(prof, os.path.join(OUTC, "fp_profiles.pkl"))
    open(os.path.join(FIG, "round39_fingerprints.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    figures(prof, days)


def figures(prof, days):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    classes = ["jumuah", "dhuhr", "asr", "maghrib", "isha"]
    dcol = {d: COLORS[i] for i, d in enumerate(days)}
    for u in ev.UNITS:
        fig, axs = plt.subplots(1, 5, figsize=(22, 4.2), sharey=False)
        any_ = False
        for ax, c in zip(axs, classes):
            for d in days:
                if (u, d, c) not in prof:
                    continue
                x, s = prof[(u, d, c)]
                ax.plot(TAU, x, color=dcol[d], lw=0.6, alpha=0.35)
                ax.plot(TAU, s, color=dcol[d], lw=2, label=d[5:])
                any_ = True
            ax.axvline(0, color="#52514e", lw=1, ls="--")
            ax.set_title(f"cam_{u[-1]} · {c}", fontsize=10)
            ax.set_xlabel("minutes after adhan")
            ax.grid(alpha=0.25)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            h, lab = ax.get_legend_handles_labels()
            if h:
                ax.legend(fontsize=8, frameon=False)
        axs[0].set_ylabel("people per minute (thin = raw, thick = 5-min mean)")
        fig.tight_layout()
        if any_:
            fig.savefig(os.path.join(FIG, f"round39_fp_cam_{u[-1]}.png"), dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
