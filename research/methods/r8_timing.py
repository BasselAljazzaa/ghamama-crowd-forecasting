"""
Round 8, Idea 2.1: measured timing of the exit wave after each prayer, per day, compared with
my adhan -> iqama table (hypotheses, not facts):

    prayer            adhan -> iqama     + prayer       expected end of prayer (from adhan)
    Fajr              20 min             7-10 min       +27 .. +30
    Dhuhr, Asr, Isha  15 min             7-10 min       +22 .. +25
    Maghrib           5-10 min           7-10 min       +12 .. +20
    Jumu'ah           2nd adhan ~10 min after the 1st; khutbah + prayer ~15 min   +25 (from the 1st adhan)

The counts are people passing the plaza about 500 m from the Haram, so the exit wave should reach
the cameras a few minutes after the end of the prayer (walking time), and keep rising while the
mosque empties.

Per day, prayer and camera (and the sum of the big cameras A, E, F, H that are observed that day),
on fully observed minutes, 3-minute centred means, window adhan - 30 .. adhan + 90:
  pre     mean level adhan - 10 .. adhan - 1
  dip     minimum in adhan + 0 .. + 30 (time, level / pre)
  peak    maximum in dip .. adhan + 75 (time, level / pre)
  start   first minute after the dip where the level has climbed 25% of the way from dip to peak
  half    the same at 50%
  decay   first minute after the peak where the level is back below half way
Test days (released rows only) blank the 30 minutes after each `now`, which mostly sit on the
adhan, so they are used only where the window is covered.

Output: reports/figures/round8_timing.txt (+ round8_timing.csv)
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
from methods.r8_facts import day_views  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round8_timing.txt")
_buf = io.StringIO()
CAMS = ("cam_A", "cam_E", "cam_F", "cam_H", "cam_C", "cam_B", "cam_D", "cam_G")
PRAYERS = ("fajr", "dhuhr", "asr", "maghrib", "isha")
BASEL_END = {"fajr": (27, 30), "dhuhr": (22, 25), "asr": (22, 25), "maghrib": (12, 20), "isha": (22, 25),
             "jumuah": (25, 25)}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def shape_numbers(y: np.ndarray, rel: np.ndarray):
    """y: level series on minutes rel (adhan-relative, consecutive); returns dict or None."""
    def at(lo, hi):
        m = (rel >= lo) & (rel <= hi)
        return rel[m], y[m]
    r0, y0 = at(-10, -1)
    if np.isfinite(y0).sum() < 6:
        return None
    pre = np.nanmean(y0)
    r1, y1 = at(0, 30)
    if np.isfinite(y1).sum() < 25:
        return None
    i = int(np.nanargmin(y1))
    t_dip, dip = r1[i], y1[i]
    r2, y2 = at(t_dip, 75)
    if np.isfinite(y2).sum() < 0.8 * len(y2):
        return None
    k = int(np.nanargmax(y2))
    t_pk, pk = r2[k], y2[k]
    out = dict(pre=pre, t_dip=t_dip, dip=dip / pre, t_peak=t_pk, peak=pk / pre)
    for name, frac in (("t_start", 0.25), ("t_half", 0.5)):
        thr = dip + frac * (pk - dip)
        m = (r2 <= t_pk) & (y2 >= thr)
        out[name] = r2[m][0] if m.any() else np.nan
    r3, y3 = at(t_pk, 90)
    thr = dip + 0.5 * (pk - dip)
    m = y3 < thr
    out["t_decay"] = r3[m][0] if m.any() else np.nan
    return out


def measure():
    V, W = day_views()
    full_days = {r.day for r in ev.load_data()[0].values()}
    rows = []
    for day, Vd in sorted(V.items()):
        P = ev.prayer_times(day)
        S = window_means(Vd, -1, 1)
        for p in PRAYERS:
            a = P[p]
            rel = np.arange(-30, 91)
            t = np.rint(a + rel).astype(int)
            if t[0] < 0 or t[-1] >= 1440:
                continue
            series = {c: S[t, ev.UI[c]] for c in CAMS}
            big = [c for c in ("cam_A", "cam_E", "cam_F", "cam_H") if np.isfinite(Vd[:, ev.UI[c]]).any()]
            tot = np.sum([S[t, ev.UI[c]] for c in big], axis=0) if big else None
            if tot is not None:
                series["big:" + "".join(c[-1] for c in big)] = tot
            ptype = "jumuah" if (p == "dhuhr" and W[day].startswith("Fri")) else p
            for c, y in series.items():
                res = shape_numbers(y, rel)
                if res:
                    rows.append(dict(day=day, weekday=W[day][:3], prayer=ptype, camera=c,
                                     full=day in full_days, **res))
    return pd.DataFrame(rows)


def report(R: pd.DataFrame):
    say("=== Exit-wave timing after each adhan (minutes from the computed adhan time) ===")
    say("my expected END of the prayer (adhan -> iqama + prayer): "
        + ", ".join(f"{k} +{a}..+{b}" for k, (a, b) in BASEL_END.items()))
    say("\n-- per day, the big-camera sum (A+E+F+H, or those observed that day); 3-min means")
    big = R[R.camera.str.startswith("big:")]
    cols = ["t_dip", "dip", "t_start", "t_half", "t_peak", "peak", "t_decay"]
    say(big[["day", "weekday", "prayer", "camera"] + cols].round(2).to_string(index=False))
    say("\n-- per prayer type: median over days of the big-camera sum [range over days]; "
        "camera spread = median over days of the inter-quartile range across cameras A,C,E,F,H")
    cams = R[R.camera.isin(["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"])]
    rows = []
    for pt in ("fajr", "jumuah", "dhuhr", "asr", "maghrib", "isha"):
        for wd in ("Fri", "Sat"):
            g = big[(big.prayer == pt) & (big.weekday == wd)]
            if not len(g):
                continue
            q = cams[(cams.prayer == pt) & (cams.weekday == wd)]
            sp = {c: float(q.groupby("day")[c].apply(lambda s: s.quantile(.75) - s.quantile(.25)).median())
                  for c in ("t_start", "t_peak")} if len(q) else {}
            r = dict(prayer=pt, weekday=wd, days=len(g))
            for c in ("t_dip", "t_start", "t_half", "t_peak", "t_decay"):
                r[c] = f"{g[c].median():.0f} [{g[c].min():.0f},{g[c].max():.0f}]"
            r["peak/pre"] = f"{g.peak.median():.2f}"
            r["cam IQR start/peak"] = f"{sp.get('t_start', np.nan):.0f}/{sp.get('t_peak', np.nan):.0f}"
            rows.append(r)
    T = pd.DataFrame(rows)
    say(T.to_string(index=False))
    say("\n-- comparison with the table: surge start (25%) minus my expected end of the prayer")
    for r in rows:
        lo, hi = BASEL_END[r["prayer"]]
        st = float(r["t_start"].split()[0])
        say(f"  {r['prayer']:8s} {r['weekday']}: measured start +{st:.0f}; expected end +{lo}..+{hi}; "
            f"lag {st - hi:+.0f} .. {st - lo:+.0f} min (walking time to the plaza would be ~5-8 min)")
    return T


if __name__ == "__main__":
    R = measure()
    R.to_csv(os.path.join(ev.ROOT, "reports", "figures", "round8_timing.csv"), index=False)
    report(R)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
