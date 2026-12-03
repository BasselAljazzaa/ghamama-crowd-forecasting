"""
Round 9, idea 3 (facts, no candidate scored): do some cameras lead others around prayer exits?

Two measurements on the fully observed training days (train.csv; no test row is read):
  L1  lagged cross-correlation of 1-minute changes of log(3-minute centred mean) between camera x
      and camera y, for lags -10..+10 minutes (positive lag = x moves FIRST), inside the exit windows
      (expected prayer end -10 .. +45 min) and outside them. Pooled over days; per day type.
  L2  wave-onset time per camera and prayer exit: the first minute after the expected prayer end - 10
      where the camera's 3-minute mean passes 25% of its rise from the dip (min over end-10..end+10)
      to the peak (max over end..end+40). Lead of x over y = onset_y - onset_x, per exit.
A lead of k >= 3 minutes, consistent across exits, would let x's values up to `now` predict y's
next k minutes. Leads of 0-1 minute carry almost nothing for a 1-15 minute forecast.

Output: reports/figures/round9_leadlag.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_forecast as R8F  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round9_leadlag.txt")
CAMS = [f"cam_{c}" for c in "ABCDEFGH"]
LAGS = range(-10, 11)
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def smooth(V, k=3):
    return pd.DataFrame(V).rolling(k, center=True, min_periods=k).mean().values


def exit_ends(day, fri):
    P = ev.prayer_times(day)
    out = {}
    for k in R8F.PRAYERS:
        e = R8F.EXP_END["jumuah" if (k == "dhuhr" and fri) else k]
        out["jumuah" if (k == "dhuhr" and fri) else k] = P[k] + e
    return out


def windows(day, fri, lo=-10, hi=45):
    m = np.zeros(1440, bool)
    for k, e in exit_ends(day, fri).items():
        a, b = int(round(e + lo)), int(round(e + hi))
        m[max(a, 0):min(b, 1439) + 1] = True
    return m


def xcorr_table(recs, inside: bool):
    """Pooled lagged correlation of d log(3-min mean) per (x, y, lag)."""
    pairs = {}
    for r in recs:
        S = np.log(np.clip(smooth(r.values), 0.5, None))
        D = np.diff(S, axis=0, prepend=np.nan)
        W = windows(r.day, r.weekday == "Fri")
        sel = W if inside else ~W
        for x in CAMS:
            for y in CAMS:
                if x >= y:
                    continue
                dx, dy = D[:, ev.UI[x]], D[:, ev.UI[y]]
                for L in LAGS:
                    # corr(dx(t - L), dy(t)): L > 0 means x moves first
                    a = np.roll(dx, L)
                    if L > 0:
                        a[:L] = np.nan
                    elif L < 0:
                        a[L:] = np.nan
                    ok = sel & np.isfinite(a) & np.isfinite(dy)
                    if ok.sum() < 30:
                        continue
                    pairs.setdefault((x, y, L), []).append((a[ok], dy[ok]))
    rows = []
    for (x, y, L), lst in pairs.items():
        a = np.concatenate([p[0] for p in lst])
        b = np.concatenate([p[1] for p in lst])
        rows.append(dict(x=x, y=y, lag=L, n=len(a), r=float(np.corrcoef(a, b)[0, 1])))
    return pd.DataFrame(rows)


def onsets(recs):
    rows = []
    for r in recs:
        S = smooth(r.values)
        for k, e in exit_ends(r.day, r.weekday == "Fri").items():
            e = int(round(e))
            for c in CAMS:
                s = S[:, ev.UI[c]]
                if e - 10 < 0 or e + 41 > 1439:
                    continue
                pre, post = s[e - 10:e + 11], s[e:e + 41]
                if np.isfinite(pre).sum() < 15 or np.isfinite(post).sum() < 35:
                    continue
                dip, peak = np.nanmin(pre), np.nanmax(post)
                if not peak > dip * 1.15:            # no clear wave on this camera
                    continue
                thr = dip + 0.25 * (peak - dip)
                seg = s[e - 10:e + 41]
                tmin = int(np.nanargmin(pre))           # start the search at the dip
                idx = np.flatnonzero(np.nan_to_num(seg[tmin:], nan=-1) >= thr)
                if len(idx):
                    rows.append(dict(day=r.day, wd=r.weekday, prayer=k, cam=c, onset=int(tmin + idx[0] - 10),
                                     rise=float(peak / max(dip, 0.5))))
    return pd.DataFrame(rows)


def main():
    full, _, _ = ev.load_data()
    recs = list(full.values())
    say("# Round 9 lead-lag facts (training days only; descriptive)")
    for inside in (True, False):
        T = xcorr_table(recs, inside)
        say(f"\n=== L1 lagged correlation of 1-minute log changes, {'INSIDE exit windows (end-10..end+45)' if inside else 'OUTSIDE exit windows'} ===")
        say("pair       r(lag 0)  best lag  r(best)   r(+3)  r(+5)  r(-3)  r(-5)   [positive lag: first camera moves first]")
        for (x, y), g in T.groupby(["x", "y"]):
            g = g.set_index("lag").r
            b = int(g.idxmax())
            say(f"{x[-1]}-{y[-1]}        {g.get(0, np.nan):6.3f}   {b:+3d}     {g[b]:6.3f}   {g.get(3, np.nan):6.3f} {g.get(5, np.nan):6.3f} "
                f"{g.get(-3, np.nan):6.3f} {g.get(-5, np.nan):6.3f}")
        if inside:
            Tin = T
    O = onsets(recs)
    say("\n=== L2 wave onset (minutes from the expected prayer end) per camera and exit ===")
    piv = O.pivot_table(index=["day", "prayer"], columns="cam", values="onset")
    say(piv.to_string())
    say("\nmedian onset per camera:  " + "  ".join(f"{c[-1]} {piv[c].median():+.1f}" for c in piv.columns))
    say("lead over the A/E/F median onset, per exit (positive = earlier than A/E/F):")
    big = piv[[c for c in ("cam_A", "cam_E", "cam_F") if c in piv]].median(1)
    lead = (-(piv.sub(big, axis=0)))
    say(lead.round(1).to_string())
    say("\nmedian lead / IQR per camera: " + "  ".join(
        f"{c[-1]} {lead[c].median():+.1f} [{lead[c].quantile(.25):+.1f},{lead[c].quantile(.75):+.1f}] n={lead[c].notna().sum()}"
        for c in lead.columns))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
    return Tin, O


if __name__ == "__main__":
    main()
