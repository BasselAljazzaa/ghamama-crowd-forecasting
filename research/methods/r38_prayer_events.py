"""
Round 38, task 1: prayer events. For every recording (train full days and the released test views), every prayer and every
camera A-H: the exit event measured with ONE detector (same code everywhere):
  s = 5-minute centred mean (NaN-aware); search window adhan + 5 ... adhan + 70 (Jumu'ah: + 85)
  peak   = argmax of s in the window;  trough = argmin of s between the adhan and the peak (the plateau / entry stop)
  onset  = first minute after the trough where s >= trough + 20% of (peak - trough)
  end    = first minute after the peak where s <= trough + 30% of the rise (within 60 min);  half = ... 50% (decay time)
  size   = log(peak / trough)
  observed = >= 80% of the minutes adhan .. adhan + 60 released (test views: events in a blank are "not observed")
Timing model (leaders A/E/F, median per (day, prayer)): onset delay = prayer term + imam term + weekday term (+ khutbah
term for Jumu'ah), fitted on the OTHER days (leave-one-day-out) and on the other week (leave-one-week-out); baselines:
fixed offset per prayer (mean of the other days) and "same prayer, previous same weekday".
    python methods/r38_prayer_events.py  -> cache/r38/prayer_events.pkl, reports/figures/round38_prayer_events.txt (+ .png)
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r38", "prayer_events.pkl")
FIG = os.path.join(ev.ROOT, "reports", "figures", "round38_prayer_events.txt")
PRAY = ("fajr", "dhuhr", "asr", "maghrib", "isha")
WEEK = {"2026-09-04": 1, "2026-09-05": 1, "2026-09-11": 2, "2026-09-12": 2, "2026-09-18": 3, "2026-09-19": 3}
IMAM = {1: dict(dhuhr="Al-Buaijan", asr="Barhaji", maghrib="Al-Thubaiti", isha="Al-Hudhaifi"),
        2: dict(dhuhr="Al-Mughamsi", asr="Barhaji", maghrib="Al-Qasim", isha="Al-Qarafi"),
        3: dict(dhuhr="Al-Buaijan", asr="Al-Hudhaifi", maghrib="Hussain Al-Sheikh", isha="Al-Thubaiti")}
KHUTBAH = {"2026-09-04": 12.2, "2026-09-11": 10.2, "2026-09-18": 19.9}       # video lengths (durations_from_basel.md)
KHUTBAH_PRIOR = {"2026-09-04": 12.6, "2026-09-11": 12.2, "2026-09-18": 16.1}  # known before the day: earlier khutbahs
LEADERS = ("cam_A", "cam_E", "cam_F")


def smooth(x):
    return pd.Series(x).rolling(5, center=True, min_periods=3).mean().values


def detect(x, adhan, jum=False):
    s = smooth(x)
    a = int(round(adhan))
    lo, hi = a + 5, a + (85 if jum else 70)
    if hi >= 1440 or np.isfinite(x[a:a + 61]).mean() < 0.8:
        return None
    w = s[lo:hi + 1]
    if np.isfinite(w).sum() < 20:
        return None
    pk = lo + int(np.nanargmax(w))
    pre = s[a:pk + 1]
    if not np.isfinite(pre).any():
        return None
    tr = a + int(np.nanargmin(pre))
    T, Pk = s[tr], s[pk]
    if not (np.isfinite(T) and np.isfinite(Pk)) or Pk <= T * 1.05:
        return None
    rise = Pk - T
    on = next((t for t in range(tr, pk + 1) if np.isfinite(s[t]) and s[t] >= T + 0.2 * rise), pk)
    end = next((t for t in range(pk, min(pk + 60, 1439)) if np.isfinite(s[t]) and s[t] <= T + 0.3 * rise), np.nan)
    half = next((t for t in range(pk, min(pk + 60, 1439)) if np.isfinite(s[t]) and s[t] <= T + 0.5 * rise), np.nan)
    return dict(plateau=tr - adhan, onset=on - adhan, peak=pk - adhan, end=(end - adhan) if np.isfinite(end) else np.nan,
                decay=(half - pk) if np.isfinite(half) else np.nan, size=float(np.log(Pk / T)), pre=float(T))


def events():
    full, rel, _ = ev.load_data()
    rows = []
    for name, r in list(full.items()) + list(rel.items()):
        P = ev.prayer_times(r.day)
        for p in PRAY:
            jum = p == "dhuhr" and r.weekday == "Fri"
            for u in ev.SCORED_UNITS:
                x = r.values[:, ev.UI[u]]
                if np.isfinite(x).sum() < 30:
                    continue
                d = detect(x, P[p], jum)
                rows.append(dict(recording=name, day=r.day, weekday=r.weekday, week=WEEK[r.day], test=name in rel, prayer=p,
                                 cls="jumuah" if jum else p, unit=u, observed=d is not None, **(d or {})))
    return pd.DataFrame(rows)


def lead_table(E):
    q = E[E.observed & E.unit.isin(LEADERS)]
    g = q.groupby(["day", "weekday", "week", "test", "cls"]).agg(onset=("onset", "median"), peak=("peak", "median"),
                                                                 end=("end", "median"), size=("size", "median"),
                                                                 n=("unit", "size")).reset_index()
    g["imam"] = [IMAM[w].get("dhuhr" if c == "jumuah" else c, "") if c != "fajr" else "" for w, c in zip(g.week, g.cls)]
    g.loc[g.cls == "jumuah", "imam"] = "khatib"
    return g


def predict_onset(G, day, cls, use_khutbah=True, mode="lodo"):
    """predicted leaders' onset delay for (day, cls) from OTHER days (lodo) or the other weeks (lowo); only data known
    before the day enters for the khutbah (earlier khutbahs)."""
    other = G[(G.day != day)] if mode == "lodo" else G[G.week != WEEK[day]]
    o = other[other.cls == cls]
    if not len(o):
        return np.nan
    base = float(o.onset.mean())
    if cls == "jumuah" and use_khutbah and day in KHUTBAH_PRIOR:
        kh = np.array([KHUTBAH[d] for d in o.day if d in KHUTBAH])
        if len(kh):
            base += (KHUTBAH_PRIOR[day] - kh.mean())            # slope 1: the khutbah delays the exit minute for minute
    imam = IMAM[WEEK[day]].get(cls, None)
    same = other[(other.imam == imam) & (other.cls == cls)] if imam else other.iloc[0:0]
    if len(same):                                              # same imam, same prayer, another day: shrink half-way
        base = 0.5 * base + 0.5 * float(same.onset.mean())
    return base


def main():
    E = events()
    G = lead_table(E)
    L = ["# Round 38 task 1: prayer events (one detector everywhere; minutes after our adhan; leaders A/E/F median)"]
    obs = E.groupby(["day", "test"])["observed"].mean()
    L.append("share of (prayer, camera) events observed: " + "  ".join(f"{d}{'*' if t else ''} {v:.0%}" for (d, t), v in obs.items())
             + "   (* = test day, events in a blank not observed)")
    L.append("\n## 1a. leaders' events per day and prayer: onset / peak / end (min after adhan), size (log), cameras")
    L.append(G.round(2).to_string(index=False))
    L.append("\n## 1b. onset prediction error (minutes), leave-one-day-out (LODO) and leave-one-week-out (LOWO)")
    rows = []
    for r in G.itertuples():
        if r.cls == "fajr":
            continue
        fixed = G[(G.day != r.day) & (G.cls == r.cls)].onset.mean()
        prev = G[(G.cls == r.cls) & (G.weekday == r.weekday) & (G.day < r.day)].sort_values("day")
        prevv = prev.onset.iloc[-1] if len(prev) else np.nan
        rows.append(dict(day=r.day, cls=r.cls, truth=r.onset, fixed=fixed, prev=prevv,
                         model=predict_onset(G, r.day, r.cls), model_lowo=predict_onset(G, r.day, r.cls, mode="lowo")))
    R = pd.DataFrame(rows)
    for c in ("fixed", "prev", "model", "model_lowo"):
        R["e_" + c] = R[c] - R.truth
    L.append(R.round(1).to_string(index=False))
    summ = R.groupby("cls")[["e_fixed", "e_prev", "e_model", "e_model_lowo"]].agg(lambda s: np.nanmean(np.abs(s)))
    L.append("\nMAE (minutes) per prayer:\n" + summ.round(2).to_string())
    L.append(f"overall MAE: fixed {np.nanmean(np.abs(R.e_fixed)):.2f}, previous same weekday {np.nanmean(np.abs(R.e_prev)):.2f}, "
             f"model LODO {np.nanmean(np.abs(R.e_model)):.2f}, model LOWO {np.nanmean(np.abs(R.e_model_lowo)):.2f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.to_pickle(dict(events=E, leaders=G, onset_eval=R), OUT)
    # plots: leaders around each prayer for a few days, with the detected onset / peak / end
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        full, rel, _ = ev.load_data()
        recs = {**{n: r for n, r in full.items() if r.day in ("2026-09-11", "2026-09-12")}, **rel}
        fig, axes = plt.subplots(len(recs), 4, figsize=(16, 3 * len(recs)), squeeze=False)
        for i, (n, r) in enumerate(recs.items()):
            P = ev.prayer_times(r.day)
            for k, p in enumerate(("dhuhr", "asr", "maghrib", "isha")):
                ax = axes[i][k]
                a = int(round(P[p]))
                tt = np.arange(a - 20, min(a + 80, 1439))
                for u in LEADERS:
                    ax.plot(tt - P[p], smooth(r.values[:, ev.UI[u]])[tt], lw=1)
                row = G[(G.day == r.day) & (G.cls == ("jumuah" if p == "dhuhr" and r.weekday == "Fri" else p))]
                for c, col in (("onset", "g"), ("peak", "r"), ("end", "k")):
                    if len(row) and np.isfinite(row[c].iloc[0]):
                        ax.axvline(row[c].iloc[0], color=col, ls="--", lw=1)
                ax.set_title(f"{r.day} {p}", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG.replace(".txt", ".png"), dpi=70)
        L.append(f"\nplot: {os.path.basename(FIG.replace('.txt', '.png'))} (green onset, red peak, black end; leaders smoothed)")
    except Exception as e:  # plotting is a convenience only
        L.append(f"(plot skipped: {e})")
    txt = "\n".join(L)
    print(txt)
    open(FIG, "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
