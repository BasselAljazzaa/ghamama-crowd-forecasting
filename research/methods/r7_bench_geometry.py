"""
Round 7, facts F1-F3 (no truth is used anywhere in this script):

F1  Where `now` sits relative to the last adhan, for the forecast holes of the real test, of the
    transplanted bench (both_weeks_jit) and of the test-week bench; and how much history the
    forecaster has in its own block before `now`.
F2  How much of the forecast reference sits in each real window (sum of the reference, people x
    minutes), and how far the round 3-4 forecast files moved away from v2 in each window.
F3  The evening timing on the test days: for each evening released block, the shift (minutes)
    of last week's prayer-aligned curve that best matches the block's shape (core cameras
    A, C, E, F, H, 5-minute smoothing, level removed). Released rows only.

Writes reports/figures/round7_geometry.txt.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round7_geometry.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def after_adhan(day, now):
    p = ev.prayer_times(day)
    after = {k: now - p[k] for k in ev.DAY_PRAYERS if now - p[k] >= 0}
    return min(after.items(), key=lambda x: x[1]) if after else ("before dhuhr", np.nan)


def phase_shares(h, label):
    f = h[h.kind == "forecast"]
    m = np.array([after_adhan(d, n)[1] for d, n in zip(f.day, f.now_minute_of_day)])
    bins = pd.cut(pd.Series(m).fillna(-1), [-2, 0, 15, 30, 45, 60, 90, 400], right=True)
    sh = bins.value_counts(normalize=True).sort_index()
    say(f"{label:28s} n={len(f):5d}  " + "  ".join(f"{str(k)}: {v:.2f}" for k, v in sh.items()))


def block_history(view, now):
    n, t = 0, now
    while t >= 0 and np.isfinite(view.values[t]).any():
        n, t = n + 1, t - 1
    return n


def main():
    full, rel, holes = ev.load_data()
    say("F1. Forecast holes by minutes from the last adhan at `now` (bins in minutes; (-2, 0] = before Dhuhr)")
    for lay, r in ev.LAYOUTS.items():
        phase_shares(holes[(holes.recording == r) & holes.unit.isin(ev.SCORED_UNITS)], f"real test {lay}")
    for design in ("both_weeks_jit", "testweek"):
        for lay in ("Fri", "Sat"):
            hs = pd.concat([t.holes for f in ev.build_folds(design) for t in f.targets if t.layout == lay])
            phase_shares(hs, f"{design} {lay}")
    say("\nHistory in the own released block before `now` (minutes):")
    for lay, r in ev.LAYOUTS.items():
        nows = holes[(holes.recording == r) & (holes.kind == "forecast")].now_minute_of_day.unique()
        say(f"  real {lay}: {sorted(block_history(rel[r], int(n)) for n in nows)}")
    for f in ev.build_folds("testweek"):
        for t in f.targets:
            nows = t.holes[t.holes.kind == "forecast"].now_minute_of_day.unique()
            if len(nows):
                say(f"  {t.view.name}: {sorted(block_history(t.view, int(n)) for n in nows)}")

    say("\nF2. Real forecast windows: sum of the reference (people x minutes, cameras A-H) and how far")
    say("    the uploaded forecast variants moved from v2 (sum of prediction differences)")
    files = {"v2": "submission_v2.csv", "prayer curve (board 1.20)": "probe_v2g_forecast_prayercurve.csv",
             "v1 forecast (board 1.00)": "probe_v2g_forecast_v1.csv"}
    P = {k: pd.read_csv(os.path.join(ev.ROOT, "submissions", v)).set_index("id").people for k, v in files.items()}
    h = holes[(holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)].copy()
    for k, s in P.items():
        h[k] = s.reindex(h.id).values
    for lay, r in ev.LAYOUTS.items():
        g = h[h.recording == r]
        rows = []
        for now, w in g.groupby("now_minute_of_day"):
            ph = after_adhan(rel[r].day, now)
            rows.append(dict(now=f"{int(now) // 60}:{int(now) % 60:02d}", phase=f"{ph[0]}+{ph[1]:.0f}",
                             reference=round(w.reference.sum()), v2_minus_ref=round((w["v2"] - w.reference).sum()),
                             curve_minus_v2=round((w["prayer curve (board 1.20)"] - w["v2"]).sum()),
                             v1_minus_v2=round((w["v1 forecast (board 1.00)"] - w["v2"]).sum())))
        say(f"-- {lay}\n" + pd.DataFrame(rows).to_string(index=False))

    say("\nF3. Evening timing: best shift of last week's prayer-aligned curve per released block")
    say("    (shift > 0: the crowd comes EARLIER than last week at the same prayer position)")
    core = [ev.UI[c] for c in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")]

    def sm(V):
        return pd.DataFrame(V).rolling(5, center=True, min_periods=3).mean().values

    for test, ref in ((rel["20260919_1100"], full["20260912_1100"]), (rel["20260918_1100"], full["20260911_1100"])):
        t = np.arange(1440)
        src = np.clip(np.rint(ev.prayer_warp(test.day, ref.day, t)).astype(int), 0, 1439)
        T, R = sm(test.values), sm(ref.values)
        isha = ev.prayer_times(test.day)["isha"]
        say(f"-- {test.day} vs {ref.day}")
        for b in ev.released_blocks(test):
            if b[0] < 1050:
                continue
            lt = np.log(T[b][:, core].sum(1))
            errs = []
            for L in range(-20, 21):
                with np.errstate(divide="ignore", invalid="ignore"):
                    d = lt - np.log(R[np.clip(src[b] + L, 0, 1439)][:, core].sum(1))
                if np.isfinite(d).sum() < 10:
                    continue
                errs.append((float(np.nanmean(np.abs(d - np.nanmedian(d)))), L))
            e0 = dict((L, e) for e, L in errs).get(0, np.nan)
            e, L = min(errs)
            say(f"   block {b[0] // 60}:{b[0] % 60:02d}-{b[-1] // 60}:{b[-1] % 60:02d} (Isha{b[0] - isha:+.0f}):"
                f" best shift {L:+d} min, shape error {e:.3f} (at 0: {e0:.3f})")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
