"""Round 46 section 5: F1 strength on the test days' own released rows. Pseudo-holes inside released blocks: now n and target
n + h (h 1..15) both inside the same block, target in the after phase (adhan + 10 .. + 60) of a prayer, cameras A/E/F.
pred = last(n) x exp(m x g(hb) x S3(n, h)), S3 from flow_f1 (rows <= n), last = released value at n; ratio = sum |pred - y| /
sum |last - y| (persistence = 1). m = 0, 1, 1.5, 2, 3."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import evaluation as ev
from methods import flow_f1 as F1M
full, rel, h = ev.load_data()
L = []
say = lambda s="": (print(s), L.append(s))
say("\n## Section 5: F1 strength on the test days' released rows (pseudo-holes inside released blocks; ratio vs persistence)")
for rec in ("20260918_1100", "20260919_1100"):
    R = rel[rec]; V = R.values; day = R.day
    P = ev.prayer_times(day)
    fin = np.isfinite(V[:, [ev.UI[c] for c in F1M.UP]]).all(1)
    rows = []
    for n in np.flatnonzero(fin):
        Lm = F1M.logmean3(V, n)
        for hh in range(1, 16):
            t = n + hh
            if t >= 1440 or not fin[n:t + 1].all():
                break
            if F1M.phase_of(day, R.weekday, t) != "after":
                continue
            pr = [p for p in ("dhuhr", "asr", "maghrib", "isha") if P[p] + 10 <= t <= P[p] + (75 if (p == "dhuhr" and day == "2026-09-18") else 60)]
            if not pr:
                continue
            s3 = F1M.dU(Lm, n + min(0, hh - 3), n - 3)
            s3 = 0.0 if not np.isfinite(s3) else s3
            g = F1M.F1_GAINS[("cam_A", "after", F1M.hb_of(hh))]
            for u in F1M.UP:
                rows.append((pr[0], hh, V[n, ev.UI[u]], V[t, ev.UI[u]], g * s3))
    d = pd.DataFrame(rows, columns=["prayer", "h", "last", "y", "m1"])
    for p, q in d.groupby("prayer"):
        den = np.abs(q["last"] - q.y).sum()
        r = {m: np.abs(q["last"] * np.exp(m * q.m1) - q.y).sum() / den for m in (1.0, 1.5, 2.0, 3.0)}
        say(f"  {day} {p:8s} (rows {len(q):4d}): " + ", ".join(f"x{m:g} {v:.3f}" for m, v in r.items()) + f"; best x{min(r, key=r.get):g}")
with open(os.path.join("reports", "figures", "round46_f1sat.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
