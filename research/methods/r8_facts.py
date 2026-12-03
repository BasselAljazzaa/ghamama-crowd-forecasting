"""
Round 8: descriptive facts written down BEFORE any candidate was scored (no method is scored here).

  F1  Layout overlap: on the real test, is cam_D released on Friday Sep 18 in the minutes where
      Saturday Sep 19 has its cam_D hidden-future holes (Idea 3), and in the minutes of its hidden
      holes (Idea 1)?
  F2  Idea 1's premise: is the level relation between a small camera (B, D, G) and the big
      cameras (A, C, E, F, H) more stable between the two days of the SAME week (Fri <-> Sat) than
      between the same weekday one week apart? Also for the pairs of big cameras, which are visible
      on every day including the test week.
  F3  Saturday evening early-arrival check: per released block, growth Sep 19 vs Sep 12 of the
      cameras visible on both days.

Relations are computed on released (or fully observed) minutes only, 5-minute centred means,
prayer-aligned matching (ev.prayer_warp). Friday minutes inside the Jumu'ah window
(Dhuhr - 45 .. Dhuhr + 75) are excluded from F2, because Saturday has no Jumu'ah.

Output: reports/figures/round8_facts.txt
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

OUT = os.path.join(ev.ROOT, "reports", "figures", "round8_facts.txt")
_buf = io.StringIO()
SMALL = ("cam_B", "cam_D", "cam_G")
BIG = ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")
JUMUAH = (-45, 75)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def day_views():
    """day -> 1440 x 13 grid of every value we may read for that day (train: full; test: released)."""
    full, rel, _ = ev.load_data()
    out = {}
    for r in list(full.values()) + list(rel.values()):
        V = out.get(r.day)
        out[r.day] = r.values.copy() if V is None else np.where(np.isfinite(V), V, r.values)
    return out, {r.day: r.weekday for r in list(full.values()) + list(rel.values())}


def jumuah_mask(day, weekday):
    t = np.arange(1440)
    if not weekday.startswith("Fri"):
        return np.zeros(1440, bool)
    d = ev.prayer_times(day)["dhuhr"]
    return (t >= d + JUMUAH[0]) & (t <= d + JUMUAH[1])


# ---------------------------------------------------------------------------------------
def f1_overlap():
    say("=== F1. Real test: is cam_D released on Fri Sep 18 where Saturday needs it? ===")
    _, rel, holes = ev.load_data()
    Vf = rel[ev.LAYOUTS["Fri"]].values
    D = ev.UI["cam_D"]
    sat = holes[(holes.recording == ev.LAYOUTS["Sat"]) & (holes.unit == "cam_D")]
    for kind in ("hidden", "hidden-future"):
        g = sat[sat.kind == kind]
        t_sat = g.minute_of_day.values.astype(int)
        t_fri = np.rint(ev.prayer_warp("2026-09-19", "2026-09-18", t_sat)).astype(int)
        exact = np.isfinite(Vf[t_fri, D])
        near = np.array([np.isfinite(Vf[max(0, t - 5):t + 6, D]).any() for t in t_fri])
        say(f"  Sat cam_D {kind:13s}: {len(g)} holes; Fri D released at the prayer-aligned minute: "
            f"{exact.mean():.0%}; within +-5 min: {near.mean():.0%}")
    fri_now = sorted(holes[holes.recording == ev.LAYOUTS["Fri"]].now_minute_of_day.dropna().unique().astype(int))
    sat_now = sorted(holes[holes.recording == ev.LAYOUTS["Sat"]].now_minute_of_day.dropna().unique().astype(int))
    say("  nows Fri:", fri_now)
    say("  nows Sat:", sat_now)
    say("  (both days blank every camera for 30 minutes after each `now`; the two lists differ by 0-12 min)")
    # the same for the Friday B, G hidden-future holes vs Saturday released
    Vs = rel[ev.LAYOUTS["Sat"]].values
    fri = holes[(holes.recording == ev.LAYOUTS["Fri"])]
    for u in ("cam_B", "cam_G"):
        for kind in ("hidden", "hidden-future"):
            g = fri[(fri.unit == u) & (fri.kind == kind)]
            t_s = np.rint(ev.prayer_warp("2026-09-18", "2026-09-19", g.minute_of_day.values.astype(int))).astype(int)
            say(f"  Fri {u} {kind:13s}: {len(g)} holes; Sat {u} released at the aligned minute: "
                f"{np.isfinite(Vs[t_s, ev.UI[u]]).mean():.0%}")


# ---------------------------------------------------------------------------------------
def relation_change(V1, d1, w1, V2, d2, w2, u, x, min_n=30):
    """Median over matched prayer-aligned minutes of log(u/x) on day 2 minus log(u/x) on day 1
    (5-minute centred means, released minutes only, Friday Jumu'ah window excluded); (delta, n)."""
    S1, S2 = window_means(V1, -2, 2), window_means(V2, -2, 2)
    t2 = np.arange(1440)
    t1 = np.rint(ev.prayer_warp(d2, d1, t2)).astype(int)
    ok1 = (t1 >= 0) & (t1 < 1440)
    t2, t1 = t2[ok1], t1[ok1]
    a2 = np.log(S2[t2, ev.UI[u]]) - np.log(S2[t2, ev.UI[x]])
    a1 = np.log(S1[t1, ev.UI[u]]) - np.log(S1[t1, ev.UI[x]])
    # require the raw values themselves released at the matched minutes (not only window means)
    raw = (np.isfinite(V2[t2, ev.UI[u]]) & np.isfinite(V2[t2, ev.UI[x]])
           & np.isfinite(V1[t1, ev.UI[u]]) & np.isfinite(V1[t1, ev.UI[x]]))
    ok = raw & np.isfinite(a1) & np.isfinite(a2) & ~jumuah_mask(d2, w2)[t2] & ~jumuah_mask(d1, w1)[t1]
    if ok.sum() < min_n:
        return np.nan, int(ok.sum())
    return float(np.median(a2[ok] - a1[ok])), int(ok.sum())


PAIRS = {
    "within week (Fri<->Sat)": [("2026-09-04", "2026-09-05"), ("2026-09-11", "2026-09-12"), ("2026-09-18", "2026-09-19")],
    "across weeks (same weekday)": [("2026-09-04", "2026-09-11"), ("2026-09-05", "2026-09-12"),
                                    ("2026-09-11", "2026-09-18"), ("2026-09-12", "2026-09-19")],
}


def f2_stability():
    say("\n=== F2. Change of log(u / x) between two days (median over matched minutes; x 100 = %) ===")
    V, W = day_views()
    rows = []
    for cat, pairs in PAIRS.items():
        for d1, d2 in pairs:
            for u in SMALL + BIG:
                for x in BIG:
                    if x == u or (u in BIG and BIG.index(x) < BIG.index(u)):
                        continue
                    delta, n = relation_change(V[d1], d1, W[d1], V[d2], d2, W[d2], u, x)
                    rows.append(dict(cat=cat, pair=f"{d1[5:]}->{d2[5:]}", u=u, x=x, delta=delta, n=n))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(ev.ROOT, "reports", "figures", "round8_relations.csv"), index=False)
    for grp, us in (("small cameras (B, D, G) vs big", SMALL), ("big camera pairs", BIG)):
        say(f"\n-- {grp}: |change| in % (RMS over x), per day pair; n = matched minutes (median)")
        g = R[R.u.isin(us) & np.isfinite(R.delta)]
        for (cat, pair), q in g.groupby(["cat", "pair"], sort=False):
            per_u = q.groupby("u").delta.apply(lambda d: 100 * np.sqrt(np.mean(d ** 2)))
            say(f"  {cat:28s} {pair}: RMS {100 * np.sqrt(np.mean(q.delta ** 2)):5.1f}  "
                + "  ".join(f"{k[-1]}:{v:5.1f}" for k, v in per_u.items()) + f"   (n~{int(q.n.median())})")
        for cat in PAIRS:
            q = g[g.cat == cat]
            say(f"  => {cat:28s} RMS over all pairs: {100 * np.sqrt(np.mean(q.delta ** 2)):5.1f}  ({len(q)} relations)")
    say("\n-- cam_D in detail (signed change of log(D/x) in %, x = A C E F H)")
    g = R[(R.u == "cam_D")]
    for (cat, pair), q in g.groupby(["cat", "pair"], sort=False):
        say(f"  {cat:28s} {pair}: " + "  ".join(f"{x[-1]}:{100 * d:+6.1f}({n})" for x, d, n in zip(q.x, q.delta, q.n)))
    for u in ("cam_B", "cam_G"):
        say(f"-- {u} (signed, %)")
        g = R[(R.u == u)]
        for (cat, pair), q in g.groupby(["cat", "pair"], sort=False):
            say(f"  {cat:28s} {pair}: " + "  ".join(f"{x[-1]}:{100 * d:+6.1f}({n})" for x, d, n in zip(q.x, q.delta, q.n)))
    return R


# ---------------------------------------------------------------------------------------
def f3_evening():
    say("\n=== F3. Growth Sep 19 vs Sep 12 per released block (median log ratio, 5-min means, %) ===")
    V, W = day_views()
    rel = ev.load_data()[1][ev.LAYOUTS["Sat"]]
    blocks = ev.released_blocks(rel)
    S2, S1 = window_means(V["2026-09-19"], -2, 2), window_means(V["2026-09-12"], -2, 2)
    cams = ("cam_A", "cam_B", "cam_C", "cam_E", "cam_F", "cam_G", "cam_H")
    say("  block          " + " ".join(f"{c[-1]:>6s}" for c in cams) + "   median(A,C,E,F,H)")
    for b in blocks:
        t2 = b
        t1 = np.rint(ev.prayer_warp("2026-09-19", "2026-09-12", t2)).astype(int)
        vals = []
        for c in cams:
            j = ev.UI[c]
            ok = np.isfinite(V["2026-09-19"][t2, j]) & np.isfinite(S1[t1, j])
            vals.append(100 * np.median(np.log(S2[t2[ok], j] / S1[t1[ok], j])) if ok.sum() >= 5 else np.nan)
        big = np.nanmedian([v for c, v in zip(cams, vals) if c in BIG])
        lab = f"{b[0] // 60:02d}:{b[0] % 60:02d}-{b[-1] // 60:02d}:{b[-1] % 60:02d}"
        say(f"  {lab:14s} " + " ".join(f"{v:+6.1f}" if np.isfinite(v) else "   nan" for v in vals) + f"   {big:+6.1f}")


if __name__ == "__main__":
    f1_overlap()
    f2_stability()
    f3_evening()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
    print("wrote", OUT)
