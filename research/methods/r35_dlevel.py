"""
Round 35: the D level of pick 1 (reports/round_35_designs.md). Uses round 24's Saturday model unchanged
(methods/r24_predict.simulate; levels in units of Sat 12's D; common random numbers).
  1. the belief about Sep 19's D level from all readings (weights stated below)
  2. grid of pick-1 levels L1 (hidden; hidden-future scaled the same way, as pick 2's factor is), pick 2 unchanged; and
     pick 2 at 1.09 / 1.10 with pick 1 unchanged
  3. the fixed rule: change pick 1 only if the expected best-of-two improves by >= 0.002 AND at no true level inside the
     belief's 90% range is the best-of-two worse by more than 0.002.
    python methods/r35_dlevel.py   -> reports/figures/round35_dlevel.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r24_predict as P  # noqa: E402

OUT = os.path.join(P.ROOT, "reports", "figures", "round35_dlevel.txt")
# (reading, level in Sat-12 units, its own sd, weight, source)
READINGS = [
    ("round 22 belief (growth readings of rounds 13-22)", 1.080, 0.075, 1.0, "round 22 report s.4; round 24 BELIEF"),
    ("round 25 weekday elasticity, with Sat 12's evening", 1.044, 0.050, 1.0, "round 25 report; round 28 task B (1.044)"),
    ("round 28: the same without Sat 12's storm evening", 1.076, 0.065, 0.5, "round 28 report s.3 (range 1.013-1.143); a variant of the line above"),
    ("round 27 TL, Fri 18 D hidden-future vs v2 (best >= x1.10)", 1.10, 0.06, 0.5, "round 27 check 8; Friday, HF kind, v2 units ~ Sat-12 units"),
    ("briefing 5.3 readings x1.036-1.13 of the safe level", 0.964 * (1.036 + 1.13) / 2, 0.045, 0.5, "older readings, overlap the round 22 belief"),
]


def belief():
    w = np.array([r[3] for r in READINGS])
    x = np.array([r[1] for r in READINGS])
    s = np.array([r[2] for r in READINGS])
    mu = float((w * x).sum() / w.sum())
    between = float(np.sqrt((w * (x - mu) ** 2).sum() / w.sum()))
    within = float((w * s).sum() / w.sum())
    sd = float(np.sqrt(between ** 2 + within ** 2 / 2))   # readings share data: within-error only half independent
    return mu, sd, between, within


def run(l1=0.964, l2=1.067, bel=None, n=P.N, seed=35):
    lv1 = (l1, P.PICK1[1] * l1 / P.PICK1[0])
    lv2 = (l2, P.PICK2[1] * l2 / P.PICK2[0])
    S = P.simulate(seed=seed, belief=bel, levels1=lv1, levels2=lv2, n=n)
    return S["best of two"]["score"]


def main():
    L = []
    say = P.say_to(L)
    mu, sd, btw, wth = belief()
    say("# Round 35: Sep 19's D level and pick 1's D level (round 24 model; levels in units of Sat 12's D)")
    say("\n## 1. Evidence (no board information: the public board has no Saturday row)")
    for name, x, s, w, src in READINGS:
        say(f"   {name:62s} {x:.3f} (sd {s:.3f})  weight {w:.1f}   [{src}]")
    lo, hi = mu - 1.645 * sd, mu + 1.645 * sd
    say(f"   -> belief: mean {mu:.3f}, sd {sd:.3f} (between readings {btw:.3f}, typical own error {wth:.3f}); 90% range {lo:.3f}-{hi:.3f}")
    say("      (round 24 used 1.080 +- 0.075)")
    bel = (mu, sd)
    base = run(bel=bel)
    say("\n## 2. Grid: pick 1's D level L1, pick 2 unchanged (1.067). Best-of-two under the belief above")
    say(f"   {'L1':>6s} {'E[best]':>9s} {'change':>8s} {'P<0.62':>7s} {'P<0.60':>7s} | worst change at a true level inside the 90% range (and where)")
    grid_true = np.linspace(lo, hi, 9)
    base_t = {t: run(bel=(t, 1e-6)).mean() for t in grid_true}
    rows = {}
    for l1 in (0.964, 1.00, 1.02, 1.035, 1.05, 1.067):
        s = run(l1=l1, bel=bel)
        dt = {t: run(l1=l1, bel=(t, 1e-6)).mean() - base_t[t] for t in grid_true}
        worst = max(dt, key=dt.get)
        rows[l1] = (s.mean() - base.mean(), dt[worst], worst)
        say(f"   {l1:6.3f} {s.mean():9.4f} {s.mean() - base.mean():+8.4f} {(s < 0.62).mean():7.1%} {(s < 0.60).mean():7.1%} | {dt[worst]:+.4f} at {worst:.3f};"
            f" at the low end {dt[grid_true[0]]:+.4f}, high end {dt[grid_true[-1]]:+.4f}")
    say("\n## 3. Moving pick 2 instead (pick 1 at 0.964)")
    for l2 in (1.09, 1.10, 1.13):
        s = run(l2=l2, bel=bel)
        dt = {t: run(l2=l2, bel=(t, 1e-6)).mean() - base_t[t] for t in grid_true}
        worst = max(dt, key=dt.get)
        say(f"   pick 2 at {l2:.3f}: change {s.mean() - base.mean():+.4f}; worst inside the 90% range {dt[worst]:+.4f} at {worst:.3f}")
    say("\n## 4. Rule: change pick 1 only if E[best] improves by >= 0.002 AND no true level in the 90% range is worse by > 0.002")
    ok = {l1: (d <= -0.002 and w <= 0.002) for l1, (d, w, _) in rows.items() if l1 != 0.964}
    for l1, v in ok.items():
        d, w, at = rows[l1]
        say(f"   L1 = {l1:.3f}: expected {d:+.4f} ({'>=0.002 better' if d <= -0.002 else 'not 0.002 better'}), worst {w:+.4f} at {at:.3f} -> {'PASS' if v else 'fail'}")
    passing = [l1 for l1, v in ok.items() if v]
    best = min(passing, key=lambda k: rows[k][0]) if passing else None
    say(f"   DECISION: {'change pick 1 to L1 = %.3f' % best if best else 'keep the pair'}")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
