"""Round 5, task A: verify the camera-specific week-to-week growth.

Run from the project root:  python methods/r5_growth_check.py
Writes reports/figures/round5_growth.txt.

A1  growth table (prayer-aligned, 5-minute smoothed, median ratio), bootstrap over released
    blocks (~55-minute cycles), per prayer window and per hour; B's Saturday drop per cycle.
A2  leave-one-camera-out: predict a camera's Saturday growth from its Friday growth + the other
    cameras' Friday-to-Saturday gap, on the 5 cameras visible on both test days.
A3  the same a week earlier (Sep 4/5 -> Sep 11/12) on the overlapping hours, where B, D and G are
    all visible, so the rule can be checked on D itself.
Only released rows of the test days are used (and fully observed training days).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import growth as G  # noqa: E402
from methods import hidden as H  # noqa: E402

N_BOOT = 2000
OUT = os.path.join(ev.ROOT, "reports", "figures", "round5_growth.txt")
_out = []
CAMS = [f"cam_{c}" for c in "ABCDEFGH"]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _out.append(s)


def pct(lg):
    return 100 * (np.exp(lg) - 1)


def blocks_of(V, t):
    """Block index of each minute t: runs of released minutes, cut into 55-minute chunks (on a
    fully observed day a whole recording is one run; chunks mimic the test's cycles)."""
    rel = np.flatnonzero(np.isfinite(V).any(1))
    starts = list(rel[np.r_[0, np.flatnonzero(np.diff(rel) > 1) + 1]])
    ends = list(rel[np.r_[np.flatnonzero(np.diff(rel) > 1), len(rel) - 1]])
    cuts = []
    for s, e in zip(starts, ends):
        cuts += list(range(int(s), int(e) + 1, 55))
    return np.searchsorted(np.array(cuts), t, "right") - 1


def boot_median(t, r, blk, rng, n=N_BOOT):
    """Bootstrap of the median ratio, resampling blocks."""
    ub = np.unique(blk)
    by = {b: r[blk == b] for b in ub}
    out = np.empty(n)
    for i in range(n):
        pick = rng.choice(ub, len(ub))
        out[i] = np.median(np.concatenate([by[b] for b in pick]))
    return out


def growth_row(Vx, dx, Vh, dh, cam, rng, upto=None):
    t, r = G.matched(Vx, dx, Vh, dh, cam, upto)
    if len(r) < 10:
        return None
    blk = blocks_of(Vx, t)
    bt = boot_median(t, r, blk, rng)
    return dict(t=t, r=r, blk=blk, med=np.median(r), sd=np.std(np.log(bt)), lo=np.quantile(bt, .05),
                hi=np.quantile(bt, .95), n=len(r), nb=len(np.unique(blk)),
                ratio_of_sums=np.nan)


def main():
    full, released, _ = ev.load_data()
    hist = G.day_grid(full.values())
    rel = {r.day: (r.weekday, r.values) for r in released.values()}
    rng = np.random.default_rng(0)
    pairs = {"Fri": ("2026-09-18", "2026-09-11"), "Sat": ("2026-09-19", "2026-09-12")}

    # ---------------- A1: growth table ----------------
    say("# A1. Week-to-week growth per camera (test day vs same weekday one week earlier)")
    say("median of the 5-minute-smoothed ratio on prayer-aligned released minutes; 90% bootstrap"
        " interval over released blocks; mean-ratio and ratio-of-sums as robustness checks")
    say("cam | Fri Sep18/Sep11: median [90% CI] (blocks, minutes) | sum ratio | Sat Sep19/Sep12: median [90% CI] (blocks, min) | sum ratio | Sat - Fri (pts)")
    A1 = {}
    for c in CAMS:
        cells = []
        for lay in ("Fri", "Sat"):
            dx, dh = pairs[lay]
            row = growth_row(rel[dx][1], dx, hist[dh][1], dh, c, rng)
            A1[(c, lay)] = row
            if row is None:
                cells.append("hidden | ")
                continue
            # ratio of sums of the smoothed values (alternative robust average)
            t, r = row["t"], row["r"]
            sx = G.smooth(rel[dx][1][:, [ev.UI[c]]])[t, 0]
            sos = sx.sum() / (sx / r).sum()
            row["ratio_of_sums"] = sos
            cells.append(f"{100 * (row['med'] - 1):+5.1f}% [{100 * (row['lo'] - 1):+.1f}, {100 * (row['hi'] - 1):+.1f}]"
                         f" ({row['nb']}, {row['n']}) | {100 * (sos - 1):+5.1f}%")
        d = ""
        if A1[(c, "Fri")] and A1[(c, "Sat")]:
            d = f"{100 * (A1[(c, 'Sat')]['med'] - A1[(c, 'Fri')]['med']):+.1f}"
        say(f"{c[-1]} | {cells[0]} | {cells[1]} | {d}")

    # per prayer window and per hour
    for lay in ("Fri", "Sat"):
        dx, _ = pairs[lay]
        say(f"\n## A1b. {lay}: median growth per prayer window ([-60, +90] min around the adhan) and outside")
        names = ["fajr"] + list(ev.DAY_PRAYERS) + ["outside"]
        say("cam | " + " | ".join(f"{n} (min)" for n in names[1:]))
        for c in CAMS:
            row = A1[(c, lay)]
            if row is None:
                continue
            _, which = H.adhan_position(dx, row["t"])
            cells = []
            for i, n in enumerate(names[1:], start=1):
                m = which == (i if n != "outside" else -1)
                cells.append(f"{100 * (np.median(row['r'][m]) - 1):+.0f}% ({m.sum()})" if m.sum() >= 10 else "-")
            say(f"{c[-1]} | " + " | ".join(cells))
        say(f"\n## A1c. {lay}: median growth per clock hour (minutes)")
        hours = range(11, 22)
        say("cam | " + " | ".join(f"{h}h" for h in hours))
        for c in CAMS:
            row = A1[(c, lay)]
            if row is None:
                continue
            hh = row["t"] // 60
            say(f"{c[-1]} | " + " | ".join(
                f"{100 * (np.median(row['r'][hh == h]) - 1):+.0f}" if (hh == h).sum() >= 8 else "  -" for h in hours))

    # B's Saturday drop: per released block, B's growth and B relative to the other cameras
    say("\n## A1d. Is B's Saturday change a steady level shift? Per released block of Sep 19")
    say("block start | B growth | G growth | median growth A,C,E,F,H | B minus median (pts) | minutes")
    rB = A1[("cam_B", "Sat")]
    dx = pairs["Sat"][0]
    others = {c: A1[(c, "Sat")] for c in G.GAP_CAMS}
    rows = []
    for b in np.unique(rB["blk"]):
        m = rB["blk"] == b
        tb = rB["t"][m]
        gB = np.median(rB["r"][m])
        go = []
        for c, row in others.items():
            mm = np.isin(row["t"], tb)
            if mm.sum() >= 5:
                go.append(np.median(row["r"][mm]))
        rg = A1[("cam_G", "Sat")]
        mg = np.isin(rg["t"], tb)
        gG = np.median(rg["r"][mg]) if mg.sum() >= 5 else np.nan
        gm = np.median(go)
        rows.append((tb[0], gB, gG, gm))
        say(f"{tb[0] // 60:02d}:{tb[0] % 60:02d} | {100 * (gB - 1):+.0f}% | {100 * (gG - 1):+.0f}% | "
            f"{100 * (gm - 1):+.0f}% | {100 * (gB - gm):+.0f} | {m.sum()}")
    arr = np.array(rows)
    say(f"B below the others in {int((arr[:, 1] < arr[:, 3]).sum())} of {len(arr)} blocks; "
        f"B growth per block: median {100 * (np.median(arr[:, 1]) - 1):+.0f}%, interquartile "
        f"{100 * (np.quantile(arr[:, 1], .25) - 1):+.0f}% to {100 * (np.quantile(arr[:, 1], .75) - 1):+.0f}%")
    # the same on Friday for D (the mirror: is D's Friday growth steady?)
    rD = A1[("cam_D", "Fri")]
    perD = [np.median(rD["r"][rD["blk"] == b]) for b in np.unique(rD["blk"])]
    say(f"D on Fri Sep 18 per block: median {100 * (np.median(perD) - 1):+.0f}%, interquartile "
        f"{100 * (np.quantile(perD, .25) - 1):+.0f}% to {100 * (np.quantile(perD, .75) - 1):+.0f}%, "
        f"blocks below 0%: {int((np.array(perD) < 1).sum())} of {len(perD)}")
    # B vs G minute by minute on Sat: B/G relation compared with Sep 12
    say("\nB/G and B/D-proxy check, Sat: share of B's minutes where B's growth is below G's (same minute): "
        f"{np.mean([1.0 if a < b else 0.0 for (_, a, b, _) in rows if np.isfinite(b)]):.2f} of blocks")

    # ---------------- A2: leave-one-camera-out ----------------
    say("\n# A2. Leave one camera out: predict a camera's Saturday growth from its Friday growth")
    say("log growth, shown in percentage points of growth; gap = median over the OTHER four cameras of (Sat - Fri)")
    lg = {(c, lay): np.log(A1[(c, lay)]["med"]) for c in CAMS for lay in ("Fri", "Sat") if A1[(c, lay)]}
    both = [c for c in G.GAP_CAMS if (c, "Fri") in lg and (c, "Sat") in lg]
    say("cam | Fri | Sat actual | rule: Fri + gap(others) | error | no gap (Sat = Fri) | error | crowd-wide (median Sat of others) | error | group partner Sat | error")
    errs = {k: [] for k in ("rule", "nogap", "crowd", "partner")}
    partner = {"cam_A": ("cam_E", "cam_F"), "cam_E": ("cam_A", "cam_F"), "cam_F": ("cam_A", "cam_E"),
               "cam_C": ("cam_H",), "cam_H": ("cam_C",)}
    for c in both:
        oth = [o for o in both if o != c]
        gap = np.median([lg[(o, "Sat")] - lg[(o, "Fri")] for o in oth])
        act = lg[(c, "Sat")]
        preds = dict(rule=lg[(c, "Fri")] + gap, nogap=lg[(c, "Fri")],
                     crowd=np.median([lg[(o, "Sat")] for o in [x for x in CAMS if x != c] if (o, "Sat") in lg]),
                     partner=np.mean([lg[(p, "Sat")] for p in partner[c]]))
        cells = []
        for k, p in preds.items():
            e = pct(p) - pct(act)
            errs[k].append(e)
            cells.append(f"{pct(p):+.1f}% | {e:+.1f}")
        say(f"{c[-1]} | {pct(lg[(c, 'Fri')]):+.1f}% | {pct(act):+.1f}% | " + " | ".join(cells))
    say("mean absolute error (points): " + ", ".join(f"{k} {np.mean(np.abs(v)):.1f}" for k, v in errs.items()))
    say("largest absolute error (points): " + ", ".join(f"{k} {np.max(np.abs(v)):.1f}" for k, v in errs.items()))
    gap_all = np.median([lg[(o, "Sat")] - lg[(o, "Fri")] for o in both])
    gD = lg[("cam_D", "Fri")] + gap_all
    say(f"\nimplied D on Sat Sep 19: Fri {pct(lg[('cam_D', 'Fri')]):+.1f}% + gap {100 * gap_all:+.1f} (log pts) "
        f"= {pct(gD):+.1f}%  (rule error range seen above: +-{np.max(np.abs(errs['rule'])):.1f} pts)")
    gB = lg[("cam_B", "Sat")] - gap_all
    gG = lg[("cam_G", "Sat")] - gap_all
    say(f"implied B on Fri Sep 18: Sat {pct(lg[('cam_B', 'Sat')]):+.1f}% - gap = {pct(gB):+.1f}%;  "
        f"G: Sat {pct(lg[('cam_G', 'Sat')]):+.1f}% - gap = {pct(gG):+.1f}%")
    f_probe = np.exp(gB - lg[("cam_D", "Fri")])
    say(f"probe factor for Friday B (B's expected Friday growth / D's Friday growth) = "
        f"exp({gB:+.4f} - {lg[('cam_D', 'Fri')]:+.4f}) = {f_probe:.4f}")
    # bootstrap of the probe factor: resample blocks of both days jointly
    fs = []
    rngb = np.random.default_rng(1)
    for i in range(500):
        vals = {}
        # resample blocks per day (same pick for every camera of that day)
        picks = {}
        for lay in ("Fri", "Sat"):
            ub = np.unique(np.concatenate([A1[(c, lay)]["blk"] for c in CAMS if A1[(c, lay)]]))
            picks[lay] = rngb.choice(ub, len(ub))
        for (c, lay), row in A1.items():
            if row is None:
                continue
            rr = np.concatenate([row["r"][row["blk"] == b] for b in picks[lay]])
            vals[(c, lay)] = np.log(np.median(rr)) if len(rr) else np.nan
        gp = np.nanmedian([vals[(o, "Sat")] - vals[(o, "Fri")] for o in both])
        fs.append(np.exp(vals[("cam_B", "Sat")] - gp - vals[("cam_D", "Fri")]))
    say(f"probe factor bootstrap: std {np.std(fs):.3f}, 90% interval [{np.quantile(fs, .05):.3f}, {np.quantile(fs, .95):.3f}]")

    # ---------------- A3: a week earlier ----------------
    say("\n# A3. A week earlier: Sep 11 vs Sep 4 (Fri) and Sep 12 vs Sep 5 (Sat), overlapping hours only")
    say("Here the LATER day is the full Sep 11/12 and the earlier the partial Sep 4/5; all of B, D, G are visible.")
    pairs0 = {"Fri": ("2026-09-11", "2026-09-04"), "Sat": ("2026-09-12", "2026-09-05")}
    windows = {"Sat-midday": (11 * 60, 14 * 60), "Sat-evening": (19 * 60, 22 * 60)}
    A3 = {}
    say("cam | Fri Sep11/Sep4 (11:05-14:30) [90% CI] (min) | Sat Sep12/Sep5 all [90% CI] (min) | Sat midday only | Sat evening only | Sat(all) - Fri (pts)")
    for c in CAMS:
        cells = []
        for lay in ("Fri", "Sat"):
            dx, dh = pairs0[lay]
            row = growth_row(hist[dx][1], dx, hist[dh][1], dh, c, rng)
            A3[(c, lay)] = row
            if row is None:
                cells.append("n/a")
                continue
            # blocks: on fully observed days use 55-minute chunks as the resampling unit
            cells.append(f"{100 * (row['med'] - 1):+.0f}% [{100 * (row['lo'] - 1):+.0f}, {100 * (row['hi'] - 1):+.0f}] ({row['n']})")
        sub = []
        row = A3[(c, "Sat")]
        for w, (a, b) in windows.items():
            if row is None:
                sub.append("n/a")
                continue
            m = (row["t"] >= a) & (row["t"] < b)
            sub.append(f"{100 * (np.median(row['r'][m]) - 1):+.0f}% ({m.sum()})" if m.sum() >= 10 else "n/a")
        d = (f"{100 * (A3[(c, 'Sat')]['med'] - A3[(c, 'Fri')]['med']):+.0f}"
             if A3[(c, "Fri")] and A3[(c, "Sat")] else "")
        say(f"{c[-1]} | {cells[0]} | {cells[1]} | {sub[0]} | {sub[1]} | {d}")
    # the A2 rule a week earlier, now including B, D and G
    lg0 = {(c, lay): np.log(A3[(c, lay)]["med"]) for c in CAMS for lay in ("Fri", "Sat") if A3[(c, lay)]}
    both0 = [c for c in CAMS if (c, "Fri") in lg0 and (c, "Sat") in lg0]
    say("\nA2's rule a week earlier (gap from the other cameras among A, C, F, H; E does not exist on Sep 4/5)")
    say("cam | Fri | Sat actual | rule Fri + gap | error | crowd-wide Sat | error | no gap | error")
    e_rule, e_crowd, e_nogap = [], [], []
    for c in both0:
        oth = [o for o in G.GAP_CAMS if o in both0 and o != c]
        gap = np.median([lg0[(o, "Sat")] - lg0[(o, "Fri")] for o in oth])
        act = lg0[(c, "Sat")]
        pr = lg0[(c, "Fri")] + gap
        cr = np.median([lg0[(o, "Sat")] for o in both0 if o != c])
        e1, e2, e3 = pct(pr) - pct(act), pct(cr) - pct(act), pct(lg0[(c, 'Fri')]) - pct(act)
        if c in G.GAP_CAMS:
            e_rule.append(e1); e_crowd.append(e2); e_nogap.append(e3)
        say(f"{c[-1]} | {pct(lg0[(c, 'Fri')]):+.0f}% | {pct(act):+.0f}% | {pct(pr):+.0f}% | {e1:+.0f} | "
            f"{pct(cr):+.0f}% | {e2:+.0f} | {pct(lg0[(c, 'Fri')]):+.0f}% | {e3:+.0f}")
    say(f"A, C, F, H only: mean abs error rule {np.mean(np.abs(e_rule)):.1f}, crowd-wide {np.mean(np.abs(e_crowd)):.1f}, "
        f"no gap {np.mean(np.abs(e_nogap)):.1f} pts")
    # spread of camera growth: is growth camera-specific? (std across cameras vs bootstrap std)
    for name, A in (("test week (Sep 18/19 vs 11/12)", A1), ("week earlier (Sep 11/12 vs 4/5)", A3)):
        for lay in ("Fri", "Sat"):
            vals = [np.log(A[(c, lay)]["med"]) for c in CAMS if A[(c, lay)]]
            sds = [A[(c, lay)]["sd"] for c in CAMS if A[(c, lay)]]
            say(f"{name} {lay}: spread of camera log growth (std across cameras) {100 * np.std(vals):.1f} pts; "
                f"typical bootstrap std of one camera {100 * np.median(sds):.1f} pts")
    # correlation of camera growths between Fri and Sat (camera-specificity)
    for name, A, cams in (("test week", A1, both), ("week earlier", A3, [c for c in CAMS if A3[(c, 'Fri')] and A3[(c, 'Sat')]])):
        x = [np.log(A[(c, "Fri")]["med"]) for c in cams]
        y = [np.log(A[(c, "Sat")]["med"]) for c in cams]
        say(f"{name}: correlation of Fri and Sat camera growth over {len(cams)} cameras = {np.corrcoef(x, y)[0, 1]:.2f}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")
    return A1, A3


if __name__ == "__main__":
    main()
