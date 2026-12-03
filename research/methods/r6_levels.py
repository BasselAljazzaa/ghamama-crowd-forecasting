"""Round 6, task A4: the Friday B and Saturday D level factors, re-derived and stress-tested.

Run from the project root:  python methods/r6_levels.py
Writes reports/figures/round6_levels.txt.

1. Growth readings of the hidden cameras (released rows only; methods/growth.py) and the
   inverse-variance combination of the two readings for each hidden camera:
       "own rule"   the camera's own growth on the other test day + the Fri->Sat gap of A,C,E,F,H
       "partner"    the growth of the camera the reference (and v2) read it from (D for B, B for D)
   The error size of each reading comes from the week-earlier check (Sep 4/5 -> 11/12, round 5
   task A3) plus the measurement noise of the test-week growth (bootstrap intervals, round 5 A1).
2. A level model to read the board and to price each factor:
       truth = c x prediction x noise
   noise = v2's multiplicative error on the bench (same layout, same camera) after removing each
   bench target's own level; c = the unknown level error on the real test day. For each c the
   expected change of the kind's ratio when the prediction is multiplied by f is computed on the
   REAL test's predictions; the reference's MAE (the denominator) is taken from the bench as a
   share of the level.
   * Friday B: the board measured the change for f = 0.927 (-0.028). Which c fit it?
   * Saturday D: no board. The table gives the Saturday hidden ratio change for each (f, c).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402
from methods import growth as G  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round6_levels.txt")
_out = []
FRI, SAT = ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def pct(g):
    return f"{100 * (np.exp(g) - 1):+.1f}%"


# ---------------------------------------------------------------------------------------
# 1. growth readings
# ---------------------------------------------------------------------------------------
def growth_readings():
    full, rel, _ = ev.load_data()
    hist = G.day_grid(full.values())
    Vf, Vs = rel[FRI].values, rel[SAT].values
    gF = {c: G.log_growth(Vf, "2026-09-18", hist["2026-09-11"][1], "2026-09-11", c)[0]
          for c in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H", "cam_D")}
    gS = {c: G.log_growth(Vs, "2026-09-19", hist["2026-09-12"][1], "2026-09-12", c)[0]
          for c in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H", "cam_B", "cam_G")}
    gap = float(np.median([gS[c] - gF[c] for c in G.GAP_CAMS]))
    return gF, gS, gap


# error sizes (points of growth), from round 5 (reports/round_05_report.md, A1 and A3)
WEEK1_RULE_ERR = {"D": -20, "G": +16, "B": -6}            # own rule, a week earlier
WEEK1_PARTNER_ERR = {"Fri D-B": 2 - 4, "Sat D-B": 20 - 8}  # "D grows like B", a week earlier
SD_MEAS = {"D_fri": 8.0, "B_sat": 6.0}                     # ~ half-width of the 90% CI / 1.65


def combine(g_rule, g_partner, sd_rule, sd_partner):
    """Inverse-variance mean of two readings (in log growth) and its sd (points)."""
    w = sd_partner ** 2 / (sd_partner ** 2 + sd_rule ** 2)       # weight of the rule
    g = w * g_rule + (1 - w) * g_partner
    sd = np.sqrt(1 / (1 / sd_rule ** 2 + 1 / sd_partner ** 2))
    return g, w, sd


# ---------------------------------------------------------------------------------------
# 2. level model
# ---------------------------------------------------------------------------------------
def bench_noise(layout, unit, kind="hidden"):
    """v2's (log) errors on the bench for one layout/camera, each bench target's median removed;
    and the reference MAE as a share of the true level, per hole."""
    Rb, _, _, _ = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r5_bench.pkl"))
    h = Rb["v2"].holes
    h = h[(h.layout == layout) & (h.unit == unit) & (h.kind == kind) & (h.y > 0) & (h.pred > 0)]
    e = np.log(h.y / h.pred)
    e = e - e.groupby(h.recording).transform("median")
    ref_share = np.abs(h.y - h.ref_score).sum() / h.y.sum()
    return e.values, float(ref_share)


def expected_change(p, f, c, eps, denom):
    """E[ sum|c p e - f p| - sum|c p e - p| ] / denom, e drawn from eps (all pairs)."""
    y = c * p[:, None] * np.exp(eps[None, :])
    d = np.abs(y - f * p[:, None]).mean(1) - np.abs(y - p[:, None]).mean(1)
    return d.sum() / denom


def main():
    gF, gS, gap = growth_readings()
    say("# 1. Growth readings (median ratio to the same weekday a week earlier, prayer-aligned)")
    say("Friday Sep 18 vs Sep 11: " + ", ".join(f"{c[-1]} {pct(g)}" for c, g in gF.items()))
    say("Saturday Sep 19 vs Sep 12: " + ", ".join(f"{c[-1]} {pct(g)}" for c, g in gS.items()))
    say(f"Fri->Sat gap (median over A, C, E, F, H): {100 * gap:+.1f} points")

    rms_rule = float(np.sqrt(np.mean(np.square(list(WEEK1_RULE_ERR.values())))))
    rms_part = float(np.sqrt(np.mean(np.square(list(WEEK1_PARTNER_ERR.values())))))
    say(f"\nError size of the readings for the small cameras, a week earlier: own rule RMS {rms_rule:.1f} points "
        f"({WEEK1_RULE_ERR}); 'grows like its partner' RMS {rms_part:.1f} points ({WEEK1_PARTNER_ERR})")
    # test-week Friday: D +19.2 while B's own rule says +1.2: if the B probe is right, D-B = +18
    rms_part3 = float(np.sqrt(np.mean(np.square(list(WEEK1_PARTNER_ERR.values()) + [18.0]))))
    say(f"  adding test-week Friday D-B = +18 (B from its own rule, supported by the B probe): RMS {rms_part3:.1f}")

    say("\n## Saturday D")
    g_rule = gF["cam_D"] + gap
    g_part = gS["cam_B"]
    say(f"own rule: D Friday {pct(gF['cam_D'])} + gap {100 * gap:+.1f} = {pct(g_rule)};  partner B: {pct(g_part)};  "
        f"crowd (median A,C,E,F,H): {pct(np.median([gS[c] for c in G.GAP_CAMS]))};  G: {pct(gS['cam_G'])}")
    rows = []
    for tag, sp in (("week-earlier only", rms_part), ("+ test-week Friday", rms_part3)):
        sd_rule = np.hypot(rms_rule, SD_MEAS["D_fri"])
        sd_part = np.hypot(sp, SD_MEAS["B_sat"])
        g, w, sd = combine(g_rule, g_part, sd_rule, sd_part)
        mult = np.exp(g - g_part)        # relative to a B-level estimate (v2 reads D from B)
        rows.append((tag, sd_rule, sd_part, w, g, sd, mult))
        say(f"{tag:20s}: sd rule {sd_rule:.1f}, sd partner {sd_part:.1f} -> weight of rule {w:.2f}, "
            f"D growth {pct(g)} +- {sd:.1f} points, factor vs B-level estimate x{mult:.3f}")
    say("equal weights (w = 0.5): factor x%.3f" % np.exp(0.5 * (g_rule - g_part)))

    say("\n## Friday B")
    g_rule_B = gS["cam_B"] - gap
    say(f"own rule: B Saturday {pct(gS['cam_B'])} - gap = {pct(g_rule_B)};  partner D: {pct(gF['cam_D'])};  "
        f"v2's B carries +10.0% (round 5), H6's +7.4%")
    for tag, sp in (("week-earlier only", rms_part), ("+ test-week Friday", rms_part3)):
        sd_rule = np.hypot(rms_rule, SD_MEAS["B_sat"])
        sd_part = np.hypot(sp, SD_MEAS["D_fri"])
        g, w, sd = combine(g_rule_B, gF["cam_D"], sd_rule, sd_part)
        say(f"{tag:20s}: weight of rule {w:.2f}, B growth {pct(g)} +- {sd:.1f} points, "
            f"factor vs v2 (+10.0%) x{np.exp(g) / 1.100:.3f}")
    say(f"full rule (w = 1): factor vs v2 x{np.exp(g_rule_B) / 1.100:.3f} (round 5's level-matched L1: 0.927)")

    # ---------------- level model: Friday B and the board ----------------
    _, _, holes = ev.load_data()
    h = holes.set_index("id")
    v2 = C.source("v2")
    H6 = C.compose(C.SPECS["sub_r5_full.csv"])   # H6 hidden rows (rounded as in the files)
    say("\n# 2. Level model: truth = c x prediction x noise (noise = v2's bench error, level removed)")
    eB, shareB = bench_noise("Fri", "cam_B")
    eG, shareG = bench_noise("Fri", "cam_G")
    iB = C.FRI_B_HID.ids()
    iG = h.index[(h.recording == FRI) & (h.kind == "hidden") & (h.unit == "cam_G")]
    pB = v2.loc[iB].values
    pG = v2.loc[iG].values
    say(f"bench reference MAE as a share of the level: Friday B {shareB:.3f}, G {shareG:.3f}; "
        f"bench noise sd (log): B {eB.std():.3f}, G {eG.std():.3f}")
    say("\n## Friday B probe (f = 0.927 on v2's B): expected change of the Friday hidden ratio for each true level c "
        "(c = truth / v2 level); the board measured -0.028 +- 0.004")
    fits = []
    for c in np.round(np.arange(0.70, 1.11, 0.025), 3):
        denom = shareB * c * pB.sum() + shareG * pG.sum()
        d = expected_change(pB, 0.9274, c, eB, denom)
        fits.append((c, d))
        say(f"c = {c:.3f} (B growth {100 * (c * 1.10 - 1):+.0f}%): {d:+.4f}")
    fits = pd.DataFrame(fits, columns=["c", "d"])
    # d decreases with falling c: interpolate the c that gives the board's change and its +-0.004 band
    cc = np.interp([-0.032, -0.028, -0.024], fits.d.values, fits.c.values)
    c_board = float(cc[1])
    g_B_board = np.log(c_board * 1.10)
    say(f"c that reproduces the board: {c_board:.3f} (band {cc[0]:.3f} .. {cc[2]:.3f}) -> B growth "
        f"{pct(g_B_board)} (band {100 * (cc[0] * 1.1 - 1):+.1f}% .. {100 * (cc[2] * 1.1 - 1):+.1f}%); "
        f"B's own rule said {pct(g_rule_B)}, v2 carried +10.0%")
    say("Caveat: the mapping depends on the noise model and on the reference share taken from the bench; "
        "treat the band as at least +-3 points wider. It reads the board, it does not set the factor.")
    say("\nPrice of other factors on Friday B (on top of H6, as in the safe file), around the board-implied level:")
    pH = H6.loc[iB].values
    for c in (c_board - 0.03, c_board, c_board + 0.03):
        denom = shareB * c * pB.sum() + shareG * pG.sum()
        c_h = c * pB.sum() / pH.sum()           # the same truth, relative to H6's level
        cells = [f"f={f}: {expected_change(pH, f, c_h, eB, denom):+.4f}" for f in (0.88, 0.90, 0.9274, 0.95, 0.97)]
        say(f"c = {c:.3f}: " + ", ".join(cells))

    say("\n## Saturday D again, adding the board-inferred Friday B point to the error lists")
    rule_err = list(WEEK1_RULE_ERR.values()) + [100 * (g_B_board - g_rule_B)]
    part_err = list(WEEK1_PARTNER_ERR.values()) + [100 * (gF["cam_D"] - g_B_board)]
    say(f"own-rule errors {np.round(rule_err, 1).tolist()} (RMS {np.sqrt(np.mean(np.square(rule_err))):.1f}); "
        f"'like its partner' errors {np.round(part_err, 1).tolist()} (RMS {np.sqrt(np.mean(np.square(part_err))):.1f})")
    sd_rule = np.hypot(np.sqrt(np.mean(np.square(rule_err))), SD_MEAS["D_fri"])
    sd_part = np.hypot(np.sqrt(np.mean(np.square(part_err))), SD_MEAS["B_sat"])
    g, w, sd = combine(g_rule, g_part, sd_rule, sd_part)
    rows.append(("with board B point", sd_rule, sd_part, w, g, sd, np.exp(g - g_part)))
    say(f"weight of rule {w:.2f}, D growth {pct(g)} +- {sd:.1f} points, factor vs B-level estimate x{np.exp(g - g_part):.3f}")
    say("Week-earlier caveat: Sep 4 (Friday) covers only 11:05-14:30, so D's week-earlier Friday growth (+2%, "
        "90% CI -6..+29) is itself noisy; part of the -20 rule error is measurement, which would raise the rule's weight.")

    # ---------------- level model: Saturday D ----------------
    eD, shareD = bench_noise("Sat", "cam_D")
    eDf, shareDf = bench_noise("Sat", "cam_D", "hidden-future")
    iD = C.SAT_D_HID.ids()
    iDf = C.SAT_D_HF.ids()
    pD = H6.loc[iD].values * v2.loc[iD].sum() / H6.loc[iD].sum()     # H6 shape at v2's level
    pDf = v2.loc[iDf].values
    say(f"\n## Saturday D (hidden: H6's shape at v2's level; hidden-future: v2). Bench reference share: "
        f"hidden {shareD:.3f}, hidden-future {shareDf:.3f}")
    say("Change of the Saturday ratio when D is multiplied by f, for each true level c (c = truth / v2 level). "
        "Negative = better.")
    fs = (1.00, 1.04, 1.07, 1.10, 1.16)
    say("c \\ f | " + " | ".join(f"hidden f={f}" for f in fs[1:]) + " || " + " | ".join(f"h-future f={f}" for f in fs[1:]))
    for c in (0.95, 1.00, 1.04, 1.07, 1.10, 1.16, 1.25):
        dh = [expected_change(pD, f, c, eD, shareD * c * pD.sum()) for f in fs[1:]]
        dhf = [expected_change(pDf, f, c, eDf, shareDf * c * pDf.sum()) for f in fs[1:]]
        say(f"c = {c:.2f} | " + " | ".join(f"{x:+.3f}" for x in dh) + " || " + " | ".join(f"{x:+.3f}" for x in dhf))
    # expected value under the posterior of the combination (second row of the D table)
    tag, sd_rule, sd_part, w, g, sd, mult = rows[-1]
    cs = np.exp(np.linspace(-3, 3, 61) * sd / 100) * mult
    wts = np.exp(-0.5 * np.linspace(-3, 3, 61) ** 2)
    wts /= wts.sum()
    say(f"\nExpected change under the combined belief (D level x{mult:.3f} vs v2, sd {sd:.1f} points):")
    for f in fs[1:]:
        eh = sum(wt * expected_change(pD, f, c, eD, shareD * c * pD.sum()) for c, wt in zip(cs, wts))
        ehf = sum(wt * expected_change(pDf, f, c, eDf, shareDf * c * pDf.sum()) for c, wt in zip(cs, wts))
        say(f"f = {f}: hidden {eh:+.4f}, hidden-future {ehf:+.4f}, Saturday score {(eh + ehf) / 4:+.4f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")


if __name__ == "__main__":
    main()
