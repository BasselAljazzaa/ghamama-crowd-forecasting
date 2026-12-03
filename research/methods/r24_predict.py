"""
Round 24, Tasks A and B: the Saturday score prediction with intervals, and the D-level grid
(reports/round_24_designs.md, sections 1 and 2 and amendment 1).

Inputs: submissions/prediction_log.csv (public scores) and the bench numbers below. Every bench number is printed by
tmp/r24/blocks.py -> reports/figures/round24_blocks.txt, by methods/r22_scorecard.py or by methods/r23_bench.py; the
source is named next to each. Output: reports/figures/round24_predict.txt
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "figures", "round24_predict.txt")
LOG = os.path.join(ROOT, "submissions", "prediction_log.csv")
BAR = 0.04
N = 100_000

# ---------------------------------------------------------------------------------------------------------------
# Friday: test-week bench ratios of the parts (T for forecast / hidden / hidden-future, TX for missing)
# ---------------------------------------------------------------------------------------------------------------
LEVEL0 = {  # offline Friday score of the three starting points = mean of the four bench ratios (round24_blocks.txt)
    "starter_notebook.csv": (1.070 + 1.000 + 0.982 + 0.987) / 4,
    "submission_v1.csv": (0.791 + 1.058 + 0.642 + 0.780) / 4,
    "submission_v2.csv": (0.750 + 0.742 + 0.699 + 0.715) / 4,
}
# (file, base, kind, bench change of the ratio(s), what changed)
EXPS = [
    ("submission_v2.csv", "submission_v1.csv", "all four", -0.041 - 0.316 - 0.008, "v1 -> v2"),
    ("submission_v1_missgroup.csv", "submission_v1.csv", "missing", 0.799 - 1.058, "group missing on v1"),
    ("submission_v2_missgroup.csv", "submission_v2.csv", "missing", 0.799 - 0.742, "group missing on v2"),
    ("probe_v2g_forecast_v1.csv", "submission_v2_missgroup.csv", "forecast", 0.791 - 0.750, "forecast back to v1"),
    ("probe_v2g_forecast_prayercurve.csv", "submission_v2_missgroup.csv", "forecast", 0.856 - 0.750, "forecast = prayer curve"),
    ("probe_r5_friB_level.csv", "submission_v2.csv", "hidden", -0.033, "camera B x 0.9274"),
    ("sub_r5_hf.csv", "submission_v2.csv", "hidden-future", +0.075, "hidden-future C2 (round 13 number)"),
    ("sub_r5_full.csv", "sub_r5_hf.csv", "hidden", 0.713 - 0.699, "hidden H6"),
    ("sub_r6_safe_m4.csv", "sub_r5_h6_friB.csv", "missing", 0.741 - 0.742, "missing M4"),
    ("sub_r10_combined.csv", "sub_r6_safe_m4.csv", "missing", 0.737 - 0.741, "missing CDH"),
    ("probe_r11_fm_only.csv", "sub_r10_combined.csv", "all four", 0.090 + 0.144 + 0.109 + 0.099, "foundation models"),
    ("probe_r11_lvcl_fri.csv", "sub_r10_combined.csv", "hidden", 0.661 - 0.713, "hidden LV-CL"),
    ("sub_r12b_combined.csv", "probe_r11_lvcl_fri.csv", "forecast", 0.742 - 0.750, "forecast COMB"),
    ("sub_r13b_fri_hf.csv", "probe_r11_lvcl_fri.csv", "hidden-future", 0.666 - 0.715, "hidden-future AFR"),
    ("sub_r14_fri_jumua.csv", "sub_r13b_fri_hf.csv", "hidden", 0.0, "Jumu'ah-window level (no bench vote)"),
    ("sub_r16_fri_b1.csv", "sub_r14_fri_jumua.csv", "hidden", 0.0, "B1 shape of the other day (no test-week vote)"),
    ("probe_r18_fri_hfref.csv", "sub_r14_fri_jumua.csv", "hidden-future", 1.000 - 0.666, "hidden-future = the reference"),
    ("sub_r19_fri_cum.csv", "sub_r14_fri_jumua.csv", "hidden + hidden-future", -0.024 - 0.021, "round 19 hidden + reference mix"),
    ("sub_r20_main.csv", "sub_r14_fri_jumua.csv", "hidden-future", -0.034, "hidden-future 25% fresh"),
    ("probe_r21_fri_hf092.csv", "sub_r14_fri_jumua.csv", "hidden-future", -0.075, "hidden-future level x 0.92"),
    ("sub_r22_fri_miss.csv", "sub_r14_fri_jumua.csv", "missing", 0.689 - 0.737, "missing mix with fresh"),
]
REPLICATE = [("sub_r5_h6_friB.csv", "sub_r5_full.csv", "hidden + hidden-future", -0.075 - 0.033, "C2 removed + camera B factor")]
NULLS = [("sub_r13_nocomb_hedge.csv", "probe_r11_lvcl_fri.csv"), ("sub_r22_sat_m.csv", "sub_r14_fri_jumua.csv"),
         ("sub_r22_sat_mh_hedge.csv", "sub_r14_fri_jumua.csv")]
FAMILY = {"starter_notebook.csv": "starter", "submission_v1.csv": "v1", "submission_v1_missgroup.csv": "v1",
          "probe_r11_fm_only.csv": "foundation models"}

# Friday gaps of our own method, board - bench (round 23 report, section 3.1; round24_blocks.txt)
FRI_SPREAD = {"forecast": 0.120, "missing": 0.114, "hidden": 0.10, "hidden-future": 0.10}   # blind spreads on Friday

# ---------------------------------------------------------------------------------------------------------------
# Saturday inputs
# ---------------------------------------------------------------------------------------------------------------
SAT_FC = dict(bench=0.552, gap=0.724 - 0.750, sd=0.10)                       # v2 on T@Sep 19; Friday gap of v2
SAT_MISS = {"TX": dict(bench=0.778, gap=0.612 - 0.689), "TC": dict(bench=0.758, gap=0.612 - 0.720),
            "T": dict(bench=0.676, gap=0.612 - 0.608)}                        # the round 22 mix; Friday gap of the same mix
SAT_MISS_SD = 0.09
# camera D: ratio at D's best level on each route, Friday gap of the same route for B/G, bench gain of the shape mix
SAT_HID = {"T": dict(best=0.514, gap=0.856 - (0.661 - 0.033), shape=-0.053),
           "J": dict(best=(0.671 + 0.550) / 2, gap=(0.856 + 0.028) - (0.799 + 0.676) / 2, shape=-(0.098 + 0.026) / 2)}
SAT_HF = {"T": dict(best=0.451, gap=0.768 - 0.715), "J": dict(best=(0.696 + 0.705) / 2, gap=0.768 - (1.047 + 1.025) / 2)}
SAT_HID_SD = SAT_HF_SD = 0.10
CURVE_HID, CURVE_HF = (4.4, 5.9), (1.6, 5.1)      # cost = a x ln(level / best level)^2; ranges over the three D bench days
BELIEF = (1.08, 0.075)                            # D's best level in units of Sep 12's D (round 22)
# levels of the two picks in the same units (round 22 report, section 4): (hidden, hidden-future)
PICK1, PICK2 = (0.964, 0.987), (1.067, 1.058)
V2_HID, HEDGE_MULT = 0.967, 1.07                  # the first pick's hidden level in v2 units; the second pick's


def say_to(lines):
    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        lines.append(s)
    return say


def public_scores():
    out = {}
    for r in csv.DictReader(open(LOG, encoding="utf-8", newline="")):
        if r["public_score"]:
            out[r["file"].split(" ")[0]] = float(r["public_score"])
    return out


# ---------------------------------------------------------------------------------------------------------------
# Friday checks
# ---------------------------------------------------------------------------------------------------------------
def check_differences(say, pub):
    x = np.array([e[3] for e in EXPS])
    y = np.array([(pub[e[0]] - pub[e[1]]) * 4 for e in EXPS])
    big = np.abs(x) >= BAR
    say("## 1. Experiments: bench change against board change (ratio units; score = ratio / 4)")
    say(f"   {'file':36s} {'kind':24s} {'bench':>7s} {'board':>7s}  class  what")
    for e, xi, yi, b in zip(EXPS, x, y, big):
        say(f"   {e[0]:36s} {e[2]:24s} {xi:+7.3f} {yi:+7.3f}  {'large' if b else 'small'}  {e[4]}")
    sl = float((x[big] * y[big]).sum() / (x[big] ** 2).sum())
    res = y[big] - sl * x[big]
    say(f"   large class: {int(big.sum())} experiments, slope {sl:.2f}, error spread {np.sqrt((res ** 2).sum() / (big.sum() - 1)):.3f} on the ratio "
        f"({np.sqrt((res ** 2).sum() / (big.sum() - 1)) / 4:.3f} on the score); same sign as the bench in {int((np.sign(x[big]) == np.sign(y[big])).sum())} of {int(big.sum())}")
    say(f"   small class: {int((~big).sum())} experiments, board spread around zero {np.sqrt((y[~big] ** 2).mean()):.3f} on the ratio "
        f"({np.sqrt((y[~big] ** 2).mean()) / 4:.4f} on the score)")
    z = {}
    rows = []
    for i, e in enumerate(EXPS):
        m = np.ones(len(x), bool)
        m[i] = False
        if big[i]:
            xs, ys = x[m & big], y[m & big]
            b = (xs * ys).sum() / (xs ** 2).sum()
            s = np.sqrt(((ys - b * xs) ** 2).sum() / (len(xs) - 1))
            pred, se, dof = b * x[i], s * np.sqrt(1 + x[i] ** 2 / (xs ** 2).sum()), len(xs) - 1
        else:
            ys = y[m & ~big]
            pred, se, dof = 0.0, np.sqrt((ys ** 2).mean()), len(ys)
        z[e[0]] = (y[i] - pred) / se
        rows.append((e[0], pub[e[1]] + pred / 4, se / 4, dof, pub[e[0]]))
    say("\n## 2. Friday check 1: each experiment left out, its public score predicted from the others")
    say(f"   {'file':36s} {'predicted':>9s} {'90% interval':>16s} {'95% interval':>16s} {'real':>6s}  inside 90 / 95")
    c90 = c95 = 0
    for f, p, se, dof, real in rows:
        h90, h95 = stats.t.ppf(0.95, dof) * se, stats.t.ppf(0.975, dof) * se
        i90, i95 = abs(real - p) <= h90, abs(real - p) <= h95
        c90 += i90
        c95 += i95
        say(f"   {f:36s} {p:9.3f} [{p - h90:6.3f}, {p + h90:6.3f}] [{p - h95:6.3f}, {p + h95:6.3f}] {real:6.3f}  {'yes' if i90 else 'NO '} / {'yes' if i95 else 'NO'}")
    n = len(rows)
    say(f"   coverage: 90% interval {c90} of {n} ({c90 / n:.0%}); 95% interval {c95} of {n} ({c95 / n:.0%})")
    lo90 = stats.binom.ppf(0.05, n, 0.90) / n
    say(f"   (with {n} experiments an honest 90% interval covers at least {lo90:.0%} of them 19 times in 20)")
    return dict(slope=sl, n=n, c90=c90 / n, c95=c95 / n)


def offline_levels(pub):
    off = dict(LEVEL0)
    for f, b, _, d, _ in EXPS[:8] + REPLICATE + EXPS[8:]:
        off[f] = off[b] + d / 4
    for f, b in NULLS:
        off[f] = off[b]
    return off


def check_levels(say, pub):
    off = offline_levels(pub)
    files = [f for f in pub if f in off]
    assert len(files) == len(pub) == 27, (len(files), len(pub), sorted(set(pub) - set(off)))
    err = {f: pub[f] - off[f] for f in files}
    fam = {f: FAMILY.get(f, "v2 family") for f in files}
    say("\n## 3. Levels: public score - offline Friday score (mean of the four test-week bench ratios), 27 files")
    for g in ("starter", "v1", "foundation models", "v2 family"):
        e = np.array([err[f] for f in files if fam[f] == g])
        say(f"   {g:18s} {len(e):2d} files: mean error {e.mean():+.3f}, spread {e.std(ddof=1) if len(e) > 1 else 0:.3f}, range {e.min():+.3f} .. {e.max():+.3f}")
    say("   effective number of independent level errors: 4 families on one scored day (the 23 files of the v2 family share")
    say("   most rows; their errors differ only through the 21 experiments of part 1)")
    say("\n## 4. Friday check 2: each file left out, public score = offline score + mean error of the other files of its family")
    c90 = c95 = 0
    out = []
    z90, z95 = [], []
    for f in files:
        oth = np.array([err[g] for g in files if g != f and fam[g] == fam[f]])
        if len(oth) < 3:
            oth = np.array([err[g] for g in files if g != f])
        p = off[f] + oth.mean()
        se = oth.std(ddof=1) * np.sqrt(1 + 1 / len(oth))
        h90, h95 = stats.t.ppf(0.95, len(oth) - 1) * se, stats.t.ppf(0.975, len(oth) - 1) * se
        i90, i95 = abs(pub[f] - p) <= h90, abs(pub[f] - p) <= h95
        c90 += i90
        c95 += i95
        z90.append(abs(pub[f] - p) / h90)
        z95.append(abs(pub[f] - p) / h95)
        if not i95 or fam[f] != "v2 family":
            out.append(f"   {f:36s} offline {off[f]:.3f} predicted {p:.3f} [{p - h90:.3f}, {p + h90:.3f}] / [{p - h95:.3f}, {p + h95:.3f}] real {pub[f]:.3f} "
                       f"{'inside' if i90 else ('inside 95 only' if i95 else 'OUTSIDE')}")
    n = len(files)
    say(f"   coverage: 90% interval {c90} of {n} ({c90 / n:.0%}); 95% interval {c95} of {n} ({c95 / n:.0%}); files outside 95%, and the files of the small families:")
    for s in out:
        say(s)
    k90 = sorted(z90)[int(np.ceil(0.90 * n)) - 1]
    k95 = sorted(z95)[int(np.ceil(0.95 * n)) - 1]
    say(f"   widening needed for honest coverage: x {max(1.0, k90):.2f} for the 90% interval, x {max(1.0, k95):.2f} for the 95% interval")
    vs = np.array([err[f] for f in files if fam[f] == "v2 family"]).std(ddof=1)
    say(f"   -> the file-to-file spread of the level error is {vs:.3f}; widened x {max(k90, k95, 1.0):.2f} it is {vs * max(k90, k95, 1.0):.3f}. The Saturday model")
    say("      uses 0.054 on the score (check 3), which is wider than that.")
    # check 3: blind family coverage with the per-kind spreads
    sd = np.sqrt(sum(v ** 2 for v in FRI_SPREAD.values())) / 4
    say(f"\n## 5. Friday check 3: blind bench prediction of a whole file, spread {sd:.3f} on the score (per kind: {FRI_SPREAD})")
    reps = ["starter_notebook.csv", "submission_v1.csv", "submission_v2.csv", "sub_r14_fri_jumua.csv", "probe_r11_fm_only.csv"]
    ins = 0
    for f in reps:
        e = err[f]
        i90, i95 = abs(e) <= 1.645 * sd, abs(e) <= 1.96 * sd
        ins += i90
        say(f"   {f:28s} offline {off[f]:.3f} real {pub[f]:.3f} error {e:+.3f} = {e / sd:+.2f} spreads -> {'inside 90%' if i90 else ('inside 95% only' if i95 else 'OUTSIDE')}")
    me = np.mean([err[f] for f in reps[1:]])
    say(f"   {ins} of {len(reps)} inside 90%. All four model files are above their bench (mean {me:+.3f}): the benches are optimistic,")
    say("   which is why Saturday adds a share of the Friday gap instead of trusting the bench level.")
    return dict(c90=c90 / n, c95=c95 / n, err=err, off=off, blind_sd=sd)


# ---------------------------------------------------------------------------------------------------------------
# Saturday simulation
# ---------------------------------------------------------------------------------------------------------------
def simulate(seed=24, belief=BELIEF, levels1=PICK1, levels2=PICK2, sd_mult=1.0, rho=None, flat=1.0, n=N):
    """Returns dict kind -> array for pick 1 and pick 2, and the scores. Common random numbers for a given seed."""
    r = np.random.default_rng(seed)
    U = lambda: (r.uniform(0, 1, n) if rho is None else np.full(n, rho))  # noqa: E731
    fc = SAT_FC["bench"] + U() * SAT_FC["gap"] + r.normal(0, SAT_FC["sd"] * sd_mult, n)
    mr = r.integers(0, 3, n)
    mb = np.array([SAT_MISS[k]["bench"] for k in ("TX", "TC", "T")])[mr]
    mg = np.array([SAT_MISS[k]["gap"] for k in ("TX", "TC", "T")])[mr]
    ms = mb + U() * mg + r.normal(0, SAT_MISS_SD * sd_mult, n)
    dr = r.integers(0, 2, n)                                   # D route: 0 = T, 1 = J (same for hidden and hidden-future)
    pick = lambda d, key: np.array([d["T"][key], d["J"][key]])[dr]  # noqa: E731
    L = r.normal(belief[0], belief[1], n)
    a = r.uniform(*CURVE_HID, n) * flat
    b = r.uniform(*CURVE_HF, n) * flat
    base_h = pick(SAT_HID, "best") + U() * pick(SAT_HID, "gap") + r.normal(0, SAT_HID_SD * sd_mult, n)
    base_f = pick(SAT_HF, "best") + U() * pick(SAT_HF, "gap") + r.normal(0, SAT_HF_SD * sd_mult, n)
    tau = r.uniform(-0.5, 1.0, n)
    shape = tau * pick(SAT_HID, "shape")
    out = {}
    for name, lv, sh in (("pick 1", levels1, 0.0), ("pick 2", levels2, shape)):
        h = base_h + a * np.log(lv[0] / L) ** 2 + sh
        f = base_f + b * np.log(lv[1] / L) ** 2
        k = {"forecast": fc, "missing": ms, "hidden": h, "hidden-future": f}
        k = {q: np.clip(v, 0.25, 1.5) for q, v in k.items()}
        k["score"] = sum(k.values()) / 4
        out[name] = k
    out["best of two"] = {"score": np.minimum(out["pick 1"]["score"], out["pick 2"]["score"])}
    return out


def q(v):
    return np.percentile(v, [50, 5, 95, 2.5, 97.5])


def saturday(say):
    S = simulate()
    say("\n## 6. Saturday prediction (100,000 simulations): median, 90% interval, 95% interval")
    names = {"pick 1": "sub_r22_sat_m.csv", "pick 2": "sub_r22_sat_mh_hedge.csv"}
    for p in ("pick 1", "pick 2"):
        say(f"   {names[p]}")
        for k in ("forecast", "missing", "hidden", "hidden-future", "score"):
            m, a, b, c, d = q(S[p][k])
            say(f"      {k:14s} median {m:.3f}   90% [{a:.3f}, {b:.3f}]   95% [{c:.3f}, {d:.3f}]")
    m, a, b, c, d = q(S["best of two"]["score"])
    say(f"   BEST OF THE TWO   median {m:.3f}   90% [{a:.3f}, {b:.3f}]   95% [{c:.3f}, {d:.3f}]   mean {S['best of two']['score'].mean():.3f}")
    bt = S["best of two"]["score"]
    say("   probability that the best of the two is below 0.65: %.0f%%; below 0.62: %.0f%%; below 0.60: %.0f%%"
        % (100 * (bt < 0.65).mean(), 100 * (bt < 0.62).mean(), 100 * (bt < 0.60).mean()))
    say(f"   probability that pick 2 is the better one: {100 * (S['pick 2']['score'] < S['pick 1']['score']).mean():.0f}%; "
        f"mean gain of holding two picks over pick 2 alone: {(S['pick 2']['score'] - bt).mean():.4f}")
    say("\n## 7. What moves the Saturday prediction (best of the two: median, 90% interval)")
    for lab, kw in (("as specified", {}), ("all of the Friday gap repeats (rho = 1)", dict(rho=1.0)), ("none of it repeats (rho = 0)", dict(rho=0.0)),
                    ("day spreads x 0.7", dict(sd_mult=0.7)), ("day spreads x 1.3", dict(sd_mult=1.3)),
                    ("D's best level centred at 1.02", dict(belief=(1.02, 0.075))), ("centred at 1.05", dict(belief=(1.05, 0.075))),
                    ("centred at 1.11", dict(belief=(1.11, 0.075))), ("level spread 0.05", dict(belief=(1.08, 0.05))),
                    ("level spread 0.10", dict(belief=(1.08, 0.10)))):
        s = simulate(**kw)
        m, a, b, _, _ = q(s["best of two"]["score"])
        say(f"   {lab:42s} {m:.3f} [{a:.3f}, {b:.3f}]   pick 1 {np.median(s['pick 1']['score']):.3f}   pick 2 {np.median(s['pick 2']['score']):.3f}")
    return S


# ---------------------------------------------------------------------------------------------------------------
# Task B: the grid of D-level pairs
# ---------------------------------------------------------------------------------------------------------------
def grid(say):
    say("\n## 8. Task B: expected better-of-two score for pairs of D levels (levels in units of v2's D; current pair first)")
    A, B = (V2_HID, 1.00, 1.03), (HEDGE_MULT, 1.10, 1.13)

    def lv(a, b):
        return (PICK1[0] * a / V2_HID, PICK1[1] * a / V2_HID), (PICK2[0] * b / HEDGE_MULT, PICK2[1] * b / HEDGE_MULT)

    def emin(a, b, **kw):
        l1, l2 = lv(a, b)
        s = simulate(levels1=l1, levels2=l2, **kw)
        return float(s["best of two"]["score"].mean())
    beliefs = {"central (1.08, 0.075)": {}, "centre 1.02": dict(belief=(1.02, 0.075)), "centre 1.05": dict(belief=(1.05, 0.075)),
               "centre 1.11": dict(belief=(1.11, 0.075)), "spread 0.05": dict(belief=(1.08, 0.05)), "spread 0.10": dict(belief=(1.08, 0.10)),
               "curve 30% flatter": dict(flat=0.7)}
    cur = {k: emin(V2_HID, HEDGE_MULT, **kw) for k, kw in beliefs.items()}
    say("   " + f"{'pair (first, second)':24s}" + "".join(f"{k:>24s}" for k in beliefs))
    res = {}
    for a in A:
        for b in B:
            d = {k: emin(a, b, **kw) - cur[k] for k, kw in beliefs.items()}
            res[(a, b)] = d
            lab = f"({a:.3f}, {b:.2f})" + (" current" if (a, b) == (V2_HID, HEDGE_MULT) else "")
            say("   " + f"{lab:24s}" + "".join(f"{(cur[k] if (a, b) == (V2_HID, HEDGE_MULT) else v):>+24.4f}" for k, v in d.items()))
    say("   (first row: the expected score of the current pair; other rows: change against it, negative = better)")
    best = min((k for k in res if k != (V2_HID, HEDGE_MULT)), key=lambda k: res[k]["central (1.08, 0.075)"])
    d = res[best]
    c1 = d["central (1.08, 0.075)"] <= -0.010
    c2 = all(d[k] <= 0 for k in ("centre 1.02", "centre 1.05", "centre 1.11", "spread 0.05", "spread 0.10"))
    c3 = d["curve 30% flatter"] <= -0.005
    say(f"   best grid pair under the central belief: ({best[0]:.3f}, {best[1]:.2f}), change {d['central (1.08, 0.075)']:+.4f}")
    say(f"   rule 1 (at least 0.010 better, central belief): {'met' if c1 else 'NOT met'}; rule 2 (not worse under any other belief): "
        f"{'met' if c2 else 'NOT met'}; rule 3 (at least 0.005 better with the flatter curve): {'met' if c3 else 'NOT met'}")
    say(f"   DECISION: {'CHANGE the pair' if (c1 and c2 and c3) else 'the pair stays as it is'}")
    # how far the belief alone moves the current pair
    say(f"   for scale: the belief about D's level alone moves the current pair's expected score between {min(cur.values()):.4f} and {max(cur.values()):.4f}")
    return best, d, (c1 and c2 and c3)


def main():
    lines = []
    say = say_to(lines)
    pub = public_scores()
    say("# Round 24: Saturday score prediction and the D-level grid (methods/r24_predict.py)")
    say(f"uploaded files with a public score: {len(pub)}")
    check_differences(say, pub)
    check_levels(say, pub)
    saturday(say)
    grid(say)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
