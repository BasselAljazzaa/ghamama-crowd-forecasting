"""
Round 43 addendum section 2.3: expected private change of D-level choices for the two Saturday picks.
Inputs: cache/r43/dlevel.pkl (Part 1 curves on Fri 18 truth; Part 2 estimates for Sat 19 relative to pick 1).
Belief on r = true Sat 19 D level / pick 1's hidden-D level: log-normal; centre = log-mean of four estimate families
  (b) A/E/F anchor (mean of c = 1 and x c_share week 2), (c) B anchor x growth gap, (d) network anchor corrected by its
  Sat 12 backtest bias, (a/e) own-method / v2 gap on Fri 18; spread = between-family sd combined with the mean within-family
  80% half-width (over blocks).
HF: pick 1's Saturday HF-D = v2's; v2's hidden D on Sat 19 is x(v2/pick1) of pick 1, so r_HF = r x pick1_hid / v2_hid.
Score of a choice (k_hid, k_hf relative to pick 1's hidden / HF D): (f_hid(k_hid / r) + f_hf(k_hf / r_HF)) / 4, f = Part 1
  curves (LV shape for hidden, v2 for HF), interpolated in L; constant pieces cancel in every difference.
    python methods/r43_dstake.py -> reports/figures/round43_dstake.txt, cache/r43/dstake.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r43")
FIG = os.path.join(ev.ROOT, "reports", "figures")


def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    D = pd.read_pickle(os.path.join(OUT, "dlevel.pkl"))
    cur = D["r1"]["cur"]
    res = D["res"]["corrections week 2, anchor A+E+F"][0]
    fh = lambda x: np.interp(x, cur.L.values, cur.hid_LV.values, left=np.nan, right=np.nan)  # noqa: E731
    ff = lambda x: np.interp(x, cur.L.values, cur.hf.values, left=np.nan, right=np.nan)  # noqa: E731
    # extend the curves beyond [0.70, 1.30] linearly (only reached in far tails)
    def ext(f, x):
        x = np.asarray(x, float)
        y = f(np.clip(x, 0.70, 1.30))
        lo, hi = x < 0.70, x > 1.30
        y = np.where(lo, f(0.70) + (0.70 - x) * (f(0.70) - f(0.725)) / 0.025, y)
        y = np.where(hi, f(1.30) + (x - 1.30) * (f(1.30) - f(1.275)) / 0.025, y)
        return y
    v2_over_p1 = 7056.0 / 6824.0          # Sat 19 hidden D: v2 / pick 1 (round43_dlevel.txt)
    p2_hid, p2_hf = 7550.0 / 6824.0, 4132.0 / 3855.0
    fam = {"(b) A/E/F anchor": np.sqrt(res["b1"][0] * res["bc"][0]),
           "(c) B anchor x growth gap": res["c"][0],
           "(d) network anchor / (1 - 0.083)": np.sqrt(res["d1"][0] * res["dc"][0]) / (1 - 0.083),
           "(a/e) Fri 18 gap (own method 1.126, v2 1.263)": np.sqrt(1 / D["r1"]["lev"]["LV"] * 1.263)}
    half = np.mean([np.log(res[c][2] / res[c][0]) for c in ("b1", "bc", "c", "d1", "dc")])
    lg = np.log(list(fam.values()))
    mu, sd_b = lg.mean(), lg.std(ddof=1)
    sd = np.sqrt(sd_b ** 2 + (half / 1.2816) ** 2 / len(lg))
    say("# Round 43 addendum 2.3: expected private change of the D level choices (methods/r43_dstake.py)")
    for k, v in fam.items():
        say(f"  {k:48s}: x{v:.3f} of pick 1")
    say(f"  belief r = truth / pick 1: centre x{np.exp(mu):.3f}; between-family sd {sd_b:.3f}, within half-width {half:.3f} -> sd {sd:.3f}; "
        f"80% [{np.exp(mu - 1.2816 * sd):.3f}, {np.exp(mu + 1.2816 * sd):.3f}]")
    rng = np.random.default_rng(431)
    KH = np.round(np.arange(0.95, 1.351, 0.01), 3)
    KF = np.round(np.arange(0.90, 1.301, 0.01), 3)
    for tag, s_ in (("main", sd), ("wide x1.5", 1.5 * sd)):
        r = np.exp(rng.normal(mu, s_, 40000))
        rhf = r / v2_over_p1
        H = np.stack([ext(fh, k / r) for k in KH]) / 4          # (len KH, n) hidden part of the score
        F = np.stack([ext(ff, k / rhf) for k in KF]) / 4        # (len KF, n) HF part
        ih = lambda k: int(np.argmin(np.abs(KH - k)))  # noqa: E731
        jf = lambda k: int(np.argmin(np.abs(KF - k)))  # noqa: E731
        def sc(kh, kf):
            return H[ih(kh)] + F[jf(kf)]
        base1 = sc(1.0, 1.0)
        base2 = sc(p2_hid, p2_hf)
        today = np.minimum(base1, base2)
        say(f"\n## belief {tag} (sd {s_:.3f}); hidden and HF D factors separate (relative to pick 1's hidden / HF D on Sat 19)")
        say(f"  today: pick 2 (hidden x{p2_hid:.3f}, HF x{p2_hf:.3f}) - pick 1 = {np.mean(base2 - base1):+.4f}; P(pick 2 better) "
            f"{(base2 < base1).mean():.2f}")
        Eh, Ef = H.mean(1), F.mean(1)
        kh_opt, kf_opt = float(KH[np.argmin(Eh)]), float(KF[np.argmin(Ef)])
        say("  E change of one pick vs today's pick 1, hidden factor (HF at 1.00) | HF factor (hidden at 1.00):")
        for k in (1.00, 1.03, 1.05, 1.07, 1.10, 1.134, 1.15, 1.20, 1.25):
            dh = H[ih(k)] - H[ih(1.0)]
            line = f"    x{k:.3f}: hidden {dh.mean():+.4f} [{np.percentile(dh, 10):+.4f}, {np.percentile(dh, 90):+.4f}]"
            if KF.min() <= k <= KF.max():
                df_ = F[jf(k)] - F[jf(1.0)]
                line += f" | HF {df_.mean():+.4f} [{np.percentile(df_, 10):+.4f}, {np.percentile(df_, 90):+.4f}]"
            say(line)
        say(f"  E-optimal single pick: hidden x{kh_opt:.2f}, HF x{kf_opt:.2f}: {np.mean(sc(kh_opt, kf_opt) - base1):+.4f} vs pick 1 today, "
            f"{np.mean(sc(kh_opt, kf_opt) - base2):+.4f} vs pick 2 today")
        cen, cen_f = float(np.exp(mu)), float(np.exp(mu)) / v2_over_p1
        q75, q90 = float(np.exp(mu + 0.6745 * s_)), float(np.exp(mu + 1.2816 * s_))
        props = {"pick 1 at the centre (hid x%.3f, HF x%.3f)" % (cen, max(1.0, cen_f)): (cen, max(1.0, cen_f)),
                 "pick 2 at the 75th pct (hid x%.3f, HF x%.3f)" % (q75, q75 / v2_over_p1): (q75, q75 / v2_over_p1),
                 "pick 2 at the 90th pct (hid x%.3f, HF x%.3f)" % (q90, q90 / v2_over_p1): (q90, q90 / v2_over_p1)}
        say("  my proposal as written (level = the belief's centre / upper half; HF = the same truth level, i.e. / v2-over-pick-1):")
        for nm, (a_, b_) in props.items():
            x = sc(a_, b_)
            say(f"    {nm}: {np.mean(x - base1):+.4f} vs pick 1 today [{np.percentile(x - base1, 10):+.4f}, {np.percentile(x - base1, 90):+.4f}]")
        # best pair (private = the better pick): coordinate search on (kh1, kf1, kh2, kf2)
        def emin(p1, p2):
            return float(np.mean(np.minimum(sc(*p1), sc(*p2)) - today))
        p1, p2 = (kh_opt, kf_opt), (min(KH.max(), round(q75, 2)), min(KF.max(), round(q75 / v2_over_p1, 2)))
        for _ in range(4):
            c2 = [(a_, b_) for a_ in KH[::2] for b_ in KF[::2]]
            p2 = min(c2, key=lambda q: emin(p1, q))
            p1 = min(c2, key=lambda q: emin(q, p2))
        lo_, hi_ = sorted([p1, p2])
        say(f"  best pair for E[better of the two] (D parts only): low pick hidden x{lo_[0]:.2f} / HF x{lo_[1]:.2f}, high pick hidden "
            f"x{hi_[0]:.2f} / HF x{hi_[1]:.2f}: E[min] {emin(p1, p2):+.4f} vs today's pair; P(better) "
            f"{(np.minimum(sc(*p1), sc(*p2)) < today).mean():.2f}")
        for nm, (q1, q2) in {"today's pair": ((1.0, 1.0), (p2_hid, p2_hf)),
                             "pick 1 at the E-optimum, pick 2 today": ((kh_opt, kf_opt), (p2_hid, p2_hf)),
                             "pick 1 E-optimum, pick 2 the 75th pct": ((kh_opt, kf_opt), (q75, q75 / v2_over_p1)),
                             "pick 1 E-optimum, pick 2 the 90th pct": ((kh_opt, kf_opt), (q90, min(KF.max(), q90 / v2_over_p1))),
                             "centre + 75th pct": ((cen, max(1.0, cen_f)), (q75, q75 / v2_over_p1)),
                             "centre + 90th pct": ((cen, max(1.0, cen_f)), (q90, min(KF.max(), q90 / v2_over_p1)))}.items():
            say(f"    {nm:40s}: E[min] {emin(q1, q2):+.4f}; pick 1 alone {np.mean(sc(*q1) - base1):+.4f}, pick 2 alone "
                f"{np.mean(sc(*q2) - base1):+.4f} (vs pick 1 today)")
        if tag == "main":
            out = dict(mu=mu, sd=sd, fam=fam, kh_opt=kh_opt, kf_opt=kf_opt, cen=cen, q75=q75, q90=q90, pair=(p1, p2),
                       Eh=dict(zip(KH, Eh)), Ef=dict(zip(KF, Ef)))
    pd.to_pickle(out, os.path.join(OUT, "dstake.pkl"))
    open(os.path.join(FIG, "round43_dstake.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
