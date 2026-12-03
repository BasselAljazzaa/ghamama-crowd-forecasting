"""
Round 46 section 3: the Saturday D level belief (hidden and HF separately) and the expected best-of-two private score of
hidden-D level pairs, with the HF level fixed at each pick's HF-OG level.
Estimate families (relative to pick 1's hidden D = H6LVALL, and to v2's D HF = pick 1's HF before HF-OG):
  P  partner B with the test-week B/D ratio (methods/r46_partner.py)                 hidden 1.158, HF 1.122
  O  own-growth rule, full day (methods/hfog.py growth: D's Fri 18 / Fri 11 growth x the Saturday-Friday gap of A, C, E, F, H)
     over the file's own level / own-history (no shrinkage)
  A  A/E/F anchor chain (round 43 (b): mean of c = 1 and c = 1.068)                    hidden 1.197, HF = hidden / 1.034
  F  Friday 18 truth gap (round 43 (a/e): pick 1's method ran at 0.888, v2 at 0.819; v2 HF at 0.846)
  N  network anchor, corrected for its Sat 12 bias (round 43 (d))                     hidden 1.076, HF = hidden / 1.034
  (HF-OG itself is the shrunk, causal version of O on the HF rows; not counted twice.)
Weights: P and O together 2 (the board confirmed the own-growth level for Friday B/G HF: HF-OG 0.696 vs 0.702, and the B
factor 0.9274 for Friday hidden B), A 1, F 1, N 0.5. Belief log r ~ N(weighted mean, sd), sd = weighted between-family sd
combined with the round-43 within-family 80% half-width (0.129 -> sd 0.10) / sqrt(5); hidden / HF correlation 0.8.
Score: (f_hid(k_h / r_h) + f_hf(k_f / r_f)) / 4, curves from Fri 18 truth (round 43, cache/r43/dlevel.pkl); private = the
better of the two picks (D parts only).
    python methods/r46_dpair.py -> reports/figures/round46_dpair.txt, cache/r46/dpair.pkl
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import hfog as HG  # noqa: E402

def own_growth_level(values, kind):
    D = HG.data(); h = D.holes
    z = h[(h.day == "2026-09-19") & (h.unit == "cam_D") & (h.kind == kind)]
    eg_fri = HG.growth("2026-09-18", "cam_D", D.rel["2026-09-18"])
    gap = np.median([np.log(HG.growth("2026-09-19", Y, D.rel["2026-09-19"])) - np.log(HG.growth("2026-09-18", Y, D.rel["2026-09-18"]))
                     for Y in HG.GAPCAMS])
    EG = eg_fri * np.exp(gap)
    hst = HG.own_hist("2026-09-19", "cam_D", z.minute_of_day.values)
    v = values.reindex(z.id).values
    ok = np.isfinite(hst)
    return EG / (v[ok].sum() / hst[ok].sum()), EG, gap

def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    rd = lambda f: pd.read_csv(os.path.join("submissions", f)).set_index("id").people
    p1_44 = rd("sub_r44_final_pick1.csv")
    PT = pd.read_pickle(os.path.join("cache", "r46", "partner.pkl"))["out"]
    Oh, EG, gap = own_growth_level(p1_44, "hidden")
    Of, _, _ = own_growth_level(p1_44, "hidden-future")
    v2_over_p1 = 7056.0 / 6824.0
    fam_h = {"P partner (test-week B/D)": PT[("hidden", "r44 pick 1 (no HF-OG)")][1], "O own growth (full day)": Oh,
             "A A/E/F chain": 1.197, "F Fri 18 gap": float(np.sqrt(1 / 0.888 * 1.263)), "N network (bias-corrected)": 1.076}
    fam_f = {"P partner (test-week B/D)": PT[("hidden-future", "r44 pick 1 (no HF-OG)")][1], "O own growth (full day)": Of,
             "A A/E/F chain": 1.197 / v2_over_p1, "F Fri 18 gap": 1 / 0.846, "N network (bias-corrected)": 1.076 / v2_over_p1}
    W = {"P": 1.0, "O": 1.0, "A": 1.0, "F": 1.0, "N": 0.5}
    say("# Round 46 section 3: Saturday D level belief and the hidden-D pair (methods/r46_dpair.py)")
    say(f"  own-growth rule: D growth Fri18/Fri11 {HG.growth('2026-09-18', 'cam_D', HG.data().rel['2026-09-18']):.3f}, Sat-Fri gap {gap:+.3f} -> expected "
        f"Saturday growth {EG:.3f}")
    bel = {}
    for nm, fam in (("hidden", fam_h), ("HF", fam_f)):
        lg = np.log(np.array(list(fam.values())))
        w = np.array([W[k[0]] for k in fam])
        mu = float(np.sum(w * lg) / w.sum())
        sdb = float(np.sqrt(np.sum(w * (lg - mu) ** 2) / w.sum()))
        sd = float(np.sqrt(sdb ** 2 + (0.129 / 1.2816) ** 2 / len(lg)))
        bel[nm] = (mu, sd)
        say(f"\n  {nm}: " + "; ".join(f"{k} x{v:.3f}" for k, v in fam.items()))
        say(f"    belief: centre x{np.exp(mu):.3f}, between-family sd {sdb:.3f}, total sd {sd:.3f}, 80% [{np.exp(mu - 1.2816 * sd):.3f}, "
            f"{np.exp(mu + 1.2816 * sd):.3f}]  (relative to {'pick 1 hidden' if nm == 'hidden' else 'v2 HF = pick 1 HF before HF-OG'})")
    cur = pd.read_pickle(os.path.join("cache", "r43", "dlevel.pkl"))["r1"]["cur"]
    def ext(col, x):
        x = np.asarray(x, float)
        xs, ys = cur.L.values, cur[col].values
        y = np.interp(np.clip(x, xs[0], xs[-1]), xs, ys)
        lo = x < xs[0]; hi = x > xs[-1]
        y = np.where(lo, ys[0] + (xs[0] - x) * (ys[0] - ys[1]) / (xs[1] - xs[0]), y)
        return np.where(hi, ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]), y)
    rng = np.random.default_rng(46)
    n = 200000
    z1 = rng.standard_normal(n); z2 = 0.8 * z1 + 0.6 * rng.standard_normal(n)
    rh = np.exp(bel["hidden"][0] + bel["hidden"][1] * z1)
    rf = np.exp(bel["HF"][0] + bel["HF"][1] * z2)
    hf1, hf2 = rd("sub_r46_pick1_final.csv"), rd("sub_r46_pick2_final.csv")
    h = HG.data().holes
    ids = h.id[(h.day == "2026-09-19") & (h.unit == "cam_D") & (h.kind == "hidden-future")].values
    v2 = rd("submission_v2.csv")
    kf1, kf2 = hf1.reindex(ids).sum() / v2.reindex(ids).sum(), hf2.reindex(ids).sum() / v2.reindex(ids).sum()
    say(f"\n  HF level fixed at HF-OG: pick 1 x{kf1:.3f}, pick 2 x{kf2:.3f} of v2's D HF (3,855 -> {hf1.reindex(ids).sum():.0f} / {hf2.reindex(ids).sum():.0f})")
    def sc(kh, kf):
        return (ext("hid_LV", kh / rh) + ext("hf", kf / rf)) / 4
    today = np.minimum(sc(1.0, kf1), sc(1.106, kf2))
    say("\n  hidden-D pair (x pick 1's H6LVALL level): best-of-two change vs today's pair (1.00 / 1.106) [10%, 90%]; P(better); each pick alone vs today's pick 1")
    rows = []
    pairs = [(1.00, 1.106), (1.06, 1.106), (1.06, 1.16), (1.00, 1.16), (1.106, 1.20)]
    grid = np.round(np.arange(0.96, 1.32, 0.02), 3)
    best = min(((a, b) for a in grid for b in grid if b > a), key=lambda q: np.mean(np.minimum(sc(q[0], kf1), sc(q[1], kf2))))
    single = min(grid, key=lambda a: np.mean(sc(a, kf1)))
    for a, b in pairs + [best]:
        x = np.minimum(sc(a, kf1), sc(b, kf2)) - today
        r = dict(p1=a, p2=b, mean=float(x.mean()), q10=float(np.percentile(x, 10)), q90=float(np.percentile(x, 90)),
                 pbetter=float((x < 0).mean()), a1=float(np.mean(sc(a, kf1) - sc(1.0, kf1))), a2=float(np.mean(sc(b, kf2) - sc(1.0, kf1))),
                 abs10=float(np.percentile(np.minimum(sc(a, kf1), sc(b, kf2)), 10)), abs90=float(np.percentile(np.minimum(sc(a, kf1), sc(b, kf2)), 90)))
        rows.append(r)
        say(f"    x{a:.3f} / x{b:.3f}: {r['mean']:+.4f} [{r['q10']:+.4f}, {r['q90']:+.4f}]; P(better) {r['pbetter']:.2f}; pick 1 alone {r['a1']:+.4f}, "
            f"pick 2 alone {r['a2']:+.4f}; D part of the private score (hid + HF)/4, best of two: 10% {r['abs10']:.4f}, 90% {r['abs90']:.4f}"
            + ("   <- optimum (grid 0.96-1.30)" if (a, b) == best else ""))
    say(f"  best single level (pick 1 alone, HF-OG HF): x{single:.2f}")
    # robustness: belief centre +-0.05
    say("  robustness of the optimum to the belief centre (hidden and HF centres shifted together):")
    for sh in (-0.05, 0.0, 0.05):
        rh_s, rf_s = rh * np.exp(sh), rf * np.exp(sh)
        def sc2(kh, kf):
            return (ext("hid_LV", kh / rh_s) + ext("hf", kf / rf_s)) / 4
        bb = min(((a, b) for a in grid for b in grid if b > a), key=lambda q: np.mean(np.minimum(sc2(q[0], kf1), sc2(q[1], kf2))))
        t0 = np.minimum(sc2(1.0, kf1), sc2(1.106, kf2))
        say(f"    centre x{np.exp(sh):.3f}: optimum x{bb[0]:.2f} / x{bb[1]:.2f} ({np.mean(np.minimum(sc2(*[bb[0], kf1]), sc2(bb[1], kf2)) - t0):+.4f} vs today); "
            + "; ".join(f"{a:.2f}/{b:.3f} {np.mean(np.minimum(sc2(a, kf1), sc2(b, kf2)) - t0):+.4f}" for a, b in pairs[1:]))
    pd.to_pickle(dict(bel=bel, fam_h=fam_h, fam_f=fam_f, rows=pd.DataFrame(rows), best=best, kf=(kf1, kf2)), os.path.join("cache", "r46", "dpair.pkl"))
    open(os.path.join("reports", "figures", "round46_dpair.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
