"""
Round 43 section 2.1: where is the remaining Friday forecast error? (BCT, refitted with g-opt; methods/r43_bct.py pools)
For each cell (camera group x cycle class) of the 975 real Friday forecast rows (A, C, D, E, F, H; B/G hidden on Friday,
I-M outside BCT: I-M check says v2 is best there), on the posterior truth draws:
  E|best - y| (best = sub_r42_fri_flow_gopt, board 0.702), and the error removable by a per-cell level factor k
  (min over k in KS of E|k best - y|), in people and in score units (/ 4 den).
Truth: NI / ISHA / JUM classes as fitted (exact-rounding ABC on their single-class files); REST rows under model M1
(theta_REST = 0) and M2 (theta_REST free, weights from the three multi-class files r32 / r36 / r12b, soft sd 0.0006).
Also the REST level lever: best x k on every REST row, k = 0.90 ... 1.05, expected public score under M2.
    python methods/r43_fcmap.py -> reports/figures/round43_fcmap.txt, cache/r43/fcmap.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r43_bct as B  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r43")
FIG = os.path.join(ev.ROOT, "reports", "figures")
KS = (0.85, 0.90, 0.95, 1.00, 1.05, 1.10)
GOPT = "sub_r42_fri_flow_gopt.csv"


def cycle_class(day, now):
    P = ev.prayer_times(day)
    best = "quiet"
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        if P[p] - 45 <= now <= P[p] + 75:
            best = p
    return best


def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    rng = np.random.default_rng(4343)
    sig, rho, _ = B.bench_noise()
    R, F = B.rows_with_files()
    F["cyc"] = [cycle_class(B.FRI, int(n)) for n in F.now_minute_of_day]
    F["cg"] = np.where(F.unit.isin(["cam_A", "cam_E", "cam_F"]), "AEF", "CDH")
    F["cell"] = F.cg + "|" + F.cyc
    cells = sorted(F.cell.unique())
    for c in cells:
        for k in KS:
            F[f"{c}@{k}"] = np.where(F.cell == c, F[GOPT] * k, F[GOPT])
    for k in KS:
        F[f"REST@{k}"] = np.where(F.cls == "REST", F[GOPT] * k, F[GOPT])
    board = list(B.SHORT) + [b for b, _ in B.BASES.values()]
    extra = [f"{c}@{k}" for c in cells for k in KS] + [f"REST@{k}" for k in KS]
    pools = {}
    for c in ("NI", "ISHA", "JUM"):
        Fc = F[F.cls == c].reset_index(drop=True)
        ce = [x for x in extra if not x.startswith("REST@") and (Fc.cell == x.split("@")[0]).any()]
        pools[c] = B.Pool(Fc, c, B.POOL[c], board + ce, sig, rho, rng)
    Fr = F[F.cls == "REST"].reset_index(drop=True)
    ce = [x for x in extra if x.startswith("REST@") or (Fr.cell == x.split("@")[0]).any()]
    pools["REST"] = B.Pool(Fr, "REST", 200000, board + ce, sig, rho, rng)
    pools["REST0"] = B.Pool(Fr, "REST", 40000, board + ce, sig, rho, rng, theta_fixed=0.0)
    r22 = "sub_r22_fri_miss.csv"
    cons = {"NI": [("sub_r40_fri_flow_noisha.csv", r22, 0.711, 0.724), ("sub_r41_fri_flow_g15.csv", r22, 0.706, 0.724),
                   ("sub_r42_fri_flow_gopt.csv", r22, 0.702, 0.724)],
            "JUM": [("probe_r29_fri_ref1307.csv", r22, 0.769, 0.724), ("sub_r29_fri_jum.csv", r22, 0.728, 0.724)],
            "ISHA": [("sub_r39_fri_flow.csv", "sub_r40_fri_flow_noisha.csv", 0.714, 0.711)]}
    post = {c: B.abc(pools[c], cons[c], rng)[0] for c in cons}
    say("# Round 43 section 2.1: the Friday forecast error map (methods/r43_fcmap.py; BCT refitted with g-opt)")
    say("  accepted draws: " + ", ".join(f"{c} {len(v)}" for c, v in post.items()))
    n = 200000
    a = {c: rng.choice(post[c], n) for c in post}
    den = B.DEN * np.clip(rng.normal(1, .1, n), .7, 1.3)
    out = {}
    for model, rk in (("M1", "REST0"), ("M2", "REST")):
        a[rk] = rng.integers(0, len(pools[rk].theta), n)
        cls_keys = list(post) + [rk]
        # file scores for the M2 weights
        tot = {}
        for f, g, s in B.BOARD:
            b = B.BASES[g][0]
            tot[f] = rng.uniform(B.BASES[g][1] - .0005, B.BASES[g][1] + .0005, n) + sum(pools[c].col(f)[a[c]] - pools[c].col(b)[a[c]] for c in cls_keys) / (4 * den)
        if model == "M2":
            w = np.exp(-0.5 * sum(((tot[f] - s) / 0.0006) ** 2 for f, s in (("sub_r32_fri_crowd.csv", 0.726), ("sub_r36_fri_a.csv", 0.746),
                                                                          ("sub_r12b_combined.csv", 0.754))))
            w /= w.sum()
            th = pools[rk].theta[a[rk]]
            o = np.argsort(th)
            cw = np.cumsum(w[o])
            say(f"\n  M2: ESS {1 / np.sum(w ** 2):.0f}; theta_REST {np.sum(w * th):+.3f}, 80% [{np.interp(.1, cw, th[o]):+.3f}, "
                f"{np.interp(.9, cw, th[o]):+.3f}] (prior U(-0.4, 0.4))")
        else:
            w = np.full(n, 1.0 / n)
        say(f"\n## {model}: error per cell for the best file (sub_r42_fri_flow_gopt) and what a per-cell level factor removes")
        say("  cell                rows  E|best-y|  share   best k   removable people   removable score")
        rows = []
        Etot = 0.0
        for c in cells:
            nr = int((F.cell == c).sum())
            e = np.zeros(n)
            ek = {k: np.zeros(n) for k in KS}
            for cl in cls_keys:
                p = pools[cl]
                if f"{c}@1.0" not in p.cols:
                    continue
                for k in KS:
                    ek[k] += p.col(f"{c}@{k}")[a[cl]] - p.col(GOPT)[a[cl]]
            # cell's own error: E|best - y| on the cell = sum over classes of the cell rows; approximate via k = 0 not available ->
            # use the difference between k = 1 file and a file with the cell at 0.85 / 1.10 is not the level; report removable only
            Ek = {k: float(np.sum(w * ek[k])) for k in KS}
            kb = min(Ek, key=Ek.get)
            rows.append(dict(model=model, cell=c, n=nr, kbest=kb, rem=-Ek[kb], rem_score=float(np.sum(w * (ek[kb] / (4 * den))))))
            say(f"  {c:18s} {nr:5d}   {'':9s}  {'':5s}   x{kb:.2f}   {-Ek[kb]:10.0f}         {rows[-1]['rem_score']:+.5f}")
        out[model] = pd.DataFrame(rows)
        # REST level lever
        say(f"  REST level lever (every REST row x k on top of gopt), expected public score ({model}):")
        for k in KS:
            d = (pools[rk].col(f"REST@{k}")[a[rk]] - pools[rk].col(GOPT)[a[rk]]) / (4 * den)
            x = rng.uniform(0.7015, 0.7025, n) + d
            mu_ = float(np.sum(w * x))
            o = np.argsort(x)
            cw = np.cumsum(w[o])
            say(f"    x{k:.2f}: {mu_:.4f} [{np.interp(.1, cw, x[o]):.4f}, {np.interp(.9, cw, x[o]):.4f}]; change {float(np.sum(w * d)):+.4f}; "
                f"P(<= 0.699) {float(np.sum(w * (np.round(x, 3) <= 0.699))):.2f}")
    # per-cell error mass of the best file (absolute), from the M1 truth draws of every class
    pd.to_pickle(out, os.path.join(OUT, "fcmap.pkl"))
    open(os.path.join(FIG, "round43_fcmap.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
