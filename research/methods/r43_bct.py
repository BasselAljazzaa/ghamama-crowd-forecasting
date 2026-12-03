"""
Round 43 (made from r42_bct.py; adds sub_r42_fri_flow_gopt 0.702 to the NI class). Round 42 section 2: the board-calibrated truth model (BCT) refitted on EVERY Friday forecast-kind board result, validated
leave-one-file-out (LOFO), then the dose-response of the F1 gain (g-opt).

Truth on the 975 real Friday forecast rows (A, C, D, E, F, H):  y = v2 x exp(theta_c x_row + eps)
  classes c: NI (F1 rows of the non-Isha cycles, x = F1's log move m1), ISHA (F1 rows of the 20:25 cycle, x = m1),
             JUM (the 13:07 cycle, 90 rows, x = 1), REST (every other row, x = 1; model M1 fixes theta_REST = 0)
  eps = sigma[grp, hb] x s_c (sqrt(rho_grp) z_cycle + sqrt(1 - rho_grp) z_row), grp = A/E/F after phase or other,
        sigma / rho from the test-week benches (T, TL, TW, TWX), s_c ~ U(0.75, 1.25) per class
  den = sum |ref - y| over the same rows (computed from the draw, not fixed)
Board evidence (every file differs from its base on Friday forecast rows only; checked): base sub_r22_fri_miss 0.724 for
  probe_r29_fri_ref1307 0.769, sub_r29_fri_jum 0.728, sub_r32_fri_crowd 0.726, sub_r36_fri_a 0.746, sub_r39_fri_flow 0.714,
  sub_r40_fri_flow_noisha 0.711, sub_r41_fri_flow_g15 0.706; base probe_r11_lvcl_fri 0.750 for sub_r12b_combined 0.754.
  Likelihood: the base's true score s0 ~ U(its rounding cell); each file's true score s0 + dE / (4 den) ~ N(board, 0.00035)
  (0.00029 = sd of a rounding cell, plus 0.0002 model jitter).
Fit: per-class prior pools (theta, s_c, eps), importance-resampled on the single-class files, then random combinations
  weighted by the exact likelihood of all included files (multi-class files and the exact den). Same truth realisation is
  then used to score new files (as in round 41). Saturday: same theta, fresh eps (no Saturday board evidence).
    python methods/r42_bct.py -> reports/figures/round42_bct.txt, cache/r42/bct.pkl
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r40_eval as E40  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r43")
FIG = os.path.join(ev.ROOT, "reports", "figures")
SUB = os.path.join(ev.ROOT, "submissions")
FRI, SAT = "2026-09-18", "2026-09-19"
BOARD = [("probe_r29_fri_ref1307.csv", "A", 0.769), ("sub_r29_fri_jum.csv", "A", 0.728), ("sub_r32_fri_crowd.csv", "A", 0.726),
         ("sub_r36_fri_a.csv", "A", 0.746), ("sub_r39_fri_flow.csv", "A", 0.714), ("sub_r40_fri_flow_noisha.csv", "A", 0.711),
         ("sub_r41_fri_flow_g15.csv", "A", 0.706), ("sub_r12b_combined.csv", "B", 0.754),
         ("sub_r42_fri_flow_gopt.csv", "A", 0.702)]
BASES = {"A": ("sub_r22_fri_miss.csv", 0.724), "B": ("probe_r11_lvcl_fri.csv", 0.750)}
SHORT = {"probe_r29_fri_ref1307.csv": "ref1307", "sub_r29_fri_jum.csv": "r29jum", "sub_r32_fri_crowd.csv": "r32",
         "sub_r36_fri_a.csv": "r36", "sub_r39_fri_flow.csv": "r39", "sub_r40_fri_flow_noisha.csv": "noisha",
         "sub_r41_fri_flow_g15.csv": "g15", "sub_r12b_combined.csv": "r12b", "sub_r42_fri_flow_gopt.csv": "gopt"}
MULTS = (0.0, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
CLASSES = ("NI", "ISHA", "JUM", "REST")
PRIOR = {"NI": (-2.0, 10.0), "ISHA": (-5.0, 7.0), "JUM": (-1.0, 1.0), "REST": (-0.4, 0.4)}
POOL = {"NI": 1000000, "ISHA": 200000, "JUM": 600000, "REST": 100000}
SD_OBS = 0.00035
SEED = 42
FIG_NAME, PKL_NAME = "round43_bct.txt", "bct.pkl"


def bench_noise():
    rows = []
    for b in ("T", "TL", "TW", "TWX"):
        q = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r41", f"bench_{b}.pkl"))
        q = q[q.kind == "forecast"] if "kind" in q else q
        g = np.where((q.phase.values == "after") & q.unit.isin(F1M.UP).values, "AEF", "OTH")
        r = np.log((q.y.values + 0.5) / (q.v2.values + 0.5))
        rows.append(pd.DataFrame(dict(cyc=b + q.cyc.astype(str).values, hb=q.hb.values, grp=g, r=r)))
    D = pd.concat(rows, ignore_index=True)
    sig = D.groupby(["grp", "hb"]).r.std().to_dict()
    rho = {}
    for g, q in D.groupby("grp"):
        cm = q.groupby("cyc").r.transform("mean")
        rho[g] = float(np.var(cm) / np.var(q.r))
    return sig, rho, D


def rows_with_files():
    R = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r41", "real_rows.pkl"))
    R["cls"] = R.cls.replace({"-": "REST"})
    R["grp"] = np.where((R.phase == "after") & R.unit.isin(F1M.UP), "AEF", "OTH")
    for m in MULTS:
        R[f"m{m}"] = np.round(E40.real_pred(R, {k: m * v for k, v in F1M.F1_GAINS.items()}, skip_isha=True, skip_nows=(787,)), 3)
    F = R[R.day == FRI].reset_index(drop=True)
    for f in list(SHORT) + [b for b, _ in BASES.values()]:
        p = pd.read_csv(os.path.join(SUB, f)).set_index("id").people
        F[f] = p.reindex(F.id).values
        assert np.isfinite(F[f]).all()
    return R, F


class Pool:
    """prior draws of one class: theta, scale, and per-column sums of |pred - y| on that class's rows (+ den part)."""

    def __init__(self, Fc, cls, n, cols, sig, rho, rng, theta_fixed=None, chunk=20000):
        x = Fc.m1.values if cls in ("NI", "ISHA") else np.ones(len(Fc))
        sr = np.array([sig[(g, h)] for g, h in zip(Fc.grp, Fc.hb)])
        rr = np.array([rho[g] for g in Fc.grp])
        key = pd.factorize(Fc.now_minute_of_day.astype(str) + Fc.grp)[0]
        P = Fc[cols].values.T
        lo, hi = PRIOR[cls]
        self.theta = np.full(n, theta_fixed) if theta_fixed is not None else rng.uniform(lo, hi, n)
        self.s = rng.uniform(0.75, 1.25, n)
        self.E = np.zeros((n, len(cols)))
        self.den = np.zeros(n)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            k = b - a
            zc = rng.standard_normal((k, key.max() + 1))[:, key]
            zr = rng.standard_normal((k, len(Fc)))
            eps = sr[None] * self.s[a:b, None] * (np.sqrt(rr)[None] * zc + np.sqrt(1 - rr)[None] * zr)
            y = Fc.v2.values[None] * np.exp(self.theta[a:b, None] * x[None] + eps)
            self.den[a:b] = np.abs(Fc.ref.values[None] - y).sum(1)
            for j in range(len(cols)):
                self.E[a:b, j] = np.abs(P[j][None] - y).sum(1)
        self.cols = list(cols)

    def col(self, c):
        return self.E[:, self.cols.index(c)]


DEN = 23127.0          # real Friday forecast denominator incl. cam_I..M (scored, addendum 2): A-H 20,588 (round 39: TW ref error
                       # per person 0.1607 x v2 sum) + I-M 2,539 (I-M check: 0.1518 per person x 16,726)
DEN_SAT = 19879.0      # Saturday: A-H 17,687 + I-M 0.1810 x 12,111 = 2,192


def abc(p, cons, rng, n_base=None):
    """exact-rounding ABC on one class pool. cons = list of (new_col, base_col, board_new, board_base_cell);
    the base's true score s0 ~ U(its cell) (one s0 per draw, shared by the constraints with the same base cell), each new
    file's true score s0 + dE / (4 den) + N(0, 0.0002) must round to its board score. den ~ N(20,588, 10%)."""
    n = len(p.theta)
    den = DEN * np.clip(rng.normal(1, 0.10, n), 0.7, 1.3)
    s0 = {}
    ok = np.ones(n, bool)
    sc = {}
    for new, base, obs, cell in cons:
        if cell not in s0:
            s0[cell] = rng.uniform(cell - 0.0005, cell + 0.0005, n)
        s = s0[cell] + (p.col(new) - p.col(base)) / (4 * den)
        sc[new] = s
        ok &= np.abs(s + rng.normal(0, 0.0002, n) - obs) <= 0.0005
    return np.flatnonzero(ok), den, s0


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(np.interp(q, c, x[o]))


def summ(D, key):
    x, w = D[key], D["w"]
    return float((x * w).sum()), wq(x, w, 0.1), wq(x, w, 0.9)


def p_round(D, key, obs):
    x, w = D[key], D["w"]
    return float(w[np.abs(x - obs) <= 0.0005].sum())


def saturday(R, pools, D, sig, rho, rng, n=20000):
    """Saturday score change of each gain multiple vs noIsha (m = 1), theta from the Friday posterior, fresh eps."""
    S = R[R.day == SAT].reset_index(drop=True)
    sel = rng.choice(len(D["w"]), n, p=D["w"])
    th = {c: pools[c].theta[D[f"i{c}"][sel]] for c in pools}
    sm = {c: pools[c].s[D[f"i{c}"][sel]] for c in pools}
    x = np.where(S.cls.isin(["NI", "ISHA"]), S.m1.values, 1.0)
    sr = np.array([sig[(g, h)] for g, h in zip(S.grp, S.hb)])
    rr = np.array([rho[g] for g in S.grp])
    key = pd.factorize(S.now_minute_of_day.astype(str) + S.grp + S.cls)[0]
    TH = np.zeros((n, len(S)))
    SC = np.zeros((n, len(S)))
    for c in CLASSES:
        m = (S.cls == c).values
        if m.any():
            TH[:, m] = th[c][:, None]
            SC[:, m] = sm[c][:, None]
    out = {m: np.zeros(n) for m in MULTS}
    for a in range(0, n, 5000):
        b = min(n, a + 5000)
        zc = rng.standard_normal((b - a, key.max() + 1))[:, key]
        zr = rng.standard_normal((b - a, len(S)))
        eps = sr[None] * SC[a:b] * (np.sqrt(rr)[None] * zc + np.sqrt(1 - rr)[None] * zr)
        y = S.v2.values[None] * np.exp(TH[a:b] * x[None] + eps)
        den = np.abs(S.ref.values[None] - y).sum(1)
        e1 = np.abs(S["m1.0"].values[None] - y).sum(1)
        for mm in MULTS:
            out[mm][a:b] = (np.abs(S[f"m{mm}"].values[None] - y).sum(1) - e1) / (4 * den)
    return out, S


def q80(x):
    return float(np.mean(x)), float(np.percentile(x, 10)), float(np.percentile(x, 90))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    rng = np.random.default_rng(SEED)
    sig, rho, _ = bench_noise()
    R, F = rows_with_files()
    say("# Round 43: BCT refitted with the g-opt board point 0.702 (methods/r43_bct.py, made from r42_bct.py by tmp/r43_make_bct.py)")
    say("  noise (test-week benches T/TL/TW/TWX, forecast rows, log((y+.5)/(v2+.5))): "
        + "; ".join(f"{g} {h} {v:.3f}" for (g, h), v in sorted(sig.items())) + f"; rho AEF {rho['AEF']:.2f}, other {rho['OTH']:.2f}")
    say(f"  Friday rows per class {F.cls.value_counts().to_dict()}")
    for f in SHORT:
        b = BASES[[g for ff, g, _ in BOARD if ff == f][0]][0]
        a = np.abs(F[f] - F[b])
        say(f"    {SHORT[f]:8s}: changes {int((a > 1e-9).sum())} rows, |change| {a.sum():.0f}, net {(F[f] - F[b]).sum():+.0f}; by class "
            + str(F.assign(a=a)[a > 1e-9].groupby("cls").a.sum().round(0).to_dict()))
    cols = list(SHORT) + [b for b, _ in BASES.values()] + [f"m{m}" for m in MULTS]
    pools = {c: Pool(F[F.cls == c].reset_index(drop=True), c, POOL[c], cols, sig, rho, rng) for c in ("NI", "ISHA", "JUM")}
    pools["REST0"] = Pool(F[F.cls == "REST"].reset_index(drop=True), "REST", 40000, cols, sig, rho, rng, theta_fixed=0.0)
    pools["REST"] = Pool(F[F.cls == "REST"].reset_index(drop=True), "REST", POOL["REST"], cols, sig, rho, rng)
    # ISHA rows under the NI theta (shared-theta variant, used for the r39 LOFO): same eps law, theta from the NI posterior
    say(f"  prior pools built ({time.time() - t0:.0f} s): " + ", ".join(f"{c} {len(p.theta)}" for c, p in pools.items()))
    r22 = "sub_r22_fri_miss.csv"
    NIc = {"noisha": ("sub_r40_fri_flow_noisha.csv", r22, 0.711, 0.724), "g15": ("sub_r41_fri_flow_g15.csv", r22, 0.706, 0.724),
           "gopt": ("sub_r42_fri_flow_gopt.csv", r22, 0.702, 0.724)}
    JUc = {"ref1307": ("probe_r29_fri_ref1307.csv", r22, 0.769, 0.724), "r29jum": ("sub_r29_fri_jum.csv", r22, 0.728, 0.724)}
    post, lofo = {}, []

    def fit(c, cons):
        ii, den, s0 = abc(pools[c], cons, rng)
        return dict(i=ii, den=den[ii], s0={k: v[ii] for k, v in s0.items()})

    def pred_same(c, P, new, base, cell):
        """score of `new` (vs `base`, whose true score is P's s0 for `cell`) on P's accepted truth draws"""
        p = pools[c]
        return P["s0"][cell] + (p.col(new)[P["i"]] - p.col(base)[P["i"]]) / (4 * P["den"])

    def rec(name, board, x, how):
        mu, lo, hi = q80(x)
        pr = float((np.abs(x - board) <= 0.0005).mean())
        lofo.append(dict(file=name, board=board, pred=mu, lo=lo, hi=hi, inside=bool(lo <= board <= hi), p_obs=pr, err=mu - board,
                         n=len(x), how=how))
        say(f"    {name:8s} board {board:.3f}: predicted {mu:.4f} [{lo:.4f}, {hi:.4f}] {'IN ' if lo <= board <= hi else 'OUT'}; "
            f"P(rounds to board) {pr:.2f}; error {mu - board:+.4f}; n {len(x)}  ({how})")

    say("\n## 1. Fits per class (exact-rounding ABC; theta = 1: truth centred on F1; 0: on v2)")
    post["NI"] = fit("NI", list(NIc.values()))
    post["NI_noisha"] = fit("NI", [NIc["noisha"]])
    post["NI_ng"] = fit("NI", [NIc["noisha"], NIc["g15"]])
    post["NI_no"] = fit("NI", [NIc["noisha"], NIc["gopt"]])
    post["NI_go"] = fit("NI", [NIc["g15"], NIc["gopt"]])
    post["JUM"] = fit("JUM", list(JUc.values()))
    post["JUM_ref"] = fit("JUM", [JUc["ref1307"]])
    post["JUM_r29"] = fit("JUM", [JUc["r29jum"]])
    post["ISHA"] = fit("ISHA", [("sub_r39_fri_flow.csv", "sub_r40_fri_flow_noisha.csv", 0.714, 0.711)])
    for k, P in post.items():
        c = k.split("_")[0]
        th = pools[c].theta[P["i"]]
        if len(th):
            say(f"  {k:10s}: kept {len(th):6d} of {len(pools[c].theta)}; theta {th.mean():+.2f} [{np.percentile(th, 10):+.2f}, "
                f"{np.percentile(th, 90):+.2f}]")
    say("\n## 2. Leave-one-file-out: each board file predicted by a fit that never saw it")
    rec("gopt", 0.702, pred_same("NI", post["NI_ng"], *NIc["gopt"][:2], 0.724), "NI fit on noisha + g15 (= round 42)")
    rec("g15", 0.706, pred_same("NI", post["NI_no"], *NIc["g15"][:2], 0.724), "NI fit on noisha + gopt")
    rec("noisha", 0.711, pred_same("NI", post["NI_go"], *NIc["noisha"][:2], 0.724), "NI fit on g15 + gopt")
    rec("r29jum", 0.728, pred_same("JUM", post["JUM_ref"], *JUc["r29jum"][:2], 0.724), "JUM fit on ref1307 only")
    rec("ref1307", 0.769, pred_same("JUM", post["JUM_r29"], *JUc["ref1307"][:2], 0.724), "JUM fit on r29jum only")
    # r39 under a shared theta: ISHA rows simulated with theta drawn from the NI posterior (fresh eps)
    PI = pools["ISHA"]
    thN = pools["NI"].theta[post["NI"]["i"]]
    near = np.abs(PI.theta[None, :2000] - thN[:, None]) if False else None  # noqa: F841
    order = np.argsort(PI.theta)
    j = order[np.clip(np.searchsorted(PI.theta[order], thN), 0, len(order) - 1)]
    s_noi = rng.uniform(0.7105, 0.7115, len(j))
    x = s_noi + (PI.col("sub_r39_fri_flow.csv")[j] - PI.col("sub_r40_fri_flow_noisha.csv")[j]) / (4 * DEN * np.clip(rng.normal(1, .1, len(j)), .7, 1.3))
    rec("r39", 0.714, x, "Isha rows under the NI theta (one theta for every F1 cycle)")

    def combo(n, rest_key, rest_idx=None):
        """random tuples of accepted NI / ISHA / JUM draws (+ a REST draw) -> per-file total dE / (4 den)"""
        a = {c: rng.choice(post[c]["i"], n) for c in ("NI", "ISHA", "JUM")}
        a[rest_key] = rng.integers(0, len(pools[rest_key].theta), n) if rest_idx is None else rng.choice(rest_idx, n)
        den = DEN * np.clip(rng.normal(1, .1, n), .7, 1.3)
        out = {}
        for f, g, s in BOARD:
            b = BASES[g][0]
            dE = sum(pools[c].col(f)[a[c]] - pools[c].col(b)[a[c]] for c in a)
            out[f] = rng.uniform(BASES[g][1] - .0005, BASES[g][1] + .0005, n) + dE / (4 * den)
        return out, a

    say("  multi-class files under model M1 (theta_REST = 0: truth centred on v2 outside the F1 rows and 13:07); none of them")
    say("  was used in any fit, so these are out-of-sample predictions:")
    o1, _ = combo(200000, "REST0")
    for f in ("sub_r32_fri_crowd.csv", "sub_r36_fri_a.csv", "sub_r12b_combined.csv"):
        rec(SHORT[f], [s for ff, _, s in BOARD if ff == f][0], o1[f], "M1, out of sample")
    say("  model M2 (theta_REST free, U(-0.4, 0.4)): fitted on two of r32 / r36 / r12b (soft weights, sd 0.0006), predicts the third:")
    o2, a2 = combo(600000, "REST")
    thR = pools["REST"].theta[a2["REST"]]
    multi = {f: [s for ff, _, s in BOARD if ff == f][0] for f in ("sub_r32_fri_crowd.csv", "sub_r36_fri_a.csv", "sub_r12b_combined.csv")}
    wall = np.exp(-0.5 * sum(((o2[f] - s) / 0.0006) ** 2 for f, s in multi.items()))
    say(f"    all three: ESS {wall.sum() ** 2 / (wall ** 2).sum():.0f}; theta_REST {np.average(thR, weights=wall):+.3f}")
    for f, s in multi.items():
        w = np.exp(-0.5 * sum(((o2[g] - t) / 0.0006) ** 2 for g, t in multi.items() if g != f))
        sel = rng.choice(len(w), 20000, p=w / w.sum())
        rec(SHORT[f], s, o2[f][sel], f"M2, fit on the other two (ESS {w.sum() ** 2 / (w ** 2).sum():.0f}, theta_REST "
            f"{np.average(thR, weights=w):+.3f})")
    lofo = pd.DataFrame(lofo)
    say(f"  LOFO record: {int(lofo.inside.sum())}/{len(lofo)} inside the 80% range; mean |error| {lofo.err.abs().mean():.4f}")

    say("\n## 3. Dose-response on top of noIsha (F1 gains x m on the NI rows; 13:07 and Isha at v2), NI fit on noisha + g15 + gopt")
    P = post["NI"]
    p = pools["NI"]
    dr = []
    for m in MULTS:
        x = P["s0"][0.724] + (p.col(f"m{m}")[P["i"]] - p.col(r22)[P["i"]]) / (4 * P["den"])
        xr = np.round(x + rng.normal(0, 0.0002, len(x)), 3)
        mu, lo, hi = q80(x)
        dr.append(dict(m=m, mu=mu, lo=lo, hi=hi, p703=float((xr <= .703).mean()), p706=float(((xr >= .704) & (xr <= .706)).mean()),
                       p707=float((xr >= .707).mean())))
        say(f"    x{m:<4}: expected {mu:.4f} [{lo:.4f}, {hi:.4f}]; P(<= 0.703) {dr[-1]['p703']:.2f}, P(0.704-0.706) {dr[-1]['p706']:.2f}, "
            f"P(>= 0.707) {dr[-1]['p707']:.2f}")
    dr = pd.DataFrame(dr)
    # the same with the NI fit that never saw g15 (what round 41 would have said)
    P1 = post["NI_ng"]
    say("    (NI fit on noisha + g15 only (round 42), for comparison: " + ", ".join(
        f"x{m} {np.mean(P1['s0'][0.724] + (p.col(f'm{m}')[P1['i']] - p.col(r22)[P1['i']]) / (4 * P1['den'])):.4f}" for m in MULTS) + ")")
    # per-cycle efficiency of the extra move
    th = p.theta[P["i"]]
    say(f"  NI theta given noisha + g15 + gopt: {th.mean():+.2f} [{np.percentile(th, 10):+.2f}, {np.percentile(th, 90):+.2f}]; "
        f"P(theta > 3) {(th > 3).mean():.2f}")
    say("  prior sensitivity (accepted NI draws restricted to theta <= cap, i.e. prior U(-2, cap)); expected score per m:")
    for cap in (4.0, 6.0, 8.0, 10.0):
        k = th <= cap
        ms = [np.mean((P["s0"][0.724] + (p.col(f"m{m}")[P["i"]] - p.col(r22)[P["i"]]) / (4 * P["den"]))[k]) for m in MULTS]
        say(f"    cap {cap:4.1f} (n {int(k.sum())}): " + ", ".join(f"x{m} {v:.4f}" for m, v in zip(MULTS, ms))
            + f"; argmin x{MULTS[int(np.argmin(ms))]}")
    sat = saturday_from(R, pools, P, sig, rho, rng)
    say("\n## 4. Saturday (private) score change vs noIsha (m = 1), theta from the NI posterior, fresh truth draws")
    for m in MULTS:
        d = sat[m]
        e = sat[m] - sat[1.5]
        say(f"    x{m:<4}: {d.mean():+.5f} [{np.percentile(d, 10):+.5f}, {np.percentile(d, 90):+.5f}], P(worse than noIsha) {(d > 0).mean():.2f}; "
            f"vs g15 {e.mean():+.5f} [{np.percentile(e, 10):+.5f}, {np.percentile(e, 90):+.5f}], P(worse than g15) {(e > 0).mean():.2f}")
    pd.to_pickle(dict(lofo=lofo, dr=dr, sat=sat, theta_NI=th, post={k: {kk: vv for kk, vv in v.items()} for k, v in post.items()},
                      sig=sig, rho=rho), os.path.join(OUT, PKL_NAME))
    open(os.path.join(FIG, FIG_NAME), "w", encoding="utf-8").write("\n".join(L) + "\n")
    say(f"({time.time() - t0:.0f} s)")


def saturday_from(R, pools, P, sig, rho, rng, n=20000):
    S = R[(R.day == SAT) & (R.cls == "NI")].reset_index(drop=True)
    th = pools["NI"].theta[rng.choice(P["i"], n)]
    sm = rng.uniform(0.75, 1.25, n)
    SA = R[R.day == SAT].reset_index(drop=True)
    sr = np.array([sig[(g, h)] for g, h in zip(S.grp, S.hb)])
    rr = np.array([rho[g] for g in S.grp])
    key = pd.factorize(S.now_minute_of_day.astype(str))[0]
    out = {m: np.zeros(n) for m in MULTS}
    den = DEN_SAT * np.clip(rng.normal(1, .1, n), .7, 1.3)
    for a in range(0, n, 5000):
        b = min(n, a + 5000)
        zc = rng.standard_normal((b - a, key.max() + 1))[:, key]
        zr = rng.standard_normal((b - a, len(S)))
        eps = sr[None] * sm[a:b, None] * (np.sqrt(rr)[None] * zc + np.sqrt(1 - rr)[None] * zr)
        y = S.v2.values[None] * np.exp(th[a:b, None] * S.m1.values[None] + eps)
        e1 = np.abs(S["m1.0"].values[None] - y).sum(1)
        for mm in MULTS:
            out[mm][a:b] = (np.abs(S[f"m{mm}"].values[None] - y).sum(1) - e1) / (4 * den[a:b])
    return out


if __name__ == "__main__":
    # optional: --den N --tag T (sensitivity: forecast denominator incl. the cam_I..M rows, scored per probe_r42_fri_im_x5)
    if "--den" in sys.argv:
        DEN = float(sys.argv[sys.argv.index("--den") + 1])
        tag = sys.argv[sys.argv.index("--tag") + 1]
        FIG_NAME, PKL_NAME = f"round42_bct_{tag}.txt", f"bct_{tag}.pkl"
    main()
