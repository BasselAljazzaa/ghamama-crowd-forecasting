"""
Round 41: the board-calibrated truth model (BCT), the judge used where no bench reproduces the board (round41_calib.txt).
On each class of real test rows, the truth is modelled as   y = v2 x exp(theta x x_row + eps),
  eps = sigma_hb (sqrt(rho) z_cycle + sqrt(1 - rho) z_row)   (sigma per horizon bucket and the within-cycle share rho from the
  test-week benches T / TL / TW / TWX, after phase, cameras A/E/F, residual log((y + .5) / (v2 + .5)) around its cycle mean)
  x_row = F1's own log move log(F1 / v2) on the F1 classes (theta = 1: truth centred on F1; 0: on v2), = 1 on the 13:07 class.
theta is learned by ABC from the board: prior theta ~ U(-2, 6), sigma x U(0.75, 1.25), denominator ~ N(20,588, 15%), each
board score drawn uniformly inside its 3-decimal rounding cell; a draw is kept when its simulated ratio change matches the
board's. Classes and their board evidence:
  NI   F1 rows of the Friday non-Isha cycles (12:16, 15:55, 18:33): sub_r40_fri_flow_noisha 0.711 vs sub_r22_fri_miss 0.724
  ISHA F1 rows of the Friday 20:25 cycle: sub_r39_fri_flow 0.714 vs sub_r40_fri_flow_noisha 0.711
  JUM  13:07 rows (90): probe_r29_fri_ref1307 0.769 vs 0.724 (the last value instead of v2; x = 1)
The kept draws (theta and the realised eps) then score new changes on the same rows; Saturday rows get the same theta and
fresh eps (the same mechanism on the next day; no Saturday board evidence).
    python methods/r41_bct.py -> reports/figures/round41_bct.txt, cache/r41/bct.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r40_eval as E40  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r41")
FIG = os.path.join(ev.ROOT, "reports", "figures")
NDRAW = 60000
DEN = 20588.0
SEED = 41
FRI, SAT = "2026-09-18", "2026-09-19"


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def bench_noise():
    rows = []
    for b in ("T", "TL", "TW", "TWX"):
        q = pd.read_pickle(os.path.join(OUT, f"bench_{b}.pkl"))
        q = q[(q.phase == "after") & q.unit.isin(F1M.UP)]
        r = np.log((q.y.values + 0.5) / (q.v2.values + 0.5))
        rows.append(pd.DataFrame(dict(cyc=b + q.cyc.values, hb=q.hb.values, r=r)))
    D = pd.concat(rows, ignore_index=True)
    sig = D.groupby("hb").r.std().to_dict()
    cm = D.groupby("cyc").r.transform("mean")
    rho = float(np.var(cm) / np.var(D.r))
    return sig, rho, len(D), D.cyc.nunique()


def real_rows():
    R, v2 = E40.real_frame()
    R["ni"] = E40.real_pred(R, F1M.F1_GAINS, skip_isha=True, skip_nows=(787,))          # current best (noIsha)
    R["full"] = E40.real_pred(R, F1M.F1_GAINS, skip_nows=(787,))                         # r39 (with Isha)
    R["jum"] = E40.real_pred(R, F1M.F1_GAINS, skip_isha=True)                            # noIsha + 13:07
    R["g15"] = E40.real_pred(R, {k: 1.5 * v for k, v in F1M.F1_GAINS.items()}, skip_isha=True, skip_nows=(787,))
    R["g20"] = E40.real_pred(R, {k: 2.0 * v for k, v in F1M.F1_GAINS.items()}, skip_isha=True, skip_nows=(787,))
    R["f1all"] = E40.real_pred(R, F1M.F1_GAINS)                                          # F1 incl. 13:07 and Isha
    R["m1"] = lg(R.f1all) - lg(R.v2)
    R["isha"] = [F1M.is_isha_now(d, int(n)) for d, n in zip(R.day, R.now_minute_of_day)]
    R["n1307"] = (R.now_minute_of_day.astype(int) == 787) & (R.day == FRI)
    R["cls"] = np.where(R.n1307, "JUM", np.where(np.abs(R.m1) < 1e-12, "-", np.where(R.isha, "ISHA", "NI")))
    full, released, holes = ev.load_data()
    ref = holes.set_index("id").reference
    R["ref"] = ref.reindex(R.id).values
    return R


def simulate(R, cls, theta, sigm, sig, rho, rng):
    """y draws (n x rows) for the rows of class cls."""
    r = R[R.cls == cls]
    x = np.ones(len(r)) if cls == "JUM" else r.m1.values
    s = np.array([sig[h] for h in r.hb]) * sigm[:, None]
    cyc = pd.factorize(r.day + r.now_minute_of_day.astype(str))[0]
    zc = rng.standard_normal((len(theta), cyc.max() + 1))[:, cyc]
    zr = rng.standard_normal((len(theta), len(r)))
    eps = s * (np.sqrt(rho) * zc + np.sqrt(1 - rho) * zr)
    y = r.v2.values * np.exp(theta[:, None] * x + eps)
    return r, y


def dE(y, new, base):
    return (np.abs(new[None, :] - y) - np.abs(base[None, :] - y)).sum(1)


def abc(R, cls, new_col, base_col, board_lo, board_hi, sig, rho, rng, n=NDRAW):
    """keep draws whose simulated ratio change lies in the board's interval (score delta x 4)."""
    theta = rng.uniform(-2, 6, n)
    sigm = rng.uniform(0.75, 1.25, n)
    den = DEN * np.clip(rng.normal(1, 0.15, n), 0.6, 1.5)
    r, y = simulate(R, cls, theta, sigm, sig, rho, rng)
    board = rng.uniform(board_lo, board_hi, n)
    d = dE(y, r[new_col].values, r[base_col].values) / den
    keep = np.abs(d - board) < 0.002
    return dict(r=r, y=y[keep], theta=theta[keep], sigm=sigm[keep], den=den[keep], board=board[keep], n=int(keep.sum()))


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    rng = np.random.default_rng(SEED)
    sig, rho, nrows, ncyc = bench_noise()
    say("# Round 41: board-calibrated truth model (methods/r41_bct.py)")
    say(f"  noise from the test-week benches (after phase, A/E/F; {nrows} rows, {ncyc} cycles): sigma per horizon bucket "
        + " ".join(f"{k} {v:.3f}" for k, v in sig.items()) + f"; within-cycle share rho {rho:.2f}")
    R = real_rows()
    for d in (FRI, SAT):
        r = R[R.day == d]
        say(f"  {d}: rows per class " + str(r.cls.value_counts().to_dict()))
    # board intervals (ratio units = 4 x score difference, each score uniform in its rounding cell)
    def iv(a, b):
        return 4 * (a - 0.0005 - (b + 0.0005)), 4 * (a + 0.0005 - (b - 0.0005))
    # interval sampling: draw uniform inside [lo, hi] (approximation of the triangular difference)
    post = {}
    post["NI"] = abc(R[R.day == FRI], "NI", "ni", "v2", *iv(0.711, 0.724), sig, rho, rng)
    post["ISHA"] = abc(R[R.day == FRI], "ISHA", "full", "ni", *iv(0.714, 0.711), sig, rho, rng)
    post["JUM"] = abc(R[R.day == FRI].assign(refv=lambda x: x.ref), "JUM", "ref", "v2", *iv(0.769, 0.724), sig, rho, rng)
    for k, p in post.items():
        th = p["theta"]
        say(f"  posterior {k}: kept {p['n']} draws; theta mean {th.mean():+.2f}, 80% [{np.percentile(th, 10):+.2f}, "
            f"{np.percentile(th, 90):+.2f}]" + ("  (theta = 1: truth centred on F1's prediction; 0: on v2)" if k != "JUM" else
                                               "  (theta = mean log(y / v2) on the 13:07 rows)"))
    # ---- Friday mirrors: same rows, same realised truth ----
    say("\n## Friday mirrors on top of sub_r40_fri_flow_noisha (board 0.711), same draws (truth realisations) as the board fit")
    res = {}
    u = lambda n: rng.uniform(0.7105, 0.7115, n)  # noqa: E731
    for nm, cls, col, base in (("g15 (gains x 1.5)", "NI", "g15", "ni"), ("g20 (gains x 2.0)", "NI", "g20", "ni"),
                               ("13:07 F1 (noisha_jum)", "JUM", "jum", "ni")):
        p = post[cls]
        d = dE(p["y"], p["r"][col].values, p["r"][base].values) / p["den"]
        sc = u(len(d)) + d / 4
        res[nm] = sc
        s3 = np.round(sc, 3)
        say(f"  {nm}: |change| {np.abs(p['r'][col] - p['r'][base]).sum():.0f} people; expected {sc.mean():.4f}, 80% "
            f"[{np.percentile(sc, 10):.4f}, {np.percentile(sc, 90):.4f}]; P(<= 0.708) {(s3 <= 0.708).mean():.2f}, "
            f"P(<= 0.709) {(s3 <= 0.709).mean():.2f}, P(0.710-0.711) {((s3 >= 0.710) & (s3 <= 0.711)).mean():.2f}, "
            f"P(>= 0.712) {(s3 >= 0.712).mean():.2f}")
    # per-cycle view of g15
    p = post["NI"]
    r = p["r"]
    for now, g in r.groupby("now_minute_of_day"):
        ix = (r.now_minute_of_day == now).values
        d1 = (np.abs(r.ni.values[ix][None] - p["y"][:, ix]) - np.abs(r.v2.values[ix][None] - p["y"][:, ix])).sum(1)
        d2 = (np.abs(r.g15.values[ix][None] - p["y"][:, ix]) - np.abs(r.ni.values[ix][None] - p["y"][:, ix])).sum(1)
        n = int(now)
        say(f"    {n // 60:02d}:{n % 60:02d}: F1 move {(g.ni - g.v2).sum():+.0f}, x1.5 adds {(g.g15 - g.ni).sum():+.0f}; posterior "
            f"dE F1 {d1.mean():+.0f} (eff {d1.mean() / np.abs(g.ni - g.v2).sum():+.2f}), dE extra {d2.mean():+.0f} "
            f"(eff {d2.mean() / max(np.abs(g.g15 - g.ni).sum(), 1e-9):+.2f})")
    # ---- Saturday: theta from the Friday posterior, fresh eps ----
    say("\n## Saturday (private) score change from the same posterior theta, fresh truth draws (no Saturday board evidence)")
    S = R[R.day == SAT]
    den_sat = 17687.0
    for nm, cls, col, base in (("F1-noIsha vs v2 (the current pair)", "NI", "ni", "v2"), ("g15 vs noIsha", "NI", "g15", "ni"),
                               ("g20 vs noIsha", "NI", "g20", "ni"), ("Isha F1 vs noIsha", "ISHA", "full", "ni")):
        p = post[cls]
        th, sm = p["theta"], p["sigm"]
        r, y = simulate(S, cls, th, sm, sig, rho, rng)
        if not len(r):
            continue
        dd = dE(y, r[col].values, r[base].values) / (den_sat * np.clip(rng.normal(1, 0.15, len(th)), 0.6, 1.5)) / 4
        res["SAT " + nm] = dd
        say(f"  {nm}: |change| {np.abs(r[col] - r[base]).sum():.0f}; Saturday score change {dd.mean():+.4f}, 80% "
            f"[{np.percentile(dd, 10):+.4f}, {np.percentile(dd, 90):+.4f}], P(worse) {(dd > 0).mean():.2f}")
    pd.to_pickle(dict(post={k: {kk: vv for kk, vv in v.items() if kk != "y"} for k, v in post.items()}, res=res, sig=sig, rho=rho),
                 os.path.join(OUT, "bct.pkl"))
    R.to_pickle(os.path.join(OUT, "real_rows.pkl"))
    open(os.path.join(FIG, "round41_bct.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
