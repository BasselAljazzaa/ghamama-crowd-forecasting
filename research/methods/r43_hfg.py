"""
Round 43 section 1 (HF-g), part A: does a hidden camera's hidden-future error follow the visible A/E/F forecast error of the
same window?  Per window (recording, now): e_AEF = log(sum y / sum v2) over the A/E/F forecast rows, e_X = log(sum y /
sum v2) over camera X's hidden-future rows (X = B, G on Sat 19 / D on Fri 18 in the test-week bench T; B, G, D on the training
days in J). beta_X = OLS slope of e_X on e_AEF (windows whose target minutes are mostly in the after phase; also all phases).
This beta carries the board's A/E/F verdict (BCT: truth_AEF = v2 x exp(theta_NI x m1)) to the hidden cameras:
truth_X = HF_X x exp(mu + beta x theta_NI x m1 + eps).
    python methods/r43_hfg.py beta -> reports/figures/round43_hfg_beta.txt, cache/r43/hfg_beta.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r43")
FIG = os.path.join(ev.ROOT, "reports", "figures")
UP = list(F1M.UP)


def windows(h):
    h = h.copy()
    h["ph"] = [F1M.phase_of(d, w, int(t)) for d, w, t in zip(h.day, h.weekday, h.minute_of_day)]
    fc = h[(h.kind == "forecast") & h.unit.isin(UP)]
    hf = h[h.kind == "hidden-future"]
    a = fc.groupby(["recording", "now_minute_of_day"]).agg(ya=("y", "sum"), pa=("pred", "sum"), na=("y", "size"),
                                                           aft=("ph", lambda s: (s == "after").mean()), day=("day", "first"))
    b = hf.groupby(["recording", "now_minute_of_day", "unit"]).agg(yx=("y", "sum"), px=("pred", "sum"), nx=("y", "size")).reset_index()
    W = b.merge(a.reset_index(), on=["recording", "now_minute_of_day"])
    W = W[(W.na >= 15) & (W.nx >= 5) & (W.pa > 0) & (W.px > 0)]
    W["ea"] = np.log((W.ya + 1) / (W.pa + 1))
    W["ex"] = np.log((W.yx + 1) / (W.px + 1))
    return W


def ols(x, y):
    if len(x) < 4:
        return np.nan, np.nan, len(x)
    X = np.c_[np.ones(len(x)), x]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (len(x) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return float(b[1]), float(se), len(x)


def beta():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    say("# Round 43 section 1, part A: hidden-camera HF error vs the A/E/F forecast error of the same window (methods/r43_hfg.py)")
    out = {}
    for b, f in (("T", "v2__testweek__fold_full__s0.pkl"), ("J", "v2__both_weeks_jit__fold_full__s0.pkl")):
        h = pd.read_pickle(os.path.join(ev.CACHE_DIR, f)).holes
        if "ref_score" not in h:
            h["ref_score"] = h.reference
        W = windows(h)
        out[b] = W
        for (d, u), g in W.groupby(["day", "unit"]):
            ga = g[g.aft >= 0.5]
            s_all, s_aft = ols(g.ea.values, g.ex.values), ols(ga.ea.values, ga.ex.values)
            say(f"  {b} {d} {u}: all windows beta {s_all[0]:+.2f} (se {s_all[1]:.2f}, n {s_all[2]}); after-phase beta {s_aft[0]:+.2f} "
                f"(se {s_aft[1]:.2f}, n {s_aft[2]}); corr after {np.corrcoef(ga.ea, ga.ex)[0, 1] if len(ga) > 3 else np.nan:+.2f}")
        for u in sorted(W.unit.unique()):
            g = W[(W.unit == u) & (W.aft >= 0.5)]
            s = ols(g.ea.values, g.ex.values)
            say(f"  {b} pooled {u}: after-phase beta {s[0]:+.2f} (se {s[1]:.2f}, n {s[2]})")
        g = W[W.aft >= 0.5]
        s = ols(g.ea.values, g.ex.values)
        say(f"  {b} pooled all hidden cameras, after phase: beta {s[0]:+.2f} (se {s[1]:.2f}, n {s[2]})")
    pd.to_pickle(out, os.path.join(OUT, "hfg_beta.pkl"))
    open(os.path.join(FIG, "round43_hfg_beta.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------------------------- part B
FRI = "2026-09-18"
SUB = os.path.join(ev.ROOT, "submissions")
HF_FILES = {"afr": "sub_r22_fri_miss.csv", "v2": "probe_r11_lvcl_fri.csv", "ref": "probe_r18_fri_hfref.csv",
            "hf092": "probe_r21_fri_hf092.csv", "r20": "sub_r20_main.csv", "fm": "sub_r30_fri_fmhf.csv"}
# (new column, base column, base cell, board score of new)
CONS = {"r13b": ("afr", "v2", 0.750, 0.735), "r18": ("ref", "afr", 0.734, 0.807), "hf092": ("hf092", "afr", 0.734, 0.739),
        "r20": ("r20", "afr", 0.734, 0.738), "fm": ("fm", "afr", 0.724, 0.728)}
MS = (1.0, 1.5, 3.0)
BETAS = (0.25, 0.5, 0.75, 1.0)


def afr_real(fc_pred: pd.Series) -> pd.Series:
    """AFR on the real Friday B/G hidden-future rows with the visible forecasts `fc_pred` (id -> people) in place of v2's.
    Same code path as methods/r13b_files.afr_friday (sources: training days and Friday-allowed recordings; nothing after now)."""
    from methods import r13_afr as AF
    full, rel, holes = ev.load_data()
    fold = ev.real_fold()
    t = [x for x in fold.targets if x.view.name == ev.LAYOUTS["Fri"]][0]
    srcs = list(full.values()) + list(rel.values())
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))["R"]
    fc = P[(P.kind == "forecast") & P.unit.isin(ev.UNITS_AH) & (P.recording == t.view.name)][
        ["id", "recording", "now_minute_of_day", "unit", "horizon", "v2"]].copy()
    fc["v2"] = fc_pred.reindex(fc.id).values
    assert np.isfinite(fc.v2).all()
    x = AF.afr_target(t, srcs, fc.drop(columns="id"))
    hf = holes[(holes.recording == ev.LAYOUTS["Fri"]) & (holes.kind == "hidden-future") & holes.unit.isin(["cam_B", "cam_G"])]
    x = x.reindex(hf.id.values)
    v2 = pd.read_csv(os.path.join(SUB, "submission_v2.csv")).set_index("id").people.reindex(hf.id.values)
    return pd.Series(np.where(np.isfinite(x), np.exp(0.5 * np.log(v2.clip(lower=.5)) + 0.5 * np.log(np.clip(x, .5, None))), v2),
                     index=hf.id.values)


def real_rows():
    full, rel, holes = ev.load_data()
    h = holes[(holes.recording == ev.LAYOUTS["Fri"]) & (holes.kind == "hidden-future") & holes.unit.isin(["cam_B", "cam_G"])]
    R = F1M.frame(rel[ev.LAYOUTS["Fri"]], h.reset_index(drop=True))
    view = rel[ev.LAYOUTS["Fri"]]
    g = np.array([F1M.F1_GAINS.get(("cam_A", p, b), 0.0) for p, b in zip(R.phase, R.hb)])
    skip = R.now_minute_of_day.astype(int).isin([787]).values | np.array([F1M.is_isha_now(view.day, int(n)) for n in R.now_minute_of_day])
    R["m1"] = np.where(skip, 0.0, g * R.S3.values)
    for k, f in HF_FILES.items():
        R[k] = pd.read_csv(os.path.join(SUB, f)).set_index("id").people.reindex(R.id).values
    R["ref"] = R.reference.values if "reference" in R else R["ref"]
    gopt = pd.read_csv(os.path.join(SUB, "sub_r42_fri_flow_gopt.csv")).set_index("id").people
    assert np.allclose(gopt.reindex(R.id).values, R.afr.values), "best mirror's HF rows are not AFR"
    return R


def noise():
    h = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl")).holes
    q = h[(h.kind == "hidden-future") & h.unit.isin(["cam_B", "cam_G"])].copy()
    q["hb"] = [F1M.hb_of(int(x)) for x in q.horizon]
    q["r"] = np.log((q.y + .5) / (q.pred + .5))
    q["r"] = q.r - q.groupby("unit").r.transform("mean")
    sig = q.groupby("hb").r.std().to_dict()
    cm = q.groupby(["recording", "now_minute_of_day", "unit"]).r.transform("mean")
    rho = float(np.var(cm) / np.var(q.r))
    return sig, rho


def bct():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    rng = np.random.default_rng(4301)
    R = real_rows()
    v2 = pd.read_csv(os.path.join(SUB, "submission_v2.csv")).set_index("id").people
    say("# Round 43 section 1, part B: hidden-future BCT and the HF-g candidates (methods/r43_hfg.py bct)")
    # audit: AFR recomputed with v2's forecasts == the AFR rows in the files
    a0 = afr_real(v2)
    d0 = float(np.abs(a0.reindex(R.id).values - R.afr.values).max())
    say(f"  audit: AFR recomputed with v2's forecasts vs the files' AFR rows: max |diff| {d0:.4f}")
    assert d0 < 5e-3
    cols = {}
    for m in MS:
        fc = pd.read_csv(os.path.join(SUB, {1.0: "sub_r40_fri_flow_noisha.csv", 1.5: "sub_r41_fri_flow_g15.csv",
                                             3.0: "sub_r42_fri_flow_gopt.csv"}[m])).set_index("id").people
        a = afr_real(fc).reindex(R.id).values
        R[f"afrg{m}"] = a
        cols[f"afrg{m}"] = f"AFR fed with F1 x{m} forecasts"
        for b in BETAS:
            R[f"dir{m}_{b}"] = R.afr.values * np.exp(b * m * R.m1.values)
            cols[f"dir{m}_{b}"] = f"direct: AFR x exp({b} x {m} x m1)"
    ch = R.m1 != 0
    say(f"  Friday B/G HF rows {len(R)}; rows with an F1 move {int(ch.sum())} (nows {sorted(R.now_minute_of_day[ch].astype(int).unique())}); "
        f"mean m1 there {R.m1[ch].mean():+.3f}")
    for c, nm in cols.items():
        d = R[c] - R.afr
        say(f"    {c:12s} ({nm}): rows changed {int((d.abs() > 1e-6).sum())}, net {d.sum():+.0f}, |change| {d.abs().sum():.0f}; "
            f"effective beta = mean log(new / AFR) / (m x m1) on changed rows "
            f"{np.mean(np.log(R[c][ch] / R.afr[ch])) / np.mean(float(c[4:7] if c.startswith('afrg') else c[3:6]) * R.m1[ch]):+.2f}"
            if c.startswith("afrg") else
            f"    {c:12s} ({nm}): net {d.sum():+.0f}, |change| {d.abs().sum():.0f}")
    sig, rho = noise()
    say(f"  noise (T bench Sat 19 B/G HF, log((y+.5)/(v2+.5)) by hb): " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(sig.items()))
        + f"; within-window rho {rho:.2f}")
    TH = pd.read_pickle(os.path.join(OUT, "bct.pkl"))["theta_NI"]
    n, chunk = 600000, 20000
    mu = rng.uniform(-0.4, 0.4, n)
    s = rng.uniform(0.4, 1.6, n)
    be = rng.uniform(-0.6, 1.2, n)
    th = rng.choice(TH, n)
    sr = np.array([sig[b] for b in R.hb])
    key = pd.factorize(R.now_minute_of_day.astype(str) + R.unit)[0]
    C = ["afr", "v2", "ref", "hf092", "r20", "fm"] + list(cols)
    P = R[C].values.T
    E = np.zeros((n, len(C)))
    den = np.zeros(n)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        k = b - a
        zc = rng.standard_normal((k, key.max() + 1))[:, key]
        zr = rng.standard_normal((k, len(R)))
        eps = sr[None] * s[a:b, None] * (np.sqrt(rho) * zc + np.sqrt(1 - rho) * zr)
        y = R.afr.values[None] * np.exp(mu[a:b, None] + (be[a:b] * th[a:b])[:, None] * R.m1.values[None] + eps)
        den[a:b] = np.abs(R.ref.values[None] - y).sum(1)
        for j in range(len(C)):
            E[a:b, j] = np.abs(P[j][None] - y).sum(1)
    ci = {c: i for i, c in enumerate(C)}
    s0 = {cell: rng.uniform(cell - .0005, cell + .0005, n) for cell in (0.750, 0.734, 0.724, 0.702)}

    def score(new, base, cell):
        return s0[cell] + (E[:, ci[new]] - E[:, ci[base]]) / (4 * den)

    def weights(keys):
        """soft likelihood (sd 0.0006 per file: rounding cell + model jitter), as BCT's model M2"""
        lw = np.zeros(n)
        for k in keys:
            new_, base_, cell_, obs_ = CONS[k]
            lw += -0.5 * ((score(new_, base_, cell_) - obs_) / 0.0006) ** 2
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def ess(w):
        return float(1.0 / np.sum(w ** 2))

    def wq(x, w, q):
        o = np.argsort(x)
        return float(np.interp(q, np.cumsum(w[o]), x[o]))
    allk = list(CONS)
    for k in allk:
        new_, base_, cell_, obs_ = CONS[k]
        x_ = score(new_, base_, cell_)
        say(f"  constraint {k}: board {obs_:.3f}; prior-predictive {x_.mean():.4f} [{np.percentile(x_, 10):.4f}, {np.percentile(x_, 90):.4f}]")
    W = weights(allk)
    say(f"\n  fit on all 5 HF board files (soft weights): ESS {ess(W):.0f}; mu {np.sum(W * mu):+.3f} [{wq(mu, W, .1):+.3f}, {wq(mu, W, .9):+.3f}], "
        f"s {np.sum(W * s):.2f}, beta {np.sum(W * be):+.2f} [{wq(be, W, .1):+.2f}, {wq(be, W, .9):+.2f}] (prior U(-0.6, 1.2)); "
        f"HF ratio of AFR {np.sum(W * E[:, ci['afr']] / den):.3f}")
    for k in allk:
        new_, base_, cell_, obs_ = CONS[k]
        say(f"    fitted {k}: {np.sum(W * score(new_, base_, cell_)):.4f} (board {obs_:.3f})")
    say("  leave-one-file-out (fit on the other 4, predict the 5th):")
    lofo = []
    for k in allk:
        w = weights([x for x in allk if x != k])
        new_, base_, cell_, obs_ = CONS[k]
        x = score(new_, base_, cell_)
        m_, lo, hi = float(np.sum(w * x)), wq(x, w, .1), wq(x, w, .9)
        lofo.append(dict(file=k, board=obs_, pred=m_, lo=lo, hi=hi, inside=lo <= obs_ <= hi, ess=ess(w)))
        say(f"    {k:6s} board {obs_:.3f}: predicted {m_:.4f} [{lo:.4f}, {hi:.4f}] {'IN ' if lo <= obs_ <= hi else 'OUT'} (ESS {ess(w):.0f})")
    say("\n  HF-g candidates on top of the best Friday mirror (sub_r42_fri_flow_gopt 0.702; its HF rows = AFR):")
    res = []
    bands = {"beta<0": be < 0, "0-0.4": (be >= 0) & (be < .4), "0.4-0.8": (be >= .4) & (be < .8), ">=0.8": be >= .8}
    wb = W * np.exp(-0.5 * ((be - 0.35) / 0.30) ** 2)
    wb /= wb.sum()
    for c in cols:
        d = (E[:, ci[c]] - E[:, ci["afr"]]) / (4 * den)
        x = s0[0.702] + d
        res.append(dict(c=c, mu=float(np.sum(W * x)), lo=wq(x, W, .1), hi=wq(x, W, .9), d=float(np.sum(W * d)), d_b=float(np.sum(wb * d)),
                        p_gain3=float(np.sum(W * (d <= -0.003)))))
        say(f"    {c:12s}: change {res[-1]['d']:+.5f} [{wq(d, W, .1):+.5f}, {wq(d, W, .9):+.5f}]; with beta prior N(0.35, 0.3) "
            f"{res[-1]['d_b']:+.5f}; P(change <= -0.003) {res[-1]['p_gain3']:.3f}; by beta: "
            + ", ".join(f"{k} {np.sum(W[v] * d[v]) / W[v].sum():+.5f}" for k, v in bands.items() if W[v].sum() > 0))
    acc, mu_, s_, be_ = W, mu, s, be
    pd.to_pickle(dict(R=R, lofo=pd.DataFrame(lofo), res=pd.DataFrame(res), w=acc, mu=mu_, s=s_, be=be_),
                 os.path.join(OUT, "hfg_bct.pkl"))
    open(os.path.join(FIG, "round43_hfg_bct.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"beta": beta, "bct": bct}[sys.argv[1]]()
