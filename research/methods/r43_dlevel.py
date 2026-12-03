"""
Round 43 addendum section 2: the Saturday D level (hidden + hidden-future D are the whole private hidden / HF kinds).

Part 1, stakes on test-week truth. Fri 18 releases D in the same clock blocks in which Sat 19 hides it (660-685 ... 1260-1274;
prayer warp Fri 18 -> Sat 19 is about 1 minute), so the round-28 bench cache/r28/satd_testweek_{0,1,2}.pkl (D masked on Fri 18,
3 replicas) IS the Saturday hidden layout. It holds pick 1's hidden-D method (LV = H6 shape + LV-CL level, = H6LVALL's D rows)
and v2 / H6. Hidden-future: Saturday's HF windows start at each block end, where Fri 18 has no D truth; the stand-in is the
testweek F-fold HF rows (v2 = pick 1's Saturday HF method; nows inside the blocks, horizons 1-15).
  curve f(L): hidden-D / HF-D ratio when the method's level is set to L x truth (shape unchanged); and the brief's scan
  (method level x k, k = 1.00 ... 1.25). Private score change = (d hidden + d HF) / 4.
Part 2, the Saturday D level from data only (relative to pick 1 = sub_r40_sat_m_flow_noisha over the 285 hidden-D rows):
  (a1) own chain     D_Fri18(block) x c_own, c_own = pooled D_Sat / D_Fri of a training week (per-minute means)
  (a2) v2 gap        v2_Sat19 x (truth / v2 on the Fri 18 bench); no training-week Friday bench with D hidden exists -> no
                     Friday -> Saturday correction of v2's gap can be measured (J Sat 12 gives v2 x 0.983, B visible)
  (b)  A/E/F anchor  s_D(Fri18, block) x (A+E+F)_Sat19(block) [x c_share of a training week]
  (c)  B anchor      (D/B)(Sat 12, block) x B_Sat19(block) x gD / gB; gD = s_D(Fri18)/s_D(Fri11), gB = s_B(Sat19)/s_B(Sat12)
                     (the test-week B/D growth gap, round 5)
  (d)  network       as (b) with the anchor A+C+E+F+H (every camera released on both test days apart from B/G/D)
  (e)  own method    pick 1's method on Fri 18: level 0.888 of truth (Part 1) -> truth = pick 1 / 0.888 if the error carries
  Backtests (truth known): Sat 12 from Fri 11 + Sat 12 visible cameras, corrections from week 1; Sat 5 from Fri 4, corrections
  from week 2. Week 1 has no cam_E: anchors there are A+F and A+C+F+H.
    python methods/r43_dlevel.py -> reports/figures/round43_dlevel.txt, cache/r43/dlevel.pkl
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r42_dchain as DC  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
OUT = os.path.join(ev.CACHE_DIR, "r43")
SAT, FRI = "2026-09-19", "2026-09-18"
KS = (1.00, 1.05, 1.10, 1.15, 1.20, 1.25)
LS = np.round(np.arange(0.70, 1.301, 0.025), 3)
PICK1, PICK2, V2F = "sub_r40_sat_m_flow_noisha.csv", "sub_r40_sat_mh_flow_noisha_hedge.csv", "submission_v2.csv"


def ratio(p, y, r):
    return float(np.abs(p - y).sum() / np.abs(r - y).sum())


def part1(say):
    d = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(ev.CACHE_DIR, "r28", "satd_testweek_*.pkl")))],
                  ignore_index=True)
    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl")).holes
    hf = T[(T.unit == "cam_D") & (T.day == FRI) & (T.kind == "hidden-future")].copy()
    say("## Part 1: stakes on test-week truth (Fri 18, D hidden in the Saturday clock blocks)")
    say(f"  hidden-D rows {len(d)} (3 replicas x {d.minute_of_day.nunique()} minutes {int(d.minute_of_day.min())}-"
        f"{int(d.minute_of_day.max())}); HF-D stand-in rows {len(hf)} (F-folds, nows {int(hf.now_minute_of_day.min())}-"
        f"{int(hf.now_minute_of_day.max())})")
    lev = {}
    for c, nm in (("v2", "v2"), ("H6", "H6"), ("LV", "pick 1 method (H6 + LV-CL)")):
        lev[c] = d[c].sum() / d.y.sum()
        say(f"    hidden {nm:28s}: level {lev[c]:.3f} of truth; ratio {ratio(d[c], d.y, d.ref_score):.3f}")
    lev["hf"] = hf.pred.sum() / hf.y.sum()
    say(f"    HF     {'v2 (pick 1 method)':28s}: level {lev['hf']:.3f} of truth; ratio {ratio(hf.pred, hf.y, hf.ref_score):.3f}")
    cur = []
    for L in LS:
        row = dict(L=L)
        for c in ("LV", "H6", "v2"):
            row[f"hid_{c}"] = ratio(d[c] * L / lev[c], d.y, d.ref_score)
        row["hf"] = ratio(hf.pred * L / lev["hf"], hf.y, hf.ref_score)
        # per replica (spread)
        row["hid_LV_rep"] = [ratio(q.LV * L / lev["LV"], q.y, q.ref_score) for _, q in d.groupby("fold")]
        row["hf_rep"] = [ratio(q.pred * L / lev["hf"], q.y, q.ref_score) for _, q in hf.groupby("recording")]
        cur.append(row)
    cur = pd.DataFrame(cur)
    say("\n  curve f(L): ratio when the method's level = L x truth (shape unchanged); private change vs L = 1.00 = (d hid + d HF)/4")
    say("      L     hid(LV shape)  hid(H6)  hid(v2)   HF(v2)   (d hid + d HF)/4 vs L=1   replicas hid LV / HF")
    b = cur[cur.L == 1.0].iloc[0]
    for _, r in cur.iterrows():
        say(f"    {r.L:5.3f}   {r.hid_LV:.3f}         {r.hid_H6:.3f}    {r.hid_v2:.3f}    {r.hf:.3f}    "
            f"{(r.hid_LV - b.hid_LV + r.hf - b.hf) / 4:+.4f}        " + "/".join(f"{x:.3f}" for x in r.hid_LV_rep)
            + "  " + "/".join(f"{x:.3f}" for x in r.hf_rep))
    say("\n  the brief's scan: the methods at their own Fri 18 level x k (hidden = LV, HF = v2)")
    scan = []
    for k in KS:
        h = ratio(d.LV * k, d.y, d.ref_score)
        f = ratio(hf.pred * k, hf.y, hf.ref_score)
        scan.append(dict(k=k, hid=h, hf=f, Lh=lev["LV"] * k, Lf=lev["hf"] * k))
    scan = pd.DataFrame(scan)
    s0 = scan.iloc[0]
    for _, r in scan.iterrows():
        say(f"    x{r.k:.2f}: hidden-D {r.hid:.3f} (level {r.Lh:.3f}), HF-D {r.hf:.3f} (level {r.Lf:.3f}); private change vs x1.00 "
            f"{(r.hid - s0.hid + r.hf - s0.hf) / 4:+.4f}")
    # block-level detail: per block level error of LV
    d["blk"] = np.searchsorted(np.array([a for a, _ in DC_BLOCKS]), d.minute_of_day.values, side="right") - 1
    g = d.groupby("blk").agg(y=("y", "sum"), LV=("LV", "sum"), v2=("v2", "sum"))
    say("  per block (pooled replicas): LV / truth " + " ".join(f"{v:.2f}" for v in (g.LV / g.y).values)
        + "; v2 / truth " + " ".join(f"{v:.2f}" for v in (g.v2 / g.y).values))
    return dict(cur=cur, scan=scan, lev=lev)


DC_BLOCKS = None


def part2(say):
    global DC_BLOCKS
    full, rel, holes = ev.load_data()
    V = {dd: DC.merged(full, k) for dd, k in DC.DAYS.items()}
    V[FRI], V[SAT] = rel["20260918_1100"].values, rel["20260919_1100"].values
    B = DC.blocks_sat(holes)
    DC_BLOCKS = B
    AEF, AF = ["cam_A", "cam_E", "cam_F"], ["cam_A", "cam_F"]
    NET5, NET4 = ["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"], ["cam_A", "cam_C", "cam_F", "cam_H"]

    def span(day, k):
        a, b = B[k]
        if day == SAT:
            return np.arange(a, b + 1)
        return np.arange(int(round(float(ev.prayer_warp(SAT, day, a)))), int(round(float(ev.prayer_warp(SAT, day, b)))) + 1)

    def S(day, k, cam, anchor):
        """sums over minutes of the block where cam and every anchor camera are released: (sum cam, sum anchor, n)"""
        t = span(day, k)
        X = V[day][t]
        x = X[:, ev.UI[cam]]
        u = X[:, [ev.UI[c] for c in anchor]]
        ok = np.isfinite(x) & np.isfinite(u).all(1)
        return float(x[ok].sum()), float(u[ok].sum(1).sum()), int(ok.sum())

    def mean_rate(day, k, cam):
        t = span(day, k)
        x = V[day][t, ev.UI[cam]]
        ok = np.isfinite(x)
        return (float(x[ok].mean()) if ok.sum() >= 5 else np.nan), int(ok.sum())

    def pooled_share(day, cam, anchor, blocks):
        xs = us = 0.0
        for k in blocks:
            x, u, n = S(day, k, cam, anchor)
            if n >= 5:
                xs, us = xs + x, us + u
        return xs / us if us > 0 else np.nan

    def blocks_ok(days, cam, anchor):
        return [k for k in range(len(B)) if all(S(dd, k, cam, anchor)[2] >= 5 for dd in days)]

    def predict(target, fri, osat, ofri, anchor, net, truth_mode):
        """per-estimator predicted D sum over the target's evaluation minutes, and the truth (training) / None (Sat 19).
        evaluation minutes per block: truth_mode -> minutes where D and the anchor are released on the target; Sat 19 -> the
        hidden-D minutes where the anchor is released."""
        out = {}
        tgt_min = {}
        for k in range(len(B)):
            t = span(target, k)
            X = V[target][t]
            u = np.isfinite(X[:, [ev.UI[c] for c in anchor]]).all(1)
            if truth_mode:
                u &= np.isfinite(X[:, ev.UI["cam_D"]])
            tgt_min[k] = t[u]
        # corrections from the other week
        bl_o = blocks_ok([osat, ofri], "cam_D", anchor)
        c_sh = pooled_share(osat, "cam_D", anchor, bl_o) / pooled_share(ofri, "cam_D", anchor, bl_o) if bl_o else np.nan
        own = [mean_rate(osat, k, "cam_D")[0] / mean_rate(ofri, k, "cam_D")[0] for k in bl_o]
        num = sum(mean_rate(osat, k, "cam_D")[0] * mean_rate(osat, k, "cam_D")[1] for k in bl_o)
        c_own = (sum(S(osat, k, "cam_D", [])[0] for k in bl_o) / max(1, sum(S(osat, k, "cam_D", [])[2] for k in bl_o))) / \
                (sum(S(ofri, k, "cam_D", [])[0] for k in bl_o) / max(1, sum(S(ofri, k, "cam_D", [])[2] for k in bl_o))) if bl_o else np.nan
        bl_f = blocks_ok([fri], "cam_D", anchor)
        sD_f_all = pooled_share(fri, "cam_D", anchor, bl_f)
        bl_fn = blocks_ok([fri], "cam_D", net)
        sDn_f_all = pooled_share(fri, "cam_D", net, bl_fn)
        # partner: D/B per block on the other Saturday; growth gap gD / gB
        bl_p = blocks_ok([osat], "cam_D", ["cam_B"])
        bl_gd = blocks_ok([fri, ofri], "cam_D", anchor)
        gD = pooled_share(fri, "cam_D", anchor, bl_gd) / pooled_share(ofri, "cam_D", anchor, bl_gd) if bl_gd else np.nan
        bl_gb = blocks_ok([target, osat], "cam_B", anchor)
        gB = pooled_share(target, "cam_B", anchor, bl_gb) / pooled_share(osat, "cam_B", anchor, bl_gb) if bl_gb else np.nan
        DBall = (sum(S(osat, k, "cam_D", ["cam_B"])[0] for k in bl_p) / sum(S(osat, k, "cam_D", ["cam_B"])[1] for k in bl_p)) if bl_p else np.nan
        info = dict(c_sh=c_sh, c_own=c_own, gD=gD, gB=gB, n_bl_o=len(bl_o), D_B=DBall)
        rows = []
        for k in range(len(B)):
            t = tgt_min[k]
            if not len(t):
                continue
            X = V[target][t]
            anc = X[:, [ev.UI[c] for c in anchor]].sum(1).sum()
            ancn = X[:, [ev.UI[c] for c in net]]
            ancn = ancn[np.isfinite(ancn).all(1)].sum()
            bsum = X[:, ev.UI["cam_B"]]
            bsum_ok = np.isfinite(bsum)
            x, u, n = S(fri, k, "cam_D", anchor)
            s_k = x / u if n >= 5 else sD_f_all
            xn, un, nn = S(fri, k, "cam_D", net)
            sn_k = xn / un if nn >= 5 else sDn_f_all
            r_f, nr = mean_rate(fri, k, "cam_D")
            xp, up, npp = S(osat, k, "cam_D", ["cam_B"])
            db = xp / up if npp >= 5 and up > 0 else DBall
            row = dict(block=k, n=len(t),
                       a1=(r_f if nr >= 5 else np.nan) * len(t) * c_own,
                       b1=s_k * anc, bc=s_k * anc * c_sh,
                       c=db * (np.nansum(bsum) * len(t) / max(1, bsum_ok.sum())) * gD / gB if np.isfinite(db) else np.nan,
                       c_raw=db * (np.nansum(bsum) * len(t) / max(1, bsum_ok.sum())) if np.isfinite(db) else np.nan,
                       d1=sn_k * ancn, dc=sn_k * ancn * c_sh)
            if truth_mode:
                row["y"] = float(np.nansum(X[:, ev.UI["cam_D"]]))
            rows.append(row)
        return pd.DataFrame(rows), info, tgt_min

    EST = ["a1", "b1", "bc", "c", "c_raw", "d1", "dc"]
    NAMES = {"a1": "(a1) own chain D_Fri x c_own", "b1": "(b) anchor chain, c = 1", "bc": "(b) anchor chain x c_share",
             "c": "(c) B anchor x gD/gB", "c_raw": "    B anchor uncorrected", "d1": "(d) network anchor, c = 1",
             "dc": "(d) network anchor x c_share"}
    say("\n## Part 2: Saturday D level estimates")
    say("### Backtests on the training weeks (truth known): error = predicted / true D sum - 1 over the target's minutes")
    bt = {}
    for target, fri, osat, ofri, anchor, net in (("2026-09-12", "2026-09-11", "2026-09-05", "2026-09-04", AF, NET4),
                                                ("2026-09-12", "2026-09-11", "2026-09-05", "2026-09-04", AEF, NET5),
                                                ("2026-09-05", "2026-09-04", "2026-09-12", "2026-09-11", AF, NET4)):
        P, info, _ = predict(target, fri, osat, ofri, anchor, net, True)
        P = P.dropna(subset=["a1"]) if P.a1.notna().any() else P
        key = f"{target} from {fri} (corrections {osat}/{ofri}; anchor {'+'.join(c[-1] for c in anchor)}, net {'+'.join(c[-1] for c in net)})"
        say(f"  {key}: blocks {P.block.tolist()}, minutes {int(P.n.sum())}; c_own {info['c_own']:.3f}, c_share {info['c_sh']:.3f}, "
            f"gD {info['gD']:.3f}, gB {info['gB']:.3f}")
        e = {}
        for c in EST:
            q = P.dropna(subset=[c])
            e[c] = q[c].sum() / q.y.sum() - 1 if len(q) else np.nan
        say("     " + "; ".join(f"{c} {e[c]:+.1%}" for c in EST))
        bt[key] = e
    say("### The real Saturday 19 (hidden-D minutes), relative to pick 1 (sum over the same minutes)")
    P1 = pd.read_csv(os.path.join(ev.ROOT, "submissions", PICK1)).set_index("id").people
    P2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", PICK2)).set_index("id").people
    PV = pd.read_csv(os.path.join(ev.ROOT, "submissions", V2F)).set_index("id").people
    hD = holes[(holes.recording == "20260919_1100") & (holes.unit == "cam_D") & (holes.kind == "hidden")].copy()
    hF = holes[(holes.recording == "20260919_1100") & (holes.unit == "cam_D") & (holes.kind == "hidden-future")].copy()
    for h in (hD, hF):
        h["p1"], h["p2"], h["v2"] = P1.reindex(h.id).values, P2.reindex(h.id).values, PV.reindex(h.id).values
    say(f"  hidden D rows {len(hD)}: pick 1 {hD.p1.sum():.0f}, pick 2 {hD.p2.sum():.0f} ({hD.p2.sum() / hD.p1.sum() - 1:+.1%}), v2 "
        f"{hD.v2.sum():.0f} ({hD.v2.sum() / hD.p1.sum() - 1:+.1%}); HF D rows {len(hF)}: pick 1 {hF.p1.sum():.0f}, pick 2 "
        f"{hF.p2.sum():.0f} ({hF.p2.sum() / hF.p1.sum() - 1:+.1%}), v2 {hF.v2.sum():.0f}")
    res = {}
    rng = np.random.default_rng(43)
    for osat, ofri, tag in (("2026-09-12", "2026-09-11", "week 2"), ("2026-09-05", "2026-09-04", "week 1")):
        for anchor, net in ((AEF, NET5), (AF, NET4)):
            if tag == "week 1" and anchor == AEF:
                continue
            P, info, tm = predict(SAT, FRI, osat, ofri, anchor, net, False)
            m1 = {k: hD.minute_of_day.astype(int).isin(tm[k]).values for k in tm}
            p1b = np.array([hD.p1.values[m1[k]].sum() for k in P.block])
            key = f"corrections {tag}, anchor {'+'.join(c[-1] for c in anchor)}"
            out = {}
            for c in EST:
                ok = P[c].notna().values
                v = P[c].values[ok].sum() / p1b[ok].sum()
                bs = []
                for _ in range(2000):
                    j = rng.integers(0, ok.sum(), ok.sum())
                    bs.append(P[c].values[ok][j].sum() / p1b[ok][j].sum())
                out[c] = (v, np.percentile(bs, 10), np.percentile(bs, 90))
            res[key] = (out, info)
            say(f"  {key}: c_own {info['c_own']:.3f}, c_share {info['c_sh']:.3f}, gD {info['gD']:.3f}, gB {info['gB']:.3f}, "
                f"blocks {len(P)}")
            for c in EST:
                v, lo, hi = out[c]
                say(f"     {NAMES[c]:32s}: x{v:.3f} of pick 1 [80% over blocks {lo:.3f}, {hi:.3f}]")
    return dict(bt=bt, res=res, hD=hD, hF=hF)


def main():
    os.makedirs(OUT, exist_ok=True)
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    say("# Round 43 addendum section 2: the Saturday D level (methods/r43_dlevel.py)")
    r2 = part2(lambda s="": None)       # sets DC_BLOCKS (silent first pass)
    r1 = part1(say)
    r2 = part2(say)
    lev = r1["lev"]
    say(f"  (a2) v2 gap: v2_Sat19 / {lev['v2']:.3f} = x{r2['hD'].v2.sum() / lev['v2'] / r2['hD'].p1.sum():.3f} of pick 1 (no Friday->Saturday "
        "correction measurable)")
    say(f"  (e) pick 1's own method on Fri 18 ran at {lev['LV']:.3f} of truth -> x{1 / lev['LV']:.3f} of pick 1 if that error carries")
    pd.to_pickle(dict(r1=r1, bt=r2["bt"], res=r2["res"]), os.path.join(OUT, "dlevel.pkl"))
    open(os.path.join(FIG, "round43_dlevel.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
