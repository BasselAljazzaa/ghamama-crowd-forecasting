"""
Round 42 section 4.1: hidden D, level and partners, on the benches where D is hidden with a real layout:
  T   Fri 18, D hidden all day (testweek static replicates #S+0..2; B/G not released on Fri 18)   v2 = harness v2 hidden
  J   Sat 12 (and Sat 5 evening) with the real Saturday layout (D hidden, B/G visible), 5 jitters each
Predictors (hidden rows may use the whole released table and any training row):
  v2          v2's hidden prediction (the shape our H6LVALL rescales)
  share       s_D(block) x (A+E+F)(t): block share from the same-weekday day of the OTHER week (prayer-aligned blocks of
              methods/r42_dchain.py; Fri 18 <- Fri 11, Sat 12 <- Sat 5 when available else Fri 11 x c = 1)
  v2@share    v2's shape, rescaled per block to the share model's level (sum over the block)
  partner     D/B(block) x B(t): ratio from the other training day with both released (same-mount model, 4.0); J only
  v2@partner  v2's shape at the partner level
Reported: ratio vs the hidden reference and the level error sum pred / sum y.
    python methods/r42_hiddend.py -> reports/figures/round42_hiddend.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r42_dchain as DC  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
UA = ["cam_A", "cam_E", "cam_F"]


def ratio(q, c):
    return float(np.abs(q[c] - q.y).sum() / np.abs(q.ref_score - q.y).sum())


def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    full, rel, holes = ev.load_data()
    V = {d: DC.merged(full, k) for d, k in DC.DAYS.items()}
    V["2026-09-18"], V["2026-09-19"] = rel["20260918_1100"].values, rel["20260919_1100"].values
    Bs = DC.blocks_sat(holes)

    def block_of(day, t):
        """index of the prayer-aligned Saturday block containing minute t of `day` (or the nearest)"""
        w = np.array([[float(ev.prayer_warp(DC.SAT, day, a)), float(ev.prayer_warp(DC.SAT, day, b))] for a, b in Bs])
        inside = np.flatnonzero((w[:, 0] - 0.5 <= t) & (t <= w[:, 1] + 0.5))
        return int(inside[0]) if len(inside) else int(np.argmin(np.minimum(np.abs(w[:, 0] - t), np.abs(w[:, 1] - t))))

    def block_sums(day, cam, anchor):
        X = V[day]
        out = {}
        for k, (a, b) in enumerate(Bs):
            aa, bb = (a, b) if day == DC.SAT else (int(round(float(ev.prayer_warp(DC.SAT, day, a)))), int(round(float(ev.prayer_warp(DC.SAT, day, b)))))
            t = np.arange(aa, bb + 1)
            x = X[t, ev.UI[cam]]
            u = X[t][:, [ev.UI[c] for c in anchor]].sum(1)
            ok = np.isfinite(x) & np.isfinite(X[t][:, [ev.UI[c] for c in anchor]]).all(1)
            out[k] = (x[ok].sum() / u[ok].sum()) if ok.sum() >= 5 and u[ok].sum() > 0 else np.nan
        return out

    def add_models(q, day, src_share, src_partner=None, anchor=UA):
        X = V[day]
        q = q.copy()
        q["blk"] = [block_of(day, int(t)) for t in q.minute_of_day]
        sh = block_sums(src_share, "cam_D", anchor)
        allsh = np.nanmean(list(sh.values()))
        u = X[q.minute_of_day.astype(int).values][:, [ev.UI[c] for c in anchor]].sum(1)
        q["share"] = [(sh.get(k) if np.isfinite(sh.get(k, np.nan)) else allsh) * uu for k, uu in zip(q.blk, u)]
        q["share"] = q.share.where(np.isfinite(q.share), q.pred)
        g = q.groupby(["recording", "blk"])
        q["v2@share"] = q.pred * g.share.transform("sum") / g.pred.transform("sum")
        if src_partner:
            Xs = V[src_partner]
            r = {}
            for k, (a, b) in enumerate(Bs):
                aa, bb = (int(round(float(ev.prayer_warp(DC.SAT, src_partner, a)))), int(round(float(ev.prayer_warp(DC.SAT, src_partner, b)))))
                t = np.arange(aa, bb + 1)
                d, bb_ = Xs[t, ev.UI["cam_D"]], Xs[t, ev.UI["cam_B"]]
                ok = np.isfinite(d) & np.isfinite(bb_)
                r[k] = d[ok].sum() / bb_[ok].sum() if ok.sum() >= 5 else np.nan
            allr = np.nanmean(list(r.values()))
            bt = X[q.minute_of_day.astype(int).values, ev.UI["cam_B"]]
            q["partner"] = [(r.get(k) if np.isfinite(r.get(k, np.nan)) else allr) * x for k, x in zip(q.blk, bt)]
            q["partner"] = q.partner.where(np.isfinite(q.partner), q.pred)
            g = q.groupby(["recording", "blk"])
            q["v2@partner"] = q.pred * g.partner.transform("sum") / g.pred.transform("sum")
            q["mix"] = np.exp(0.5 * np.log(np.clip(q["v2@share"], .5, None)) + 0.5 * np.log(np.clip(q["v2@partner"], .5, None)))
        return q

    say("# Round 42 section 4.1: hidden D on the benches with a real layout (methods/r42_hiddend.py)")
    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl")).holes
    T = T[(T.kind == "hidden") & (T.unit == "cam_D") & (T.day == "2026-09-18")]
    J = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__both_weeks_jit__fold_full__s0.pkl")).holes
    J = J[(J.kind == "hidden") & (J.unit == "cam_D")]
    out = {}
    q = add_models(T, "2026-09-18", "2026-09-11")
    out["T Fri 18 (share from Fri 11)"] = q
    q12 = add_models(J[J.day == "2026-09-12"], "2026-09-12", "2026-09-11", src_partner="2026-09-11")
    out["J Sat 12 (share + D/B from Fri 11)"] = q12
    for nm, q in out.items():
        cols = [c for c in ("pred", "share", "v2@share", "partner", "v2@partner", "mix") if c in q]
        say(f"\n  {nm}: rows {len(q)}")
        for c in cols:
            say(f"    {('v2' if c == 'pred' else c):11s}: ratio {ratio(q, c):.3f}; level sum pred / sum y {q[c].sum() / q.y.sum():.3f}")
        if "pred" in q:
            for k in (1.05, 1.07, 1.10, 1.15):
                say(f"    v2 x {k:<5}: ratio {ratio(q.assign(x=q.pred * k), 'x'):.3f}")
    # the real Saturday: what level each model gives (no truth)
    say("\n## The real Saturday 19 (no truth): level of hidden D vs our picks (sum pred_D / sum A+E+F)")
    hD = holes[(holes.recording == "20260919_1100") & (holes.unit == "cam_D") & (holes.kind == "hidden")].copy()
    p1 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "sub_r40_sat_m_flow_noisha.csv")).set_index("id").people
    p2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "sub_r40_sat_mh_flow_noisha_hedge.csv")).set_index("id").people
    hD["pred"] = p1.reindex(hD.id).values
    hD["p2"] = p2.reindex(hD.id).values
    hD["recording"] = "real"
    hD["ref_score"], hD["y"] = hD.reference, np.nan
    sh_src = "2026-09-18"
    qs = add_models(hD, DC.SAT, sh_src, src_partner="2026-09-12")
    u = V[DC.SAT][qs.minute_of_day.astype(int).values][:, [ev.UI[c] for c in UA]].sum(1)
    ok = np.isfinite(u)
    for c in ("pred", "p2", "share", "v2@share", "partner", "v2@partner", "mix"):
        say(f"    {('pick 1' if c == 'pred' else 'pick 2' if c == 'p2' else c):11s}: level {qs[c][ok].sum() / u[ok].sum():.4f}; sum "
            f"{qs[c].sum():.0f} people ({qs[c].sum() / qs.pred.sum() - 1:+.1%} vs pick 1)")
    say("    (share here = Fri 18's own D share per block x Sat 19's A+E+F, c = 1; partner = Sat 12's D/B per block x Sat 19's B)")
    pd.to_pickle(dict(out=out, sat=qs), os.path.join(ev.CACHE_DIR, "r42", "hiddend.pkl"))
    open(os.path.join(FIG, "round42_hiddend.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
