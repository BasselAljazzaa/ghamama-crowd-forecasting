"""
Round 42 section 4.0 / 4.1: the cross-day chain for the test-week level of hidden D on Saturday.
No test-week day releases D with B/G, but Fri 18 releases D (+ A/E/F) and Sat 19 releases B/G (+ A/E/F). Shares s_X(day, block)
= sum X / sum (A+E+F) over the minutes of a block where both are released; blocks = the 12 Saturday hidden-D blocks, mapped
to every other day by prayer alignment (evaluation.prayer_warp).
  chain:  s_D(Sat 19) = s_D(Fri 18) x c,   c = training Friday -> Saturday correction of s_D (week 1, week 2, both, or 1)
  check:  the same chain predicts each training Saturday from its Friday with the OTHER week's correction (and c = 1)
  compare with the level of our two picks: sum pred_D / sum (A+E+F) on Sat 19 (pick 1 sub_r40_sat_m_flow_noisha, pick 2 hedge)
Also the D/B and D/G partner ratios on the training weeks (same-mount partner model, 4.0) and their stability.
    python methods/r42_dchain.py -> reports/figures/round42_dchain.txt, cache/r42/dchain.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
SAT, FRI = "2026-09-19", "2026-09-18"
DAYS = {"2026-09-04": ["20260904_1105"], "2026-09-05": ["20260905_0426", "20260905_1124", "20260905_1900"],
        "2026-09-11": ["20260911_1100"], "2026-09-12": ["20260912_1100"]}
UA = ["cam_A", "cam_E", "cam_F"]


def merged(full, keys):
    V = np.full((1440, len(ev.UNITS)), np.nan)
    for k in keys:
        V = np.where(np.isfinite(V), V, full[k].values)
    return V


def blocks_sat(holes):
    hd = np.sort(holes[(holes.recording == "20260919_1100") & (holes.unit == "cam_D") & (holes.kind == "hidden")].minute_of_day
                 .astype(int).values)
    parts = np.split(hd, np.flatnonzero(np.diff(hd) > 1) + 1)
    return [(int(p[0]), int(p[-1])) for p in parts]


def share(V, a, b, cam):
    t = np.arange(a, b + 1)
    x = V[t, ev.UI[cam]]
    u = V[t][:, [ev.UI[c] for c in UA]].sum(1)
    ok = np.isfinite(x) & np.isfinite(V[t][:, [ev.UI[c] for c in UA]]).all(1)
    return (float(x[ok].sum()), float(u[ok].sum()), int(ok.sum()))


def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    full, rel, holes = ev.load_data()
    V = {d: merged(full, k) for d, k in DAYS.items()}
    V[FRI], V[SAT] = rel["20260918_1100"].values, rel["20260919_1100"].values
    B = blocks_sat(holes)
    rows = []
    for d, X in V.items():
        for k, (a, b) in enumerate(B):
            aa, bb = (a, b) if d == SAT else (int(round(float(ev.prayer_warp(SAT, d, a)))), int(round(float(ev.prayer_warp(SAT, d, b)))))
            for cam in ("cam_D", "cam_B", "cam_G"):
                x, u, n = share(X, aa, bb, cam)
                rows.append(dict(day=d, block=k, a=aa, b=bb, cam=cam, x=x, u=u, n=n))
    S = pd.DataFrame(rows)
    S["s"] = S.x / S.u.where(S.n >= 5)
    say("# Round 42 section 4.0: cross-day chain for the Saturday hidden-D level (methods/r42_dchain.py)")
    say(f"  blocks = the 12 Saturday hidden-D blocks {B}, prayer-aligned to each day; share = sum cam / sum (A+E+F), >= 5 minutes")
    P = S.pivot_table(index=["cam", "block"], columns="day", values="s")
    say("\n## Shares per block (cam / (A+E+F))")
    say(P.round(3).to_string())
    # day-level shares (pooled over blocks with data on both days of a pair)
    def pooled(cam, d, blocks):
        q = S[(S.cam == cam) & (S.day == d) & S.block.isin(blocks) & (S.n >= 5)]
        return q.x.sum() / q.u.sum() if len(q) else np.nan
    def common(cam, days):
        ok = None
        for d in days:
            bl = set(S[(S.cam == cam) & (S.day == d) & (S.n >= 5)].block)
            ok = bl if ok is None else ok & bl
        return sorted(ok)
    say("\n## Chain on the training weeks (truth known): predict Saturday s_D from Friday s_D x correction")
    res = []
    for (fri, sat), (ofri, osat) in ((("2026-09-11", "2026-09-12"), ("2026-09-04", "2026-09-05")),
                                     (("2026-09-04", "2026-09-05"), ("2026-09-11", "2026-09-12"))):
        bl = common("cam_D", [fri, sat])
        blo = common("cam_D", [ofri, osat, fri, sat])
        sf, ss = pooled("cam_D", fri, bl), pooled("cam_D", sat, bl)
        c_other = pooled("cam_D", osat, blo) / pooled("cam_D", ofri, blo) if blo else np.nan
        say(f"  {sat} from {fri}: blocks {bl}; true s_D {ss:.3f}; c = 1 -> {sf:.3f} (error {sf / ss - 1:+.1%}); other week's c "
            f"{c_other:.3f} (on blocks {blo}) -> {sf * c_other:.3f} (error {sf * c_other / ss - 1:+.1%})")
        res.append(dict(target=sat, true=ss, c1=sf, c_other=c_other, chain=sf * c_other))
    for cam in ("cam_B", "cam_G"):
        for w in (("2026-09-04", "2026-09-05"), ("2026-09-11", "2026-09-12")):
            bl = common(cam, list(w))
            say(f"  ({cam} share Friday -> Saturday, {w[0]} -> {w[1]}, blocks {bl}): {pooled(cam, w[0], bl):.3f} -> {pooled(cam, w[1], bl):.3f}")
    # the test week
    say("\n## Test week")
    blD = common("cam_D", [FRI])
    sD18 = pooled("cam_D", FRI, blD)
    bl2 = common("cam_D", ["2026-09-11", "2026-09-12"])
    c2 = pooled("cam_D", "2026-09-12", bl2) / pooled("cam_D", "2026-09-11", bl2)
    bl1 = common("cam_D", ["2026-09-04", "2026-09-05"])
    c1 = pooled("cam_D", "2026-09-05", bl1) / pooled("cam_D", "2026-09-04", bl1) if bl1 else np.nan
    say(f"  s_D Fri 18 (blocks {blD}) {sD18:.3f}; correction week 2 {c2:.3f} (blocks {bl2}), week 1 {c1:.3f} (blocks {bl1})")
    # B/G test-week shares vs training (does the test week look like week 2?)
    for cam in ("cam_B", "cam_G"):
        bl = common(cam, [SAT, "2026-09-12"])
        say(f"  {cam}: share Sat 19 {pooled(cam, SAT, bl):.3f} vs Sat 12 {pooled(cam, '2026-09-12', bl):.3f} (blocks {bl})")
    bl = common("cam_D", [FRI, "2026-09-11"])
    say(f"  cam_D: share Fri 18 {pooled('cam_D', FRI, bl):.3f} vs Fri 11 {pooled('cam_D', '2026-09-11', bl):.3f} (blocks {bl})")
    # our picks' Saturday D level
    hD = holes[(holes.recording == "20260919_1100") & (holes.unit == "cam_D") & (holes.kind == "hidden")]
    Vs = V[SAT]
    picks = {"pick 1 (sub_r40_sat_m_flow_noisha)": "sub_r40_sat_m_flow_noisha.csv",
             "pick 2 (sub_r40_sat_mh_flow_noisha_hedge)": "sub_r40_sat_mh_flow_noisha_hedge.csv",
             "v2": "submission_v2.csv"}
    say("  level of hidden D on Sat 19 = sum pred_D / sum (A+E+F) over the same minutes (all 12 blocks):")
    t = hD.minute_of_day.astype(int).values
    u = Vs[t][:, [ev.UI[c] for c in UA]]
    ok = np.isfinite(u).all(1)
    lev = {}
    for nm, f in picks.items():
        p = os.path.join(ev.ROOT, "submissions", f)
        if not os.path.exists(p):
            continue
        pr = pd.read_csv(p).set_index("id").people.reindex(hD.id).values
        lev[nm] = pr[ok].sum() / u[ok].sum()
        say(f"    {nm}: {lev[nm]:.3f} (n {int(ok.sum())})")
    # chain estimates on the same minutes: pooled per block, weighted by Sat 19 A+E+F in that block
    est = {}
    for nm, c in (("chain c = 1", 1.0), ("chain c week 2", c2), ("chain c week 1", c1), ("chain c mean", np.nanmean([c1, c2]))):
        if not np.isfinite(c):
            continue
        num = den = 0.0
        for k, (a, b) in enumerate(B):
            sk = S[(S.cam == "cam_D") & (S.day == FRI) & (S.block == k)]
            s_k = float(sk.s.iloc[0]) if len(sk) and np.isfinite(sk.s.iloc[0]) else sD18
            tt = np.arange(a, b + 1)
            uk = Vs[tt][:, [ev.UI[x] for x in UA]]
            okk = np.isfinite(uk).all(1)
            num += s_k * c * uk[okk].sum()
            den += uk[okk].sum()
        est[nm] = num / den
        say(f"    {nm}: {est[nm]:.3f}" + ("" if nm == "chain c = 1" else f" (c {c:.3f})") + "; vs pick 1 "
            + f"{est[nm] / lev.get('pick 1 (sub_r40_sat_m_flow_noisha)', np.nan) - 1:+.1%}, vs pick 2 "
            + f"{est[nm] / lev.get('pick 2 (sub_r40_sat_mh_flow_noisha_hedge)', np.nan) - 1:+.1%}")
    # partner ratios on the training weeks
    say("\n## Same-mount partner ratios on the training weeks (D / B, D / G per block; stability across days)")
    for cam in ("cam_B", "cam_G"):
        q = S[S.cam.isin(["cam_D", cam])].pivot_table(index=["day", "block"], columns="cam", values="x")
        qn = S[S.cam.isin(["cam_D", cam])].pivot_table(index=["day", "block"], columns="cam", values="n")
        r = (q["cam_D"] / q[cam]).where((qn["cam_D"] >= 5) & (qn[cam] >= 5))
        say(f"  D/{cam[-1]}: " + "; ".join(f"{d}: " + " ".join(f"{v:.2f}" for v in r.loc[d].values) for d in DAYS if d in r.index.get_level_values(0)))
    pd.to_pickle(dict(S=S, res=res, est=est, lev=lev, c1=c1, c2=c2, sD18=sD18), os.path.join(ev.CACHE_DIR, "r42", "dchain.pkl"))
    open(os.path.join(FIG, "round42_dchain.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
