"""
Round 15, task B, stage O: judge each onset estimate in minutes (reports/round_15_designs.md, section 2).

Unit: one (target, now, camera) cycle in an ordinary exit window with a true onset (r12_models.surges on the truth).
Sets: S = FBR+-Sat (dense) + J-Sat; F = J-Fri (Isha) + JL-Fri (Sep 11, leave-one-day-out templates);
R = the real Isha cycles (Sep 18 now 20:25, Sep 19 now 20:29), whose rise is in the released block before `now`:
leaders A/E/F against the task A3 fit of that exit (whole released table, evaluation only).
Output: reports/figures/round15_onset.txt, cache/r15_onset_eval.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r15_onset as O  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round15_onset.txt")


def cycles(df):
    d = df[df.win == 1].drop_duplicates(["recording", "now_minute_of_day", "unit"]).copy()
    d["x_now"] = d.now_minute_of_day - d.apply(lambda r: O.D.E_of(r.day, r.weekday)[min(
        O.D.E_of(r.day, r.weekday), key=lambda q: abs(O.D.E_of(r.day, r.weekday)[q] - r.now_minute_of_day))], axis=1)
    return d


def mae_table(d, say, title):
    q = d[np.isfinite(d.o_true)]
    say(f"\n{title}: {len(q)} cycles x cameras")
    if not len(q):
        return {}
    res = {x: float(np.mean(np.abs(q[f"o_{x}"] - q.o_true))) for x in O.EST}
    say("   MAE (min): " + "  ".join(f"{x} {v:.2f}" for x, v in res.items()))
    pre = q.x_now < q.o_true
    for lab, m in (("now before the onset", pre), ("now at/after the onset", ~pre)):
        if m.sum():
            say(f"   {lab:24s} n={m.sum():4d}: " + "  ".join(f"{x} {np.mean(np.abs(q[f'o_{x}'][m] - q.o_true[m])):.2f}" for x in O.EST))
    say("   mean signed error (estimate - truth): " + "  ".join(f"{x} {np.mean(q[f'o_{x}'] - q.o_true):+.2f}" for x in O.EST))
    for c, g in q.groupby("cls"):
        say(f"   {c:8s} n={len(g):4d}: " + "  ".join(f"{x} {np.mean(np.abs(g[f'o_{x}'] - g.o_true)):.2f}" for x in O.EST))
    return res


def main():
    lines = []
    say = C.say_to(lines)
    L = {b: cycles(pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r15_onset__{b}.pkl")))
         for b in ("dense", "both_weeks_jit", "JL", "testweek", "real")}
    # designs section 2: only cycles "where A1 gives a true onset" (A1 requires the whole exit to be recorded; this
    # drops Sep 5 Maghrib, whose exit starts before the 19:00 recording)
    X = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r15_delays.pkl"))["X"]
    valid = set(zip(X.day, X.c, X.unit))
    n0 = {b: int(np.isfinite(d.o_true).sum()) for b, d in L.items()}
    for b, d in L.items():
        bad = ~pd.Series([k in valid for k in zip(d.day, d.cls, d.unit)], index=d.index)
        d.loc[bad, "o_true"] = np.nan
    say("cycles with a true onset before / after the A1 coverage filter: "
        + ", ".join(f"{b} {n0[b]} -> {int(np.isfinite(d.o_true).sum())}" for b, d in L.items()))
    say("# Round 15 task B, stage O: onset error (minutes; estimate vs the true onset of the same camera)")
    say("estimators: " + ", ".join(O.EST) + "  (R12 = round 12's SS onset)")
    S = pd.concat([L["dense"][L["dense"].layout == "Sat"], L["both_weeks_jit"][L["both_weeks_jit"].layout == "Sat"]])
    F = pd.concat([L["both_weeks_jit"][L["both_weeks_jit"].layout == "Fri"], L["JL"]])
    res = {}
    res["S"] = mae_table(S, say, "S = FBR+-Sat + J-Sat")
    mae_table(L["dense"][L["dense"].layout == "Sat"], say, "   (FBR+-Sat alone)")
    mae_table(L["both_weeks_jit"][L["both_weeks_jit"].layout == "Sat"], say, "   (J-Sat alone)")
    res["F"] = mae_table(F, say, "F = J-Fri (Isha) + JL-Fri")
    mae_table(L["both_weeks_jit"][L["both_weeks_jit"].layout == "Fri"], say, "   (J-Fri alone)")
    mae_table(L["JL"], say, "   (JL-Fri alone)")

    # R: real Isha cycles, leaders vs the A3 fit
    A = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r15_delays.pkl"))
    R4 = A["R4"]
    r = L["real"]
    say("\nR = real Isha cycles (leaders A/E/F; truth = task A3 fit of the released exit, whole table)")
    rr = []
    for day, now in (("2026-09-18", 1225), ("2026-09-19", 1229)):
        fit = float(R4[(R4.day == day) & (R4.prayer == "isha")].fit.iloc[0])
        q = r[(r.day == day) & (r.now_minute_of_day == now) & r.unit.isin(["cam_A", "cam_E", "cam_F"])]
        E = O.D.E_of(day, q.weekday.iloc[0])["isha"]
        row = {"day": day, "now": now, "fit_rel_E": fit - E}
        for x in O.EST:
            row[x] = float(np.mean(np.abs(q[f"o_{x}"] + E - fit)))
        rr.append(row)
    RR = pd.DataFrame(rr)
    say(RR.round(2).to_string(index=False))
    a4 = A["A4"]
    q = a4[a4.n_prev > 0]
    pd_ok = q.e_upd.abs().mean() <= q.e_prior.abs().mean()
    say(f"A4 (PD's prior part vs P0 on the real week, n = {len(q)}): MAE {q.e_upd.abs().mean():.2f} vs {q.e_prior.abs().mean():.2f}"
        f" -> {'not worse' if pd_ok else 'WORSE'}")

    # the rule
    say("\n## Rule O (designs section 2): vs R12, MAE drop >= 0.5 min and >= 10% on S and on F; R each cycle within 1 min "
        "of R12 or better; PD's prior part not worse than P0 on A4")
    passing = []
    for x in O.EST:
        if x == "R12":
            continue
        cond = []
        for s in ("S", "F"):
            d = res[s]["R12"] - res[s][x]
            cond.append(d >= 0.5 and d >= 0.10 * res[s]["R12"])
        rok = all(RR[x] <= RR["R12"] + 1.0)
        uses_pd = x in ("PD", "R12PD", "CP", "CS")
        ok = all(cond) and rok and (pd_ok or not uses_pd)
        say(f"   {x:6s} S {res['S'][x]:.2f} (R12 {res['S']['R12']:.2f}) {'ok' if cond[0] else 'no'};  F {res['F'][x]:.2f} "
            f"(R12 {res['F']['R12']:.2f}) {'ok' if cond[1] else 'no'};  R {'ok' if rok else 'no'}  -> {'PASS' if ok else 'fail'}")
        if ok:
            passing.append(x)
    say(f"passing: {passing or 'none'}")
    pd.to_pickle(dict(res=res, RR=RR, passing=passing), os.path.join(ev.CACHE_DIR, "r15_onset_eval.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
