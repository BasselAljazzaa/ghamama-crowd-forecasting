"""
Round 40 (with the addendum): three single-variable measurements on top of the r39 mirror (board 0.714).
  A. F1-noIsha: F1 with every cycle whose `now` lies in the Isha class [isha+10, isha+60] kept at v2; nothing refitted
     (J LOWO uses round 39's fold gains, T / TL / TW the all-J gains).
  B. F1 on the Friday 13:07 Jumu'ah cycle (the r39 mirror kept it at v2): same gains (no Jumu'ah-specific gain was fitted).
  C. Extension: the same form v2 x exp(g x S3) for D, B, G, H, C after the salam and for every camera A-H before the adhan,
     g per (camera, phase, horizon bucket) on the grid 0..3 fitted on J; each component judged alone on TW, J LOWO, TL;
     light gate (addendum): TW better on every day where the camera is forecast, J LOWO not worse than +0.005 on either week.
Expected scores: round 39's method (methods/r39_real.py): each changed real cycle gets dE = its sum |new - base| x the
efficiency dE / sum |new - base| of a random TW cycle of the same day whose changed rows share a class (phase:prayer); the
denominator = real v2 sum x TW ref error per predicted person; 4000 draws, seed 39; score change = ratio change / 4. For a
measurement against the r39 mirror, the board's 0.714 is drawn uniformly in [0.7135, 0.7145) and the result rounded.
    python methods/r40_eval.py -> reports/figures/round40_eval.txt, cache/r40/eval.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_eval as EV  # noqa: E402
from methods import r39_model as MD  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r40")
FIG = os.path.join(ev.ROOT, "reports", "figures")
WEEKS = EV.W
CAMS = [f"cam_{c}" for c in "ABCDEFGH"]
COMPONENTS = [(c, "after") for c in ("cam_B", "cam_C", "cam_D", "cam_G", "cam_H")] + [(c, "before") for c in CAMS]
RNG_SEED = 39
NDRAW = 4000


def rclass(day, wd, t):
    P = ev.prayer_times(day)
    for p in ("dhuhr", "asr", "maghrib", "isha"):
        hi = 75 if (p == "dhuhr" and wd.startswith("Fri")) else 60
        if P[p] + 10 <= t <= P[p] + hi:
            return "after:" + ("jumuah" if (p == "dhuhr" and wd.startswith("Fri")) else p)
    for p in ("dhuhr", "asr", "maghrib", "isha"):
        if P[p] - 45 <= t <= P[p]:
            return "before:" + ("jumuah" if (p == "dhuhr" and wd.startswith("Fri")) else p)
    return "quiet"


def load():
    B = EV.benches({"AEF": 3, "DH": 3, "BG": 3, "C": 3})        # S = S3 for every camera
    for q in B.values():
        q["rc"] = [rclass(d, w, t) for d, w, t in zip(q.day, q.weekday, q.t)]
        q["isha_now"] = [F1M.is_isha_now(d, n) for d, n in zip(q.day, q.now)]
    return B


def to_cam_gains(g_grp):
    return {(c, "after", hb): v for (grp, hb), v in g_grp.items() if grp == "AEF" for c in F1M.UP}


def pred(q, gains, skip_isha=False):
    g = np.array([gains.get(k, 0.0) for k in zip(q.unit, q.phase, q.hb)])
    if skip_isha:
        g = np.where(q.isha_now.values, 0.0, g)
    return q.v2.values * np.exp(g * q.S.values)


def fit_comp(q, cam, phase):
    g = {}
    r = q[(q.unit == cam) & (q.phase == phase)]
    for hb, s in r.groupby("hb"):
        e = [np.abs(s.v2.values * np.exp(x * s.S.values) - s.y.values).sum() for x in MD.GRID]
        g[(cam, phase, hb)] = float(MD.GRID[int(np.argmin(e))])
    return g


def day_delta(q, col, base="v2"):
    out = {}
    for d, r in q.groupby("day"):
        den = (r.ref_score - r.y).abs().sum()
        out[d] = float(((r[col] - r.y).abs().sum() - (r[base] - r.y).abs().sum()) / den)
    return out


def week_delta(J, col, base="v2"):
    out = {}
    for w, days in WEEKS.items():
        r = J[J.day.isin(days)]
        den = (r.ref_score - r.y).abs().sum()
        out[w] = float(((r[col] - r.y).abs().sum() - (r[base] - r.y).abs().sum()) / den)
    return out


def phase_deltas(q, col, base="v2"):
    out = {}
    for (d, ph), r in q.groupby(["day", "phase"]):
        den = (r.ref_score - r.y).abs().sum()
        out[(d, ph)] = float(((r[col] - r.y).abs().sum() - (r[base] - r.y).abs().sum()) / den)
    return out


def cycles_info(q, col, base="v2"):
    q = q.assign(chg=(q[col] - q[base]).abs(), dE=(q[col] - q.y).abs() - (q[base] - q.y).abs())
    ch = q[q.chg > 1e-9]
    c = ch.groupby(["day", "cyc"]).agg(dE=("dE", "sum"), a=("chg", "sum"), rc=("rc", lambda s: frozenset(s)))
    c["eff"] = c.dE / c.a
    return c


def resample(q, col, base="v2"):
    e = q.assign(e0=(q[base] - q.y).abs(), e1=(q[col] - q.y).abs(), er=(q.ref_score - q.y).abs()).groupby("cyc")[["e0", "e1", "er"]].sum()
    X = e.values
    rng = np.random.default_rng(0)
    k = rng.integers(0, len(X), (2000, len(X)))
    S = X[k].sum(1)
    d = (S[:, 1] - S[:, 0]) / S[:, 2]
    return float(np.percentile(d, 10)), float(np.percentile(d, 90)), float((d > 0).mean())


# ----------------------------- real test -----------------------------
def real_frame():
    from methods import compose as C
    v2 = C.source("v2")
    full, released, holes = ev.load_data()
    parts = []
    for rec in (C.FRI, C.SAT):
        h = holes[(holes.recording == rec) & (holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)]
        h = F1M.frame(released[rec], h.reset_index(drop=True))
        h["day"], h["weekday"] = released[rec].day, released[rec].weekday
        h["v2"] = v2.reindex(h.id).values
        h["rc"] = [rclass(released[rec].day, released[rec].weekday, int(t)) for t in h.minute_of_day]
        parts.append(h)
    return pd.concat(parts, ignore_index=True), v2


def real_pred(R, gains, skip_isha=False, skip_nows=()):
    g = np.array([gains.get(k, 0.0) for k in zip(R.unit, R.phase, R.hb)])
    skip = R.now_minute_of_day.astype(int).isin(list(skip_nows)).values & R.weekday.str.startswith("Fri").values
    if skip_isha:
        skip |= np.array([F1M.is_isha_now(d, int(n)) for d, n in zip(R.day, R.now_minute_of_day)])
    return R.v2.values * np.exp(np.where(skip, 0.0, g) * R.S3.values)


def expected(R, new, base, TWc, den, seed=RNG_SEED):
    """draws of the forecast-ratio change of one day (new vs base), class-matched TW efficiencies."""
    R = R.assign(a=np.abs(new - base))
    ch = R[R.a > 1e-9]
    cyc = ch.groupby("now_minute_of_day").agg(a=("a", "sum"), rc=("rc", lambda s: frozenset(s)), net=("a", "size"))
    pools = {}
    for now, r in cyc.iterrows():
        m = TWc[[len(x & r.rc) > 0 for x in TWc.rc]]
        pools[now] = (m if len(m) else TWc).eff.values
    rng = np.random.default_rng(seed)
    draws = np.array([sum(cyc.a[n] * pools[n][rng.integers(len(pools[n]))] for n in cyc.index) / den
                      for _ in range(NDRAW)])
    return draws, cyc, pools


def bands(scores, cuts):
    s = np.round(scores, 3)
    return {k: float(f(s).mean()) for k, f in cuts.items()}


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    B = load()
    J = B["J"].copy()
    say("# Round 40 evaluation (methods/r40_eval.py). delta = new - base ratio (negative = better). Forecast rows, cameras A-H.")
    # ---------------- F1 and noIsha: fold gains exactly as round 39 ----------------
    gall = to_cam_gains(EV.res_fit(J, False))
    J["f1_lowo"] = np.nan
    J["ni_lowo"] = np.nan
    J["f1_lodo"] = np.nan
    J["ni_lodo"] = np.nan
    for w, days in WEEKS.items():
        te = J.day.isin(days)
        g = to_cam_gains(EV.res_fit(J[~te], False))
        J.loc[te, "f1_lowo"] = pred(J[te], g)
        J.loc[te, "ni_lowo"] = pred(J[te], g, skip_isha=True)
    for d in sorted(J.day.unique()):
        te = J.day == d
        g = to_cam_gains(EV.res_fit(J[~te], False))
        J.loc[te, "f1_lodo"] = pred(J[te], g)
        J.loc[te, "ni_lodo"] = pred(J[te], g, skip_isha=True)
    say("\n## A. F1-noIsha gate table (F1 shown for comparison; nothing refitted)")
    for nm, cl, cd in (("F1", "f1_lowo", "f1_lodo"), ("F1-noIsha", "ni_lowo", "ni_lodo")):
        wd = week_delta(J, cl)
        dd = day_delta(J, cd)
        say(f"  {nm:9s} J LOWO W1 {wd['W1']:+.4f} W2 {wd['W2']:+.4f} | J LODO " + " ".join(f"{k[5:]} {v:+.4f}" for k, v in dd.items()))
    res = {}
    for b in ("T", "TL", "TW"):
        q = B[b]
        q["f1"] = pred(q, gall)
        q["ni"] = pred(q, gall, skip_isha=True)
        for nm, col in (("F1", "f1"), ("F1-noIsha", "ni")):
            dd = day_delta(q, col)
            cells = []
            for d, v in dd.items():
                lo, hi, pw = resample(q[q.day == d], col)
                cells.append(f"{d[5:]} {v:+.4f} (80% [{lo:+.4f}, {hi:+.4f}], P(worse) {pw:.2f})")
            say(f"  {nm:9s} {b:3s} " + " | ".join(cells))
            res[(nm, b)] = dd
    worst = {}
    for nm, (b, col) in (("F1", ("TW", "f1")), ("F1-noIsha", ("TW", "ni"))):
        pdl = phase_deltas(B["TW"], col)
        pdj = phase_deltas(J, {"F1": "f1_lodo", "F1-noIsha": "ni_lodo"}[nm])
        worst[nm] = max(list(pdl.values()) + list(pdj.values()))
        say(f"  {nm:9s} phase deltas TW: " + " ".join(f"{d[5:]}/{p} {v:+.4f}" for (d, p), v in pdl.items() if p == "after")
            + " | J LODO after: " + " ".join(f"{d[5:]} {v:+.4f}" for (d, p), v in pdj.items() if p == "after")
            + f" | worst phase {worst[nm]:+.4f}")
    q = B["TW"]
    left = q[(q.rc == "after:isha") & ~q.isha_now & ((q.ni - q.v2).abs() > 1e-9)]
    say(f"  Isha-class target rows still changed by noIsha on TW (their `now` is before isha+10): {len(left)} rows, "
        f"{left.cyc.nunique()} cycles; on J: {int(((J.rc == 'after:isha') & ~J.isha_now & ((J.ni_lodo - J.v2).abs() > 1e-9)).sum())} rows")
    say("  per prayer class on TW / TL (contribution to the day ratio), F1 vs noIsha:")
    for b in ("TW", "TL", "T"):
        q = B[b]
        den = q.groupby("day").apply(lambda r: (r.ref_score - r.y).abs().sum())
        for col in ("f1", "ni"):
            t = q.assign(dE=(q[col] - q.y).abs() - (q.v2 - q.y).abs()).groupby(["day", "rc"]).dE.sum().unstack().div(den, axis=0)
            t = t[[c for c in t.columns if c.startswith("after")]]
            say(f"    {b} {col}: " + " | ".join(f"{d[5:]} " + " ".join(f"{c[6:]} {v:+.4f}" for c, v in r.items() if np.isfinite(v) and abs(v) > 0)
                                          for d, r in t.iterrows()))
    gates = {"TW Fri": res[("F1-noIsha", "TW")]["2026-09-18"] < 0, "TW Sat": res[("F1-noIsha", "TW")]["2026-09-19"] < 0,
             "J LOWO W1": week_delta(J, "ni_lowo")["W1"] < 0, "J LOWO W2": week_delta(J, "ni_lowo")["W2"] < 0,
             "worst phase <= 0.02": worst["F1-noIsha"] <= 0.02}
    say("  noIsha GATES (round 39 form): " + " | ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in gates.items()))

    # ---------------- C. extension components ----------------
    say("\n## C. Extension components (each alone, on top of v2 = on top of F1, since rows are disjoint)")
    say("   gate: TW better on every day with rows; J LOWO <= +0.005 on both weeks (weeks without rows = n/a)")
    comp_rows = []
    MORE = dict(F1M.F1_GAINS)
    for cam, ph in COMPONENTS:
        gJ = fit_comp(J, cam, ph)
        col = f"x_{cam[-1]}_{ph}"
        J[col] = J.v2
        for w, days in WEEKS.items():
            te = J.day.isin(days)
            g = fit_comp(J[~te], cam, ph)
            J.loc[te, col] = pred(J[te], g)
        wdl = {}
        for w, days in WEEKS.items():
            r = J[J.day.isin(days) & (J.unit == cam)]
            wdl[w] = week_delta(J, col)[w] if len(r) else np.nan
        tw, tl = {}, {}
        for b, dct in (("TW", tw), ("TL", tl), ("T", {})):
            q = B[b]
            q[col] = pred(q, gJ)
            for d, v in day_delta(q, col).items():
                if ((q.day == d) & (q.unit == cam)).any():
                    dct[d] = v
        ok_tw = len(tw) > 0 and all(v < 0 for v in tw.values())
        ok_j = all((not np.isfinite(v)) or v <= 0.005 for v in wdl.values())
        passed = ok_tw and ok_j and any(abs(v) > 0 for v in tw.values())
        comp_rows.append(dict(cam=cam[-1], phase=ph, gains=" ".join(f"{gJ.get((cam, ph, h), 0):.1f}" for h in F1M.HBS),
                              J_W1=wdl["W1"], J_W2=wdl["W2"], TW_Fri=tw.get("2026-09-18", np.nan),
                              TW_Sat=tw.get("2026-09-19", np.nan), TL_Fri=tl.get("2026-09-18", np.nan),
                              TL_Sat=tl.get("2026-09-19", np.nan), passed=passed))
        if passed:
            MORE.update(gJ)
    CT = pd.DataFrame(comp_rows)
    say(CT.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    ext = {k: v for k, v in MORE.items() if k not in F1M.F1_GAINS and v != 0}
    say(f"  passing components -> extension gains: {ext if ext else 'none'}")
    if ext:
        for b in ("TW", "TL", "T"):
            q = B[b]
            q["more"] = pred(q, MORE)
            dd = day_delta(q, "more", base="f1")
            say(f"  extension on top of F1, {b}: " + " ".join(f"{d[5:]} {v:+.4f}" for d, v in dd.items()))
        J["more_lowo"] = np.nan
        for w, days in WEEKS.items():
            te = J.day.isin(days)
            g = to_cam_gains(EV.res_fit(J[~te], False))
            for cam, ph in COMPONENTS:
                if any(k[0] == cam and k[1] == ph for k in ext):
                    g.update(fit_comp(J[~te], cam, ph))
            J.loc[te, "more_lowo"] = pred(J[te], g)
        say("  F1 + extension, J LOWO vs F1: " + " ".join(f"{k} {v:+.4f}" for k, v in week_delta(J, "more_lowo", "f1_lowo").items()))
    pd.to_pickle(dict(MORE=MORE, ext=ext, comps=CT), os.path.join(OUT, "more_gains.pkl"))

    # ---------------- real test and expected scores ----------------
    say("\n## Real test: per-cycle change and expected scores")
    R, v2 = real_frame()
    R["f1"] = real_pred(R, F1M.F1_GAINS, skip_nows=(787,))
    R["ni"] = real_pred(R, F1M.F1_GAINS, skip_isha=True, skip_nows=(787,))
    R["jum"] = real_pred(R, F1M.F1_GAINS)                       # F1 incl. Friday 13:07
    R["more"] = real_pred(R, MORE, skip_nows=(787,))
    TW = B["TW"]
    TW["jum_base"] = TW.f1
    rpp = {d: float((TW[TW.day == d].ref_score - TW[TW.day == d].y).abs().sum() / TW[TW.day == d].v2.sum()) for d in TW.day.unique()}
    for d, r in R.groupby("day"):
        say(f"\n  {d} ({r.weekday.iloc[0]}), net change per cycle (people) vs v2: F1 | noIsha | F1 incl. 13:07 | F1 + extension")
        for now, c in r.groupby("now_minute_of_day"):
            n = int(now)
            vals = [(c[k] - c.v2).sum() for k in ("f1", "ni", "jum", "more")]
            if any(abs(v) > 1e-6 for v in vals):
                say(f"    {n // 60:02d}:{n % 60:02d} ({n}) classes {sorted(set(c.rc[(c[['f1', 'jum', 'more']].sub(c.v2, axis=0).abs() > 1e-9).any(axis=1)]))}"
                    f" | " + " | ".join(f"{v:+8.1f}" for v in vals) + f" | S3 {c.S3.iloc[0]:+.3f}")
    out = {}
    for d in sorted(R.day.unique()):
        r = R[R.day == d].reset_index(drop=True)
        tw = TW[TW.day == d]
        den = float(r.v2.sum() * rpp[d])
        cF1 = cycles_info(tw, "f1")
        cNI = cycles_info(tw, "ni", base="f1")       # undoing F1 on Isha cycles: efficiency of noIsha vs F1 on TW
        say(f"\n  {d}: denominator {den:.0f} (TW ref error per predicted person {rpp[d]:.4f})")
        for nm, new, base, pools in (("F1 vs v2", r.f1, r.v2, cF1), ("noIsha vs v2", r.ni, r.v2, cF1),
                                     ("noIsha vs F1", r.ni, r.f1, cNI), ("13:07 added (vs F1)", r.jum, r.f1, cF1)):
            dr, cyc, pl = expected(r, new.values, base.values, pools.loc[d] if d in pools.index.get_level_values(0) else pools, den)
            out[(d, nm)] = dr
            say(f"    {nm:22s}: ratio change mean {dr.mean():+.4f}, 80% [{np.percentile(dr, 10):+.4f}, {np.percentile(dr, 90):+.4f}],"
                f" P(worse) {(dr > 0).mean():.2f}; score {dr.mean() / 4:+.4f} [{np.percentile(dr, 10) / 4:+.4f}, "
                f"{np.percentile(dr, 90) / 4:+.4f}]; cycles " + "; ".join(f"{int(n) // 60:02d}:{int(n) % 60:02d} |chg| {cyc.a[n]:.0f} "
                                                                     f"pool n{len(pl[n])} eff {pl[n].mean():+.3f}" for n in cyc.index))
        if ext:
            tw = tw.assign(more=pred(tw, MORE))
            cM = cycles_info(tw, "more", base="f1")
            if len(cM):
                dr, cyc, pl = expected(r, r.more.values, r.f1.values, cM.loc[d] if d in cM.index.get_level_values(0) else cM, den)
                out[(d, "extension vs F1")] = dr
                say(f"    {'extension vs F1':22s}: ratio change mean {dr.mean():+.4f}, 80% [{np.percentile(dr, 10):+.4f}, "
                    f"{np.percentile(dr, 90):+.4f}], P(worse) {(dr > 0).mean():.2f}; score {dr.mean() / 4:+.4f} "
                    f"[{np.percentile(dr, 10) / 4:+.4f}, {np.percentile(dr, 90) / 4:+.4f}]")
    rng = np.random.default_rng(1)
    u = rng.uniform(0.7135, 0.7145, NDRAW)
    say("\n## Mirror bands")
    fr = out[("2026-09-18", "noIsha vs v2")]
    sc = 0.724 + fr / 4
    say("  noIsha mirror from base 0.724 (round 40 bands): " + str({k: round(v, 2) for k, v in bands(sc, {
        "<=0.719": lambda s: s <= 0.719, "0.720-0.728": lambda s: (s >= 0.720) & (s <= 0.728), ">0.728": lambda s: s > 0.728}).items()})
        + f"; expected {sc.mean():.4f} [{np.percentile(sc, 10):.4f}, {np.percentile(sc, 90):.4f}]")
    for nm, key, cuts in (("noIsha vs the r39 mirror (addendum)", "noIsha vs F1",
                           {"<=0.712": lambda s: s <= 0.712, "0.713-0.715": lambda s: (s >= 0.713) & (s <= 0.715), ">=0.716": lambda s: s >= 0.716}),
                          ("13:07 mirror", "13:07 added (vs F1)", {"<=0.711": lambda s: s <= 0.711, ">0.711": lambda s: s > 0.711}),
                          ("extension mirror", "extension vs F1", {"<=0.711": lambda s: s <= 0.711, "0.712-0.714": lambda s: (s >= 0.712) & (s <= 0.714), ">=0.715": lambda s: s >= 0.715})):
        if ("2026-09-18", key) not in out:
            continue
        sc = u + out[("2026-09-18", key)] / 4
        say(f"  {nm}: expected {sc.mean():.4f}, 80% [{np.percentile(sc, 10):.4f}, {np.percentile(sc, 90):.4f}]; bands "
            + str({k: round(v, 2) for k, v in bands(sc, cuts).items()}))
    # 13:07: the pool holds only 3 TW cycles, so show the score for a range of efficiencies instead of a range from draws
    r = R[R.day == "2026-09-18"]
    a1307 = float((r.jum - r.f1).abs().sum())
    den = float(r.v2.sum() * rpp["2026-09-18"])
    say(f"  13:07 sensitivity (|change| {a1307:.0f} people, denominator {den:.0f}; score = 0.714 + eff x |change| / den / 4): "
        + " ".join(f"eff {e:+.2f} -> {0.714 + e * a1307 / den / 4:.4f}" for e in (-1.0, -0.964, -0.75, -0.5, -0.31, -0.25, 0.0, 0.25, 0.5))
        + f"; the rule (<= 0.711) needs eff <= {-(0.0030) * 4 * den / a1307:+.2f} (from 0.7140)")
    pd.to_pickle(dict(R=R, out=out, J=J), os.path.join(OUT, "eval.pkl"))
    open(os.path.join(FIG, "round40_eval.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
