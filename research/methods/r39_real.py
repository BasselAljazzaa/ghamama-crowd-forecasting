"""
Round 39: F1 (A/E/F crowd momentum, d = 3, gains fitted on all J) on the REAL test forecast rows, and the expected
board change from class-matched test-week (TW) cycles.
  real rows: test.csv forecast holes, v2 = compose source "v2" (the forecast part of every file of the pair), features from
  the released view with rows <= now only (methods/r39_flow.features). Friday: the 13:07 cycle (now 787) stays v2.
  expected change of a day's forecast ratio: 4000 draws; each real cycle that F1 changes gets dE = (its sum |F1 - v2|) x the
  efficiency dE / sum|pred - v2| of a random TW cycle of the same day and after-phase prayer class (bounded in [-1, 1]);
  denominator = real v2 sum x (TW ref error per predicted person). score change = ratio change / 4.
    python methods/r39_real.py -> reports/figures/round39_real.txt, cache/r39/real_f1.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_flow as FL  # noqa: E402
from methods import r39_model as MD  # noqa: E402
from methods import r39_eval as EV  # noqa: E402

D_AEF = 3
DELAYS = {"AEF": D_AEF, "DH": 4, "BG": 5, "C": 1}
FRI_SKIP_NOW = 787
OUT = os.path.join(ev.CACHE_DIR, "r39")
FIG = os.path.join(ev.ROOT, "reports", "figures")


def pclass(day, wd, t):
    P = ev.prayer_times(day)
    for p in ("dhuhr", "asr", "maghrib", "isha"):
        hi = 75 if (p == "dhuhr" and wd.startswith("Fri")) else 60
        if P[p] + 10 <= t <= P[p] + hi:
            return "jumuah" if (p == "dhuhr" and wd.startswith("Fri")) else p
    return "-"


def gains():
    B = EV.benches(DELAYS)
    return EV.res_fit(B["J"], False), B


def real_rows():
    from methods import compose as C
    full, released, holes = ev.load_data()
    h = C.holes()
    h = h[(h.kind == "forecast") & h.unit.isin(ev.SCORED_UNITS)].copy()
    h = h.rename(columns={"recording": "view", "now_minute_of_day": "now", "horizon": "h", "minute_of_day": "t"})
    for c in ("now", "h", "t"):
        h[c] = h[c].astype(int)
    h["v2"] = C.source("v2").reindex(h.id).values
    h["y"] = np.nan
    h["ref_score"] = np.nan
    views = {n: released[n] for n in h.view.unique()}
    h = FL.features(h.reset_index(drop=True), views)
    return MD.prep(h, DELAYS)


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    g, B = gains()
    say(f"# Round 39: F1 on the real test (d = {D_AEF}); gains (all J): {g}")
    R = real_rows()
    R["f1"] = MD.apply(R, g)
    fri = R.weekday.str.startswith("Fri")
    R.loc[fri & (R.now == FRI_SKIP_NOW), "f1"] = R.loc[fri & (R.now == FRI_SKIP_NOW), "v2"]
    R["chg"] = R.f1 - R.v2
    R["pc"] = [pclass(d, w, t) for d, w, t in zip(R.day, R.weekday, R.t)]
    R.to_pickle(os.path.join(OUT, "real_f1.pkl"))
    for day, q in R.groupby("day"):
        say(f"\n## {day} ({q.weekday.iloc[0]}): net change per cycle (people, summed over rows), abs change, rows changed")
        P = ev.prayer_times(day)
        for now, c in q.groupby("now"):
            ch = c[c.chg.abs() > 1e-6]
            S = c.groupby("unit").S.first()
            say(f"  now {now // 60:02d}:{now % 60:02d} ({now:4d}) classes {sorted(set(c.pc) - {'-'})} | net {c.chg.sum():+8.1f}"
                f" | abs {c.chg.abs().sum():7.1f} | rows {len(ch):3d}/{len(c):3d} | v2 sum {c.v2.sum():8.1f}"
                f" | S(A/E/F crowd, d=3) {S.get('cam_A', np.nan):+.3f}" + ("  (kept = v2)" if day.endswith("18") and now == FRI_SKIP_NOW else ""))
        say(f"  per camera net: " + "  ".join(f"{u[-1]} {v:+.1f}" for u, v in q.groupby("unit").chg.sum().items()))
        say(f"  total net {q.chg.sum():+.1f} | total abs {q.chg.abs().sum():.1f} | v2 total {q.v2.sum():.1f}")
    # expected change from class-matched TW cycles
    TW = B["TW"].copy()
    TW["pred"] = MD.apply(TW, g)
    TW["pc"] = [pclass(d, w, t) for d, w, t in zip(TW.day, TW.weekday, TW.t)]
    TW["dE"] = (TW.pred - TW.y).abs() - (TW.v2 - TW.y).abs()
    TW["rE"] = (TW.ref_score - TW.y).abs()
    rng = np.random.default_rng(39)
    say("\n## Expected change of the forecast ratio and of the score (= ratio change / 4), class-matched TW cycles")
    res = {}
    for day, q in R.groupby("day"):
        tw = TW[TW.day == day]
        tw = tw.assign(aC=(tw.pred - tw.v2).abs())
        cyc = tw.groupby("cyc").agg(dE=("dE", "sum"), rE=("rE", "sum"), aC=("aC", "sum"),
                                    pcs=("pc", lambda s: tuple(sorted(set(s) - {"-"}))))
        cyc = cyc[cyc.aC > 1e-6].assign(eff=lambda x: x.dE / x.aC)
        rpp = float(tw.rE.sum() / tw.v2.sum())        # TW ref error per predicted person
        den_real = float(q.v2.sum() * rpp)
        changed = [(now, tuple(sorted(set(c.loc[c.chg.abs() > 1e-6, "pc"]) - {"-"}))) for now, c in q.groupby("now")
                   if (c.chg.abs() > 1e-6).any()]
        pools = {}
        for now, pcs in changed:
            m = cyc[[any(p in x for p in pcs) for x in cyc.pcs]] if pcs else cyc
            pools[now] = m.eff.values if len(m) else cyc.eff.values
        absr = q.groupby("now").chg.apply(lambda s: s.abs().sum())
        draws = []
        for _ in range(4000):
            num = sum(absr[n] * pools[n][rng.integers(len(pools[n]))] for n, _ in changed)
            draws.append(num / den_real)
        draws = np.array(draws)
        res[day] = draws
        say(f"  {day}: changed cycles {[f'{n // 60:02d}:{n % 60:02d} {p}' for n, p in changed]}")
        say(f"     TW ref error per predicted person {rpp:.4f} -> real denominator {den_real:.0f} (real v2 sum {q.v2.sum():.0f})")
        say(f"     pools (TW cycles of the class with a change; efficiency = dE / sum|pred - v2|): " + "; ".join(
            f"{n // 60:02d}:{n % 60:02d} abs chg {absr[n]:.0f}, n{len(pools[n])} mean eff {pools[n].mean():+.3f}" for n, _ in changed))
        say(f"     ratio change mean {draws.mean():+.4f}, 80% [{np.percentile(draws, 10):+.4f}, {np.percentile(draws, 90):+.4f}],"
            f" P(worse) {(draws > 0).mean():.2f} -> score change {draws.mean() / 4:+.4f} "
            f"80% [{np.percentile(draws, 10) / 4:+.4f}, {np.percentile(draws, 90) / 4:+.4f}]")
    pd.to_pickle(res, os.path.join(OUT, "real_f1_draws.pkl"))
    fr = res.get("2026-09-18")
    if fr is not None:
        sc = 0.724 + fr / 4
        say(f"  mirror bands (score rounded to 3 decimals): P(<= 0.719) {(np.round(sc, 3) <= 0.719).mean():.2f} | "
            f"P(0.720-0.728) {((np.round(sc, 3) >= 0.720) & (np.round(sc, 3) <= 0.728)).mean():.2f} | "
            f"P(> 0.728) {(np.round(sc, 3) > 0.728).mean():.2f}")
        say(f"\n  Friday mirror (base sub_r22_fri_miss.csv = 0.724): expected {0.724 + fr.mean() / 4:.4f}, "
            f"80% [{0.724 + np.percentile(fr, 10) / 4:.4f}, {0.724 + np.percentile(fr, 90) / 4:.4f}]")
    open(os.path.join(FIG, "round39_real.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def audit():
    """Causality audit: for every real cycle, rows after `now` of the released view are replaced by random values; the F1
    prediction must not move (max abs difference reported)."""
    g, _ = gains()
    R = real_rows()
    base = MD.apply(R, g)
    full, released, holes = ev.load_data()
    rng = np.random.default_rng(7)
    out = np.full(len(R), np.nan)
    for (vn, now), q in R.groupby(["view", "now"]):
        V = released[vn].values.copy()
        V[now + 1:] = rng.uniform(0, 500, V[now + 1:].shape)
        rec = ev.Recording(vn, released[vn].day, released[vn].weekday, V)
        cols = ["view", "now", "unit", "h", "t", "day", "weekday", "kind", "id", "v2", "y", "ref_score"]
        f = MD.prep(FL.features(q[cols].reset_index(drop=True), {vn: rec}), DELAYS)
        out[q.index.values] = MD.apply(f, g)
    d = float(np.nanmax(np.abs(out - base)))
    print("causality audit: max |F1(scrambled after now) - F1| =", d)
    return d


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        audit()
    else:
        main()
