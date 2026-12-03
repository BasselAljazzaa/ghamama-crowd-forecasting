"""
Round 28, task C candidate (pick 2 only, my explicit decision needed): the imam-aware exit timing on the REAL
Saturday forecast rows ("aw": v2 predicted with Sat 19's prayer clock moved by the imam-expected delay, used only for
rows whose target minute lies in an exit window adhan + R_p - 5 .. + 25 of a shifted prayer; v2 elsewhere).

Inputs: train.csv full days (their measured exit delays), Fri 18's released blocks (its Maghrib / Isha delays: same imams
as Sat 19, an earlier day), the weekly imam schedule (public, published before the week). Sat 19's own rows are never
used for the shift; forecast holes see Sat 19 only up to `now` (harness truncation).
  python methods/r28_files.py real    -> cache/r28/imam_real.pkl (+ checks: refit == submission_v2.csv; scramble audit)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import r28_imam as I  # noqa: E402

REAL = os.path.join(ev.CACHE_DIR, "r28", "imam_real.pkl")
SAT = ev.LAYOUTS["Sat"]


def scrambler(seed=0):
    rng = np.random.default_rng(seed)

    def fn(view, now):
        vv = view.values.copy()
        tail = vv[now + 1:]
        tail *= rng.uniform(0.2, 5, tail.shape)
        tail[rng.random(tail.shape) < 0.1] = np.nan
        vv[now + 1:] = tail
        return ev.Recording(view.name, view.day, view.weekday, vv)
    return fn


def real():
    from baselines import V2Algorithm
    f = ev.real_fold()
    t = [x for x in f.targets if x.view.name == SAT][0]
    D = I.day_table(f, [t])
    Rp = {p: float(np.mean([q[p] for q in D.values() if p in q])) for p in I.PRAYERS if any(p in q for q in D.values())}
    E = I.expected(t.view.day, D)
    pri = R.exit_priors(f.train.full)
    sa = {p: E[p] - R.prior_of(pri, R.SS.pclass(p, "Sat"), "Sat") for p in E}
    print("measured delays", {d: {p: round(v, 1) for p, v in q.items()} for d, q in D.items()})
    print("Sat 19 imam-expected", {p: round(v, 1) for p, v in E.items()}, "shift", {p: round(v, 2) for p, v in sa.items()},
          "R_p", {p: round(v, 1) for p, v in Rp.items()})
    h = t.holes[(t.holes.kind == "forecast")].reset_index(drop=True)
    tt = ev.Target(t.view, None, h, t.layout)
    a = V2Algorithm(0).fit(f.train)
    base = ev.predict_target(a, tt)
    v2file = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    dmax = float(np.abs(np.round(base, 3) - v2file.reindex(h.id).values).max())
    print("refit v2 vs submission_v2.csv, max |diff| after rounding:", dmax)
    assert dmax < 5e-4, "refit v2 differs from the v2 file"
    with R.clock({t.view.day: sa}):
        sh = ev.predict_target(a, tt)
        sh_scr = ev.predict_target(a, tt, view_fn=scrambler(0))
    audit = float(np.abs(sh - sh_scr).max())
    print("scramble audit (rows after now scrambled, shifted clock): max |change| =", audit)
    assert audit == 0.0, "causality audit failed"
    P = ev.prayer_times(t.view.day)
    inw = np.zeros(len(h), bool)
    for p in E:
        x = h.minute_of_day.values - (P[p] + Rp[p])
        inw |= (x >= I.WIN[0]) & (x <= I.WIN[1])
    inw &= h.unit.isin(ev.SCORED_UNITS).values
    out = h[["id", "unit", "minute_of_day", "now_minute_of_day", "horizon"]].assign(v2=base, shifted=sh, inwin=inw)
    out.attrs.update(shift=sa, expected=E, Rp=Rp, measured=D, audit=audit, refit_diff=dmax)
    out.to_pickle(REAL)
    w = out[out.inwin]
    print(f"Saturday forecast rows {len(out)}, in exit windows {len(w)} ({len(w) / len(out):.0%}); "
          f"mean log change there {np.mean(np.log(np.clip(w.shifted, .5, None) / np.clip(w.v2, .5, None))):+.3f}, "
          f"mean |log change| {np.mean(np.abs(np.log(np.clip(w.shifted, .5, None) / np.clip(w.v2, .5, None)))):.3f}")
    print(w.groupby((w.minute_of_day // 60).astype(int)).size().to_dict())
    return out


if __name__ == "__main__":
    if sys.argv[1] == "real":
        real()
