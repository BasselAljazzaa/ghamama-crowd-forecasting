"""
Round 28, task C: imam-aware exit timing, SATURDAY only (forward kinds; benches TL Sat 19 and J Saturdays).

Mechanism (round 27 checks 10-11): the exit onset = adhan + iqama + prayer length, and the prayer length follows the
imam. The Presidency publishes the weekly imam schedule before the week starts (tmp/r27/weather/imam_schedule.md);
Fri and Sat of a data week share every imam. A Saturday hole may read Friday of the same week (earlier day).

Delays (minutes after our adhan, leaders A/E/F): full training days from their truth (r15_delays.true_exits, group
median); released views by the round 15 A3 template fit (r15_delays.fit_exit; usable classes dhuhr, maghrib, isha only:
Asr fits on released blocks are unreliable, MAE 9.8 min; Jumu'ah never shifted).
Imam-expected delay of the TARGET day's prayer p = mean delay of the EARLIER days (training days and released views,
day < target day) that had the same imam for p; none -> no shift. The target's own rows are never read for it.

  a    v2 fitted as usual; the target's prayer clock moved by (imam-expected - prior) while predicting (round 27's test,
       prior = r16_common.prior_of, Isha by weekday)
  b    v2 fitted with EVERY training day's clock moved by its own measured delay - R_p and the target moved by
       imam-expected - R_p (R_p = mean measured delay over the training days): v2 learns the patterns relative to the
       real exit onset ("the expected onset as the alignment feature"); predicted in the same clock
  aw / bw  a / b used only for rows whose target minute lies in an exit window (adhan + R_p - 5 .. + 25 of a shifted
       prayer), v2 elsewhere
Output: cache/r28/imam/<bench>_<i>.pkl, table by `python methods/r28_imam.py table`.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import r15_delays as D15  # noqa: E402
from methods import r12_surge as SS  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r28", "imam")
assert os.path.abspath(OUT).startswith(ev.ROOT)
WEEK_OF = {"2026-09-04": 1, "2026-09-05": 1, "2026-09-11": 2, "2026-09-12": 2, "2026-09-18": 3, "2026-09-19": 3}
IMAM = {1: dict(dhuhr="Al-Buaijan", asr="Barhaji", maghrib="Al-Thubaiti", isha="Al-Hudhaifi"),
        2: dict(dhuhr="Al-Mughamsi", asr="Barhaji", maghrib="Al-Qasim", isha="Al-Qarafi"),
        3: dict(dhuhr="Al-Buaijan", asr="Al-Hudhaifi", maghrib="Hussain Al-Sheikh", isha="Al-Thubaiti")}
PRAYERS = ("dhuhr", "asr", "maghrib", "isha")
WIN = (-5, 25)


def is_jumuah(p, wd):
    return p == "dhuhr" and wd.startswith("Fri")


def delays_full(rec):
    X = D15.true_exits({rec.name: rec})
    if not len(X):
        return {}
    G = D15.group_table(X)
    G = G[(G.grp == "AEF") & (G.c != "jumuah")]
    return {r.prayer: float(r.d_on) for r in G.itertuples()}


def delays_released(rec, tm, allowed=PRAYERS):
    P = ev.prayer_times(rec.day)
    out = {}
    for p in PRAYERS:
        if p == "asr" or is_jumuah(p, rec.weekday):
            continue
        c = SS.pclass(p, rec.weekday)
        if p not in allowed:          # no complete exit of this prayer on a full training day: no template to fit
            continue
        E = P[p] + SS.R8F.EXP_END[c]
        f = D15.fit_exit(rec.values, E, c, tm, rec.weekday)
        if f is not None and np.isfinite(f[0]):
            out[p] = float(f[0] - P[p])
    return out


def day_table(fold, targets):
    """day -> {prayer: measured delay} for every training recording (full: truth; released: A3 fit), target views excluded."""
    tm = R.templates(fold.train.full)
    D = {}
    for r in fold.train.full.values():
        for p, v in delays_full(r).items():
            D.setdefault(r.day, {}).setdefault(p, []).append(v)
    tnames = {t.view.name for t in targets}
    allowed = {p for q in D.values() for p in q}
    for n, r in fold.train.released.items():
        if n in tnames or r.day in D:      # a day measured on its truth keeps that measurement
            continue
        for p, v in delays_released(r, tm, allowed).items():
            D.setdefault(r.day, {}).setdefault(p, []).append(v)
    return {d: {p: float(np.mean(v)) for p, v in q.items()} for d, q in D.items()}


def expected(day, D):
    """imam-expected delay per prayer of `day` from EARLIER days with the same imam (none -> absent)."""
    out = {}
    w = WEEK_OF[day]
    wd = pd.Timestamp(day).day_name()[:3]
    for p in PRAYERS:
        if is_jumuah(p, wd):
            continue
        vals = [q[p] for d, q in D.items() if d < day and p in q and IMAM[WEEK_OF[d]][p] == IMAM[w][p]
                and not is_jumuah(p, pd.Timestamp(d).day_name()[:3])]
        if vals:
            out[p] = float(np.mean(vals))
    return out


def bench_folds(bench):
    if bench == "TL":
        from methods import r28_tl as TL
        return [(i, f) for i, f in enumerate(TL.folds()) if f.targets[0].layout == "Sat"]
    return [(i, f) for i, f in enumerate(ev.build_folds("both_weeks_jit"))]


def job(args):
    bench, i = args
    path = os.path.join(OUT, f"{bench}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0, {}
    t0 = time.time()
    from baselines import V2Algorithm
    f = dict(bench_folds(bench))[i]
    targets = [t for t in f.targets if t.layout == "Sat"]
    D = day_table(f, targets)
    pri = R.exit_priors(f.train.full)
    Rp = {p: float(np.mean([q[p] for q in D.values() if p in q])) for p in PRAYERS if any(p in q for q in D.values())}
    a = V2Algorithm(0).fit(f.train)
    out, info = [], {}
    for t in targets:
        day = t.view.day
        E = expected(day, D)
        sa = {p: E[p] - R.prior_of(pri, SS.pclass(p, "Sat"), "Sat") for p in E if np.isfinite(R.prior_of(pri, SS.pclass(p, "Sat"), "Sat"))}
        sb_t = {p: E[p] - Rp[p] for p in E if p in Rp}
        info[t.view.name] = dict(expected=E, shift_a=sa, shift_b=sb_t, Rp=Rp, measured=D)
        h = t.holes[t.holes.kind.isin(ev.FORWARD_KINDS) & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        tt = ev.Target(t.view, t.truth, h.reset_index(drop=True), t.layout, t.sources, t.rankings)
        h = tt.holes.copy()
        h["v2"] = ev.predict_target(a, tt)
        with R.clock({day: sa}):
            h["a"] = ev.predict_target(a, tt)
        # b: every training day aligned on its own measured delay; target on the imam-expected one
        sh = {d: {p: v - Rp[p] for p, v in q.items() if p in Rp} for d, q in D.items()}
        sh[day] = sb_t
        with R.clock(sh):
            b = V2Algorithm(0).fit(f.train)
            h["b"] = ev.predict_target(b, tt)
        P = ev.prayer_times(day)
        inw = np.zeros(len(h), bool)
        for p in E:
            if p in Rp:
                x = h.minute_of_day.values - (P[p] + Rp[p])
                inw |= (x >= WIN[0]) & (x <= WIN[1])
        h["exitwin"] = inw
        h["aw"] = np.where(inw, h.a, h.v2)
        h["bw"] = np.where(inw, h.b, h.v2)
        h["bench"], h["fold"] = bench, f.name
        out.append(h)
    df = pd.concat(out, ignore_index=True)
    df.attrs["info"] = info
    df.to_pickle(path)
    return path, time.time() - t0, info


def run(workers=10):
    os.makedirs(OUT, exist_ok=True)
    jobs = [("TL", i) for i, _ in bench_folds("TL")] + [("J", i) for i, _ in bench_folds("J")]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for p, s, info in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", {k: {kk: {p: round(x, 1) for p, x in vv.items()} for kk, vv in v.items()
                                                          if kk in ("expected", "shift_a", "shift_b")} for k, v in info.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif sys.argv[1] == "probe":
        b, i = sys.argv[2], int(sys.argv[3])
        f = dict(bench_folds(b))[i]
        tg = [t for t in f.targets if t.layout == "Sat"]
        D = day_table(f, tg)
        print(f.name, {d: {p: round(v, 1) for p, v in q.items()} for d, q in D.items()})
        for t in tg:
            print(t.view.name, {p: round(v, 1) for p, v in expected(t.view.day, D).items()})
