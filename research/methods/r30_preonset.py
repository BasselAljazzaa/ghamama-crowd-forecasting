"""
Round 30, 3b: "pre-onset only" timing. A forecast cycle qualifies for prayer p when now < onset_p <= now + 15 (the exit
starts inside the 15 forecast minutes, so v2 cannot have seen it). Only those cycles' forecast rows are predicted with
the target day's clock for p moved by (onset - prior); every other row is v2.
Onsets: rule = adhan + prior (prior = leaders' mean delay on the other full train.csv days, Isha by weekday; Jumu'ah
class on Friday); orac = the day's true onset (J: truth; T: round 15 A4 fit on the released table); imam = round 28's
earlier-same-imam delay (methods/r28_imam), plus Al-Hudhaifi's Isha pace (+5.25) for the test week's Asr.
Benches: J (both_weeks_jit, all targets) and T forecast folds (testweek #F+). Qualification uses the RULE onset (what
is known before); the shift uses orac or imam.
  python methods/r30_preonset.py run | table      -> cache/r30/pre/*.pkl, reports/figures/round30_preonset.txt
"""
from __future__ import annotations

import glob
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
from methods import r28_imam as I  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r30", "pre")
assert os.path.abspath(OUT).startswith(ev.ROOT)
A4 = {"2026-09-18": {"jumuah": 29.3, "asr": 29.3, "maghrib": 20.3, "isha": 25.3},     # round 15 A4 (asr unreliable)
      "2026-09-19": {"dhuhr": 24.6, "asr": 25.9, "maghrib": 19.4, "isha": 24.4}}
PACE_ASR = 5.25


def cls(p, wd):
    return "jumuah" if (p == "dhuhr" and wd.startswith("Fri")) else p


def all_full():
    return ev.load_data()[0]


def prior_table(day):
    """leaders' mean delay per (class, wd) over the full train.csv days other than `day`."""
    full = {n: r for n, r in all_full().items() if r.day != day}
    return R.exit_priors(full)


def true_on(t):
    day = t.view.day
    if day in A4:
        return dict(A4[day])
    X = D15.true_exits({t.truth.name: t.truth})
    if not len(X):
        return {}
    G = D15.group_table(X)
    G = G[G.grp == "AEF"]
    return {r.c: float(r.d_on) for r in G.itertuples()}


def folds(bench):
    if bench == "T":
        return [(i, f) for i, f in enumerate(ev.build_testweek_folds()) if "#F+" in f.name]
    return list(enumerate(ev.build_folds("both_weeks_jit")))


def job(args):
    bench, i = args
    path = os.path.join(OUT, f"{bench}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = dict(folds(bench))[i]
    a = None
    out = []
    for t in f.targets:
        day, wd = t.view.day, t.view.weekday
        P = R._ORIG_PT(day)
        pri = prior_table(day)
        tru = true_on(t)
        D = I.day_table(f, [t])
        E = I.expected(day, D)
        if day in ("2026-09-18", "2026-09-19"):
            E["asr"] = prior_table("x").get(("asr", "all"), np.nan) + PACE_ASR
        h = t.holes[(t.holes.kind == "forecast") & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        h = h.reset_index(drop=True)
        rows = []
        for now in sorted(h.now_minute_of_day.unique()):
            for p in ev.DAY_PRAYERS:
                c = cls(p, wd)
                pr = R.prior_of(pri, c, wd)
                if not np.isfinite(pr):
                    continue
                on = P[p] + pr
                if now < on <= now + 15:
                    rows.append(dict(now=now, prayer=p, c=c, prior=pr, rule_on=on - now, orac=tru.get(c, np.nan) - pr,
                                     imam=(E[p] - pr) if p in E and c != "jumuah" else np.nan))
        if not rows:
            continue
        if a is None:
            a = V2Algorithm(0).fit(f.train)
        Q = pd.DataFrame(rows)
        sel = h.now_minute_of_day.isin(Q.now.values)
        hq = h[sel].reset_index(drop=True)
        tt = ev.Target(t.view, t.truth, hq, t.layout, t.sources, t.rankings)
        hq["v2"] = ev.predict_target(a, tt)
        for var in ("orac", "imam"):
            hq[var] = hq.v2
            for q in Q.itertuples():
                s = getattr(q, var)
                if not np.isfinite(s) or abs(s) < 1e-9:
                    continue
                with R.clock_fixref({day: {q.prayer: float(s)}}):
                    pv = ev.predict_target(a, tt)
                m = (hq.now_minute_of_day == q.now).values
                hq.loc[m, var] = pv[m]
        hq = hq.merge(Q.rename(columns={"now": "now_minute_of_day", "orac": "s_orac", "imam": "s_imam"}), on="now_minute_of_day")
        hq["bench"], hq["fold"], hq["target"] = bench, f.name, t.view.name
        out.append(hq)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    df.to_pickle(path)
    return path, time.time() - t0


def run(workers=8):
    os.makedirs(OUT, exist_ok=True)
    jobs = [("J", i) for i, _ in folds("J")] + [("T", i) for i, _ in folds("T")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def table():
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "*.pkl"))) if os.path.getsize(p) > 1000],
                  ignore_index=True)
    M = M[M.ref_score.notna()]
    L = ["# Round 30 3b: pre-onset cycles (now < rule onset <= now + 15). Change of the CYCLE's forecast ratio vs v2",
         "# s_* = clock shift used (minutes; orac = true onset - prior, imam = imam-expected - prior); NaN = no value, v2 kept"]
    M["day"] = M.target.str[:8]
    C = M.groupby(["bench", "day", "prayer", "target", "now_minute_of_day"]).apply(
        lambda g: pd.Series(dict(n=len(g), rule_on=g.rule_on.iloc[0], v2=ratio(g, "v2"), d_orac=ratio(g, "orac") - ratio(g, "v2"),
                                 s_orac=g.s_orac.iloc[0], d_imam=ratio(g, "imam") - ratio(g, "v2"), s_imam=g.s_imam.iloc[0])),
        include_groups=False).reset_index()
    L.append(C.round(3).to_string(index=False))
    L.append("\n## pooled by bench x day x prayer (rows pooled over jitters / replicas)")
    for k, g in M.groupby(["bench", "day", "prayer"]):
        L.append(f"   {k}: cycles {g.groupby(['target','now_minute_of_day']).ngroups}, v2 {ratio(g, 'v2'):.3f}, orac {ratio(g, 'orac') - ratio(g, 'v2'):+.3f}"
                 f" (shift {g.s_orac.mean():+.1f}), imam {ratio(g, 'imam') - ratio(g, 'v2'):+.3f} (shift {g.s_imam.mean():+.1f})")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round30_preonset.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "table":
        table()
    elif sys.argv[1] == "one":
        print(job((sys.argv[2], int(sys.argv[3]))))
