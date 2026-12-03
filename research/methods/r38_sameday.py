"""
Round 38 addendum, task 1f: where the exit times (and so the exit phases) come from, measured on J.
  A  schedule model 1b: adhan + mean leaders' onset of the prayer on the OTHER days
  B  A + today's offset from the same day's EARLIER prayers observed before `now` (round 15 A3 template fit on rows <= now,
     r16_common.day_deltas), shrunk 0.5 (strict (b): rows <= now only)
  C  B, but a prayer whose exit lies between `now` and the next released block gets the exit fitted on the view INCLUDING
     the next block (A3 template fit on all released rows): an (a) variant -- the rows after the prayer enter only as the
     fitted exit time. Labelled; Friday mirror / pick 2 only.
  D  oracle: the day's true leaders' onset (task 1a)
For each: the exit-time error (minutes, vs D) and the J forecast ratio of the S blend with entropic (theta 40) weights per
(horizon, exit phase), LODO and LOWO, plus the +-5 min shift check. Then the real test days: cycles whose exit falls in a
blank, their phase under A and C.
    python methods/r38_sameday.py -> reports/figures/round38_sameday.txt, cache/r38/sameday.pkl
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import r15_delays as D15  # noqa: E402
from methods import r12_surge as SS  # noqa: E402
from methods import r38_weights as W  # noqa: E402

PR4 = ("dhuhr", "asr", "maghrib", "isha")


def cls_of(p, wd):
    return "jumuah" if (p == "dhuhr" and wd.startswith("Fri")) else p


def sched(G, day, wd):
    P = ev.prayer_times(day)
    out = {}
    for p in PR4:
        o = G[(G.day != day) & (G.cls == cls_of(p, wd))].onset
        if len(o):
            out[p] = P[p] + float(o.mean())
    return out


def next_block(view, now):
    fin = np.flatnonzero(np.isfinite(view.values).any(axis=1))
    r = fin[fin > now + 15]
    return int(r.min()) if len(r) else None


def exits_for(view, full, G, now, variant, truthG=None, shift=0.0):
    day, wd = view.day, view.weekday
    A = sched(G, day, wd)
    P = R._ORIG_PT(day)
    out = dict(A)
    if variant in ("B", "C"):
        d = R.day_deltas(view, full, upto=int(now))          # observed onset - adhan - prior, prayers with onset <= now - 3
        if d:
            off = 0.5 * float(np.mean(list(d.values())))
            for p in out:
                if out[p] > now:
                    out[p] += off
    if variant == "C":
        nb = next_block(view, now)
        tm = R.templates(full)
        for p in list(out):
            if nb is not None and now < out[p] < nb + 5:
                c = SS.pclass(p, wd)
                E = P[p] + SS.R8F.EXP_END[c]
                f = D15.fit_exit(view.values, E, c, tm, wd)
                if f is not None and np.isfinite(f[0]):
                    out[p] = float(f[0])
    if variant == "D" and truthG is not None:
        for p in PR4:
            q = truthG[(truthG.day == day) & (truthG.cls == cls_of(p, wd))]
            if len(q):
                out[p] = P[p] + float(q.onset.iloc[0])
    return {p: v + shift for p, v in out.items()}


def main():
    warnings.simplefilter("ignore")
    F = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r37", "j_gbm.pkl"))
    F = F[F.ref_score.notna()].copy()
    G = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r38", "prayer_events.pkl"))["leaders"]
    folds = ev.build_folds("both_weeks_jit")
    views = {}
    for f in folds:
        for t in f.targets:
            views[(f.name, t.view.name)] = (t.view, f.train.full)
    L = ["# Round 38 1f: exit times from A schedule / B + same-day earlier prayers / C + next-block fit (a) / D oracle"]
    cyc = F.groupby(["fold", "target", "day", "weekday", "now_minute_of_day"]).size().reset_index()[["fold", "target", "day", "weekday", "now_minute_of_day"]]
    EX = {}
    err_rows = []
    for v in ("A", "B", "C", "D"):
        for r in cyc.itertuples():
            view, full = views[(r.fold, r.target)]
            EX[(v, r.fold, r.target, r.now_minute_of_day)] = e = exits_for(view, full, G, r.now_minute_of_day, v, truthG=G)
            if v != "D":
                dd = exits_for(view, full, G, r.now_minute_of_day, "D", truthG=G)
                for p in e:
                    if p in dd and r.now_minute_of_day - 10 < dd[p] < r.now_minute_of_day + 45:
                        err_rows.append((v, r.day, p, e[p] - dd[p]))
    Er = pd.DataFrame(err_rows, columns=["variant", "day", "prayer", "err"])
    L.append("\n## exit-time error vs the oracle (minutes; cycles with the true exit in (now-10, now+45)), mean |error| per day")
    L.append(Er.groupby(["variant", "day"]).err.apply(lambda s: np.abs(s).mean()).unstack().round(2).to_string())
    L.append("\n## J forecast ratio change vs v2, S blend with entropic weights (theta 40) per (horizon, exit phase)")
    res = {}
    for v in ("A", "B", "C", "D"):
        for sh in (0.0, -5.0, 5.0):
            FF = F.copy()
            FF["phase"] = [W.phase_of(n, list(EX[(v, fo, tg, n)].values() if sh == 0 else [x + sh for x in EX[(v, fo, tg, n)].values()]))
                           for fo, tg, n in zip(FF.fold, FF.target, FF.now_minute_of_day)]
            E = W.cell_errors(FF, "S")
            days = sorted(FF.day.unique())
            refd = {d: float((FF[FF.day == d].ref_score - FF[FF.day == d].y).abs().sum()) for d in days}
            v2d = {d: float((FF[FF.day == d].v2 - FF[FF.day == d].y).abs().sum()) for d in days}
            lodo = {d: W.evaluate(E, d, refd, v2d, W.fit_w(E, [x for x in days if x != d], refd, v2d, "ent40")) for d in days}
            wk = {d: (1 if d in ("20260904", "20260905") else 2) for d in days}
            lowo = {}
            for k in (1, 2):
                w = W.fit_w(E, [d for d in days if wk[d] != k], refd, v2d, "ent40")
                for d in days:
                    if wk[d] == k:
                        lowo[d] = W.evaluate(E, d, refd, v2d, w)
            res[(v, sh)] = (lodo, lowo)
            L.append(f"   {v} shift {sh:+.0f}: LODO " + " ".join(f"{d[4:]} {lodo[d]:+.4f}" for d in days) + f" (worst {max(lodo.values()):+.4f})"
                     + " | LOWO " + " ".join(f"{d[4:]} {lowo[d]:+.4f}" for d in days) + f" (worst {max(lowo.values()):+.4f})")
    # real test days: cycles whose exit falls in a blank, phase under A and C
    full, rel, holes = ev.load_data()
    L.append("\n## real test days: cycles with a scheduled exit between now and the next block; phase A -> C (exit minutes after adhan)")
    for name, view in rel.items():
        P = ev.prayer_times(view.day)
        for now in sorted(holes[(holes.recording == name) & (holes.kind == "forecast")].now_minute_of_day.unique()):
            ea = exits_for(view, full, G, now, "A")
            ec = exits_for(view, full, G, now, "C")
            nb = next_block(view, now)
            hit = [p for p in ea if nb is not None and now < ea[p] < nb + 5]
            if hit:
                L.append(f"   {view.weekday} {int(now)//60:02d}:{int(now)%60:02d}: " + ", ".join(
                    f"{p} A {ea[p]-P[p]:.1f} -> C {ec[p]-P[p]:.1f}" for p in hit)
                         + f" | phase A {W.phase_of(now, list(ea.values()))} -> C {W.phase_of(now, list(ec.values()))}")
    pd.to_pickle(dict(res=res, err=Er, EX=EX), os.path.join(ev.CACHE_DIR, "r38", "sameday.pkl"))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round38_sameday.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
