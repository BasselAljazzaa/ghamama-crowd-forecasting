"""
Round 38, tasks 2-4: risk-averse weights between v2 and a per-recording curve, per (horizon, exit phase).
Exit time of each prayer = adhan + predicted leaders' onset (fixed offset per prayer = mean over the OTHER days, task 1b;
the better-scoring predictor). Phase of a cycle with `now` = n: "in" if an exit lies in (n-5, n+15], "after" if in
(n+15, n+33], else "none". Candidates: S (r36 shaped curve), Srob (the same with the right anchor = next-block minutes 3-8),
L (plain log-linear bridge). pred = exp((1 - w) log v2 + w log C), w per (h, phase) on the grid 0, 0.05, ..., 1.
Objectives over the training days' ratio changes D_d: minimax (max_d D_d) and entropic (1/theta) log sum exp(theta D_d),
theta 20 / 40; coordinate descent from w = 0. Validation: leave-one-day-out (LODO) and leave-one-week-out (LOWO).
Sensitivity: every exit time +-5 min. Gates (fixed): every J day better in LODO and LOWO; the +-5 shifts keep every day
<= 0; 10-cycle resampled P(worse) < 30% on each Friday.
    python methods/r38_weights.py  -> reports/figures/round38_weights.txt, cache/r38/weights.pkl
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r36_bridge as B  # noqa: E402

GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
PHASES = ("in", "after", "none")
CLS_OF = {"dhuhr": "dhuhr", "asr": "asr", "maghrib": "maghrib", "isha": "isha"}


def robust_S(F):
    """Srob for the J forecast rows: right anchor = mean log over next-block minutes 3-8 (skip the first 2)."""
    folds = ev.build_folds("both_weeks_jit")
    out = pd.Series(np.nan, index=F.index)
    for i, f in enumerate(folds):
        srcs = list(f.train.full.values()) + list(f.train.released.values())
        for t in f.targets:
            q = F[(F.target == t.view.name) & (F.fold == f.name)]
            if not len(q):
                continue
            V = t.view.values
            src = [s for s in srcs if s.name != t.view.name]
            for u, g in q.groupby("unit"):
                col = V[:, ev.UI[u]]
                fin = np.flatnonzero(np.isfinite(col) & (col > 0))
                P = B.profile(t.view.day, t.view.weekday, u, src)
                for now, gn in g.groupby("now_minute_of_day"):
                    now = int(now)
                    left, right = fin[fin <= now], fin[fin > now + 15]
                    if not len(left) or not len(right) or now - left.max() > 5:
                        continue
                    a = left[-3:]
                    b0 = right.min()
                    b = right[(right >= b0 + 2) & (right <= b0 + 7)]
                    if len(b) < 2:
                        b = right[right <= b0 + 2][:3]
                    ta, tb = a.mean(), b.mean()
                    ra = np.nanmean(np.log(col[a]) - P[a]); rb = np.nanmean(np.log(col[b]) - P[b])
                    m = gn.minute_of_day.values.astype(int)
                    fr = (m - ta) / (tb - ta)
                    la, lb = np.log(col[a]).mean(), np.log(col[b]).mean()
                    Ls = np.exp(la * (1 - fr) + lb * fr)
                    S = np.exp(P[m] + ra * (1 - fr) + rb * fr) if np.isfinite(ra) and np.isfinite(rb) else Ls
                    out.loc[gn.index] = np.where(np.isfinite(S), S, Ls)
    return out


def exit_times(G, day, wd, shift=0.0):
    P = ev.prayer_times(day)
    out = []
    for p in ("dhuhr", "asr", "maghrib", "isha"):
        cls = "jumuah" if (p == "dhuhr" and wd.startswith("Fri")) else p
        o = G[(G.day != day) & (G.cls == cls)].onset
        if len(o):
            out.append(P[p] + float(o.mean()) + shift)
    return out


def phase_of(now, exits):
    if any(now - 5 < e <= now + 15 for e in exits):
        return "in"
    if any(now + 15 < e <= now + 33 for e in exits):
        return "after"
    return "none"


def cell_errors(F, cand):
    """E[(day, h, phase)][grid index] = summed |error| of the blend; plus per-day v2 error and reference error."""
    lv, lc = B.lg(F.v2), B.lg(F[cand].fillna(F.v2))
    E = {}
    for key, g in F.groupby(["day", "horizon", "phase"]):
        ix = g.index
        E[key] = np.array([np.abs(np.exp((1 - w) * lv[F.index.get_indexer(ix)] + w * lc[F.index.get_indexer(ix)]) - g.y.values).sum() for w in GRID])
    return E


def objective(D, kind):
    D = np.asarray(D)
    if kind == "minimax":
        return D.max()
    if kind == "mean":
        return D.mean()
    th = float(kind[3:])
    return np.log(np.exp(th * D).sum()) / th


def fit_w(E, days, refd, v2d, kind, sweeps=4):
    cells = sorted({(h, ph) for (d, h, ph) in E if d in days})
    w = {c: 0 for c in cells}
    def dayloss(wd):
        tot = {d: 0.0 for d in days}
        for (d, h, ph), arr in E.items():
            if d in days:
                tot[d] += arr[wd.get((h, ph), 0)]
        return [(tot[d] - v2d[d]) / refd[d] for d in days]
    for _ in range(sweeps):
        for c in cells:
            best, bv = w[c], None
            for gi in range(len(GRID)):
                w[c] = gi
                v = objective(dayloss(w), kind)
                if bv is None or v < bv - 1e-12:
                    best, bv = gi, v
            w[c] = best
    return w


def evaluate(E, day, refd, v2d, w):
    tot = sum(arr[w.get((h, ph), 0)] for (d, h, ph), arr in E.items() if d == day)
    return (tot - v2d[day]) / refd[day]


def run_table(F, cand, kind, G, shift=0.0):
    F = F.copy()
    F["phase"] = [phase_of(n, exit_times(G, f"{d[:4]}-{d[4:6]}-{d[6:]}", wd, shift)) for d, wd, n in zip(F.day, F.weekday, F.now_minute_of_day)]
    E = cell_errors(F, cand)
    days = sorted(F.day.unique())
    refd = {d: float((F[F.day == d].ref_score - F[F.day == d].y).abs().sum()) for d in days}
    v2d = {d: float((F[F.day == d].v2 - F[F.day == d].y).abs().sum()) for d in days}
    lodo = {d: evaluate(E, d, refd, v2d, fit_w(E, [x for x in days if x != d], refd, v2d, kind)) for d in days}
    wk = {d: (1 if d in ("20260904", "20260905") else 2) for d in days}
    lowo = {}
    for k in (1, 2):
        trn = [d for d in days if wk[d] != k]
        w = fit_w(E, trn, refd, v2d, kind)
        for d in days:
            if wk[d] == k:
                lowo[d] = evaluate(E, d, refd, v2d, w)
    wall = fit_w(E, days, refd, v2d, kind)
    return lodo, lowo, wall, F


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r37", "j_gbm.pkl"))
        F = F[F.ref_score.notna()].copy()
        F["Srob"] = robust_S(F)
        G = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r38", "prayer_events.pkl"))["leaders"]
        L = ["# Round 38 tasks 2-4: weights per (horizon, exit phase); change of the J forecast ratio vs v2 (negative = better)",
             "# exit = adhan + predicted onset (mean of the other days); LODO = leave one day out, LOWO = leave one week out"]
        res = {}
        for cand in ("S", "Srob", "L"):
            for kind in ("mean", "ent20", "ent40", "minimax"):
                lodo, lowo, wall, FF = run_table(F, cand, kind, G)
                res[(cand, kind)] = (lodo, lowo, wall)
                days = sorted(lodo)
                L.append(f"{cand:4s} {kind:7s} LODO " + " ".join(f"{d[4:]} {lodo[d]:+.3f}" for d in days) + f" | worst {max(lodo.values()):+.3f}"
                         + " || LOWO " + " ".join(f"{d[4:]} {lowo[d]:+.3f}" for d in days) + f" | worst {max(lowo.values()):+.3f}")
        # sensitivity +-5 min for the risk-averse objectives
        L.append("\n## exit times shifted +-5 min (LODO / LOWO worst day)")
        sens = {}
        for cand in ("S", "Srob", "L"):
            for kind in ("ent40", "minimax"):
                s = []
                for sh in (-5.0, 5.0):
                    lodo, lowo, _, _ = run_table(F, cand, kind, G, shift=sh)
                    s.append((sh, max(lodo.values()), max(lowo.values()), lodo, lowo))
                sens[(cand, kind)] = s
                L.append(f"{cand:4s} {kind:7s} " + " | ".join(f"shift {sh:+.0f}: LODO worst {a:+.3f}, LOWO worst {b:+.3f}" for sh, a, b, _, _ in s))
        pd.to_pickle(dict(res=res, sens=sens), os.path.join(ev.CACHE_DIR, "r38", "weights.pkl"))
        txt = "\n".join(L)
        print(txt)
        open(os.path.join(ev.ROOT, "reports", "figures", "round38_weights.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
