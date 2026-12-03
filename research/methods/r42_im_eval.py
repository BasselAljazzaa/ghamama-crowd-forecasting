"""
Round 42 addendum 2: evaluation on the I-M test-week bench (methods/r42_im.py). Every parameter is fitted on ONE test day and
scored on the OTHER (leave-one-day-out, LODO), so nothing is tuned on the rows it is scored on.
Forecast candidates (inputs <= now only):
  ref      the organizers' reference (last value <= 5 min)          v2       our current I-M forecast (~= the real files)
  lv3      mean of the last 3 released minutes                       bl(w)    w v2 + (1 - w) ref, w fitted
  F1x      v2 x exp(g_hb x S3), S3 = F1's A/E/F 3-min crowd move, applied on after-phase rows (F1x-a) or every row (F1x-all)
  own      v2 x exp(g_hb x S_own), S_own = own 3-min log move
  bl+F1    the blend, then F1x-a
Missing candidates (whole released view):
  line     the reference (straight line)                              v2       our current I-M missing
  nb(b)    line x exp(b x mean over released neighbours of their log deviation from their own straight line over the gap),
           neighbours = A-M cameras released over the whole gap and at both ends; b fitted
Output: reports/figures/round42_im.txt, cache/r42/im_eval.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402
from methods import r42_im as B  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
GRID = np.round(np.arange(0, 3.0001, 0.1), 2)
WGRID = np.round(np.arange(0, 1.0001, 0.05), 2)
IM = B.IM


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def features(M, views):
    out = []
    for vname, g in M[M.kind == "forecast"].groupby("recording"):
        V = views[vname]
        f = F1M.frame(V, g[["unit", "minute_of_day", "now_minute_of_day", "horizon"]].reset_index(drop=True))
        g = g.reset_index(drop=True).assign(S3=f.S3.values, phase=f.phase.values, hb=f.hb.values)
        own, lv3 = np.zeros(len(g)), np.full(len(g), np.nan)
        for now, q in g.groupby("now_minute_of_day"):
            now = int(now)
            L = F1M.logmean3(V.values, now)
            for i, u in zip(q.index, q.unit):
                j = ev.UI[u]
                a, b = L[now, j], L[now - 3, j] if now >= 3 else np.nan
                own[i] = a - b if np.isfinite(a) and np.isfinite(b) else 0.0
                w = V.values[max(0, now - 4):now + 1, j]
                w = w[np.isfinite(w)][-3:]
                lv3[i] = w.mean() if len(w) else np.nan
        g["Sown"], g["lv3"] = own, np.where(np.isfinite(lv3), lv3, g.reference)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def miss_nb(M, views):
    """neighbour deviation over each missing gap (log, mean over released neighbours), per row"""
    g = M[M.kind == "missing"].copy()
    dev = np.zeros(len(g))
    nn = np.zeros(len(g), int)
    for (vname, u), q in g.groupby(["recording", "unit"]):
        V = views[vname].values
        ts = np.sort(q.minute_of_day.values.astype(int))
        # split into contiguous gaps
        parts = np.split(ts, np.flatnonzero(np.diff(ts) > 1) + 1)
        for p in parts:
            a, b = p[0] - 1, p[-1] + 1
            devs = []
            for k in ev.UNITS:
                if k == u:
                    continue
                x = V[a:b + 1, ev.UI[k]]
                if not np.isfinite(x).all():
                    continue
                line = np.interp(np.arange(a, b + 1), [a, b], [x[0], x[-1]])
                devs.append(lg(x[1:-1]) - lg(line[1:-1]))
            if devs:
                d = np.mean(devs, 0)
                for t, v in zip(p, d):
                    ix = q.index[q.minute_of_day.values == t]
                    dev[g.index.get_indexer(ix)] = v
                    nn[g.index.get_indexer(ix)] = len(devs)
    g["nbdev"], g["nbn"] = dev, nn
    return g


def ratio(q, col):
    return float(np.abs(q[col] - q.y).sum() / np.abs(q.ref_score - q.y).sum())


def fit_grid(q, make, grid):
    e = [np.abs(make(q, x) - q.y).sum() for x in grid]
    return float(grid[int(np.argmin(e))])


def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    M = B.load()
    views = {f.targets[0].view.name: f.targets[0].view for f in B.folds()}
    F = features(M, views)
    G = miss_nb(M, views)
    F["im"], G["im"] = F.unit.isin(IM), G.unit.isin(IM)
    days = sorted(F.day.unique())
    say("# Round 42 addendum 2: I-M test-week check (methods/r42_im.py, methods/r42_im_eval.py); LODO = fitted on the other day")
    say(f"  forecast rows: {len(F)} (I-M {int(F.im.sum())}); missing rows: {len(G)} (I-M {int(G.im.sum())}); folds m = 10..16 per day")
    # reference error mass per predicted person (for the board denominators)
    for d in days:
        for nm, q in (("forecast I-M", F[(F.day == d) & F.im]), ("forecast A-H", F[(F.day == d) & ~F.im]),
                      ("missing I-M", G[(G.day == d) & G.im])):
            say(f"  {d} {nm}: n {len(q)}; ref error per v2 person {np.abs(q.ref_score - q.y).sum() / q.v2.sum():.4f}; "
                f"v2 ratio {ratio(q, 'v2'):.3f}; x5 error added per v2 person {(np.abs(5 * q.v2 - q.y) - np.abs(q.v2 - q.y)).sum() / q.v2.sum():.3f}")
    # ---- forecast candidates
    mk = {
        "F1x-a": lambda q, g: q.v2 * np.exp(np.where(q.phase == "after", g, 0.0) * q.S3),
        "F1x-all": lambda q, g: q.v2 * np.exp(g * q.S3),
        "own": lambda q, g: q.v2 * np.exp(g * q.Sown),
        "bl": lambda q, w: w * q.v2 + (1 - w) * q.ref_score,
        "bl3": lambda q, w: w * q.v2 + (1 - w) * q.lv3,
    }
    say("\n## Forecast on I-M rows: ratio vs the reference (sum |pred - y| / sum |ref - y|), LODO")
    res = []
    for d in days:
        te = F[(F.day == d) & F.im].copy()
        tr = F[(F.day != d) & F.im]
        row = dict(day=d, n=len(te), ref=1.0, v2=ratio(te, "v2"), lv3=ratio(te, "lv3"))
        for nm in ("bl", "bl3"):
            w = fit_grid(tr, mk[nm], WGRID)
            te[nm] = mk[nm](te, w)
            row[nm] = ratio(te, nm)
            row[nm + "_par"] = w
        for nm in ("F1x-a", "F1x-all", "own"):
            gs = {}
            pred = te.v2.values.copy()
            for hb in F1M.HBS:
                a, b = tr[tr.hb == hb], te.hb.values == hb
                gs[hb] = fit_grid(a, mk[nm], GRID) if len(a) else 0.0
                pred[b] = mk[nm](te[b], gs[hb]).values
            te[nm] = pred
            row[nm] = ratio(te, nm)
            row[nm + "_par"] = gs
        res.append(row)
        say(f"  {d} (n {len(te)}): v2 {row['v2']:.3f} | lv3 {row['lv3']:.3f} | bl(w {row['bl_par']}) {row['bl']:.3f} | "
            f"bl3(w {row['bl3_par']}) {row['bl3']:.3f} | F1x-a {row['F1x-a']:.3f} {row['F1x-a_par']} | F1x-all {row['F1x-all']:.3f} "
            f"{row['F1x-all_par']} | own {row['own']:.3f} {row['own_par']}")
        for ph, q in te.groupby("phase"):
            say(f"      phase {ph:7s} n {len(q):4d}: v2 {ratio(q, 'v2'):.3f}, bl {ratio(q, 'bl'):.3f}, F1x-a {ratio(q, 'F1x-a'):.3f}, "
                f"own {ratio(q, 'own'):.3f}")
        for u, q in te.groupby("unit"):
            say(f"      {u} n {len(q):4d}: v2 {ratio(q, 'v2'):.3f}, lv3 {ratio(q, 'lv3'):.3f}, bl {ratio(q, 'bl'):.3f}")
    # ---- path transfer: v2's relative path (v2 / reference) of A-H cameras at the same view, now and target minute
    say("\n## Path transfer: I-M forecast = reference x exp(beta x mean log(v2_c / ref_c)) over a group of A-H cameras c, same")
    say("   view / now / target minute (v2's learned prayer-time dynamics carried to I-M); beta fitted LODO")
    A = F[~F.im].assign(lr=lambda x: lg(x.v2) - lg(x.ref_score))
    key = ["recording", "now_minute_of_day", "minute_of_day"]
    groups = {"AH": [f"cam_{c}" for c in "ACDEFH"], "AEF": ["cam_A", "cam_E", "cam_F"], "CDH": ["cam_C", "cam_D", "cam_H"],
              "BDG": ["cam_B", "cam_D", "cam_G"]}
    for gname, cams in groups.items():
        m = A[A.unit.isin(cams)].groupby(key).lr.mean().rename("p_" + gname)
        F = F.merge(m, left_on=key, right_index=True, how="left")
        F["p_" + gname] = F["p_" + gname].fillna(0.0)
    say(f"   v2 vs reference on I-M rows: mean |log(v2 / ref)| {np.abs(lg(F[F.im].v2) - lg(F[F.im].ref_score)).mean():.3f} "
        f"(A-H rows {np.abs(lg(F[~F.im].v2) - lg(F[~F.im].ref_score)).mean():.3f})")
    pm = lambda col: (lambda q, b: q.ref_score * np.exp(b * q[col]))  # noqa: E731
    pres = []
    for d in days:
        te = F[(F.day == d) & F.im].copy()
        tr = F[(F.day != d) & F.im]
        row = dict(day=d, v2=ratio(te, "v2"))
        txt = []
        for gname in groups:
            col = "p_" + gname
            b = fit_grid(tr, pm(col), np.round(np.arange(0, 2.0001, 0.1), 2))
            te["pt_" + gname] = pm(col)(te, b)
            row[gname], row[gname + "_b"] = ratio(te, "pt_" + gname), b
            b1 = ratio(te.assign(x=pm(col)(te, 1.0)), "x")
            row[gname + "_b1"] = b1
            txt.append(f"{gname} b {b} -> {row[gname]:.3f} (b = 1: {b1:.3f})")
        # blend of v2 and the AH path
        te["pv"] = 0.5 * te.v2 + 0.5 * te.pt_AH
        row["v2+AH"] = ratio(te, "pv")
        pres.append(row)
        say(f"  {d} (n {len(te)}): v2 {row['v2']:.3f} | " + " | ".join(txt) + f" | 50/50 v2 + AH path {row['v2+AH']:.3f}")
        for ph, q in te.groupby("phase"):
            say(f"      phase {ph:7s} n {len(q):4d}: v2 {ratio(q, 'v2'):.3f}, AH path {ratio(q, 'pt_AH'):.3f}, AEF path {ratio(q, 'pt_AEF'):.3f}")
        for u, q in te.groupby("unit"):
            say(f"      {u} n {len(q):4d}: v2 {ratio(q, 'v2'):.3f}, AH path {ratio(q, 'pt_AH'):.3f}, AEF {ratio(q, 'pt_AEF'):.3f}, "
                f"CDH {ratio(q, 'pt_CDH'):.3f}")
    # same table on A-H rows (sanity: how v2 does where it had training data)
    say("\n  A-H rows of the same bench (v2 trained with these cameras): " + "; ".join(
        f"{d} v2 {ratio(F[(F.day == d) & ~F.im], 'v2'):.3f}, lv3 {ratio(F[(F.day == d) & ~F.im], 'lv3'):.3f}" for d in days))
    # ---- missing
    say("\n## Missing on I-M rows: ratio vs the straight line, LODO")
    mres = []
    nbm = lambda q, b: q.ref_score * np.exp(b * q.nbdev)  # noqa: E731
    for d in days:
        te = G[(G.day == d) & G.im].copy()
        tr = G[(G.day != d) & G.im]
        b = fit_grid(tr, nbm, np.round(np.arange(0, 2.0001, 0.1), 2))
        te["nb"] = nbm(te, b)
        te["nb_v2"] = 0.5 * te.nb + 0.5 * te.v2
        mres.append(dict(day=d, n=len(te), v2=ratio(te, "v2"), nb=ratio(te, "nb"), b=b, nb_v2=ratio(te, "nb_v2")))
        say(f"  {d} (n {len(te)}, gaps with >= 1 neighbour {float((te.nbn > 0).mean()):.2f}): v2 {mres[-1]['v2']:.3f} | nb(b {b}) "
            f"{mres[-1]['nb']:.3f} | 50/50 nb + v2 {mres[-1]['nb_v2']:.3f}")
    pd.to_pickle(dict(F=F, G=G, res=res, mres=mres, pres=pres), os.path.join(ev.CACHE_DIR, "r42", "im_eval.pkl"))
    open(os.path.join(FIG, "round42_im.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
