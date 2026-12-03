"""
Round 25, tasks 2-3 on the data alone (reports/round_25_designs.md): how constant is a small camera's level from one
day to another, in prayer-aligned windows?

For each small camera u (B, D, G) and each pair of days (X later, Y earlier) on which u is visible, the day X minutes
are cut into 20-minute windows (11:00-21:15 on X's clock); each window is moved to day Y by the prayer warp (Dhuhr,
Asr, Maghrib, Isha line up). A window counts if u and the anchors A+F+H have at least 8 minutes on both days.

  ratio     r_w = level of u on X / on Y in window w        (proportional view)
  diff      d_w = level on X - level on Y                     (additive view)
  share     s_w = (u / (A+F+H)) on X / the same on Y          (proportional view through today's big cameras)

Leave-one-window-out prediction of u's level on X in window w, from the other windows of the same pair:
  P-level   level_Y(w) x median r            A-level   level_Y(w) + median d
  P-share   AFH_X(w) x share_Y(w) x median s A-share   AFH_X(w) x (share_Y(w) + median share difference)
  (and the same with the mean instead of the median)
Error = sum |prediction - truth| / sum truth over the pair's windows.

Elasticity: log(u_X / u_Y) = a_pair + e x log(AFH_X / AFH_Y), fitted over windows with one intercept per pair;
e = 1 means u keeps its share of the big cameras; e < 1 means u grows less than they do. Same-weekday pairs only,
then cross-weekday pairs for contrast.
Output: reports/figures/round25_ratios.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402

ev = C.ev
UI = ev.UI
OUT = os.path.join(ev.ROOT, "reports", "figures", "round25_ratios.txt")
W = 20
MIN_N = 8
ANCH = ("cam_A", "cam_F", "cam_H")


def days():
    full, rel, _ = ev.load_data()
    V05 = np.full((1440, 13), np.nan)
    for r in full.values():
        if r.day == "2026-09-05":
            V05 = np.where(np.isfinite(r.values), r.values, V05)
    return {"F04": ("2026-09-04", full["20260904_1105"].values), "S05": ("2026-09-05", V05),
            "F11": ("2026-09-11", full["20260911_1100"].values), "S12": ("2026-09-12", full["20260912_1100"].values),
            "F18": ("2026-09-18", rel[C.FRI].values), "S19": ("2026-09-19", rel[C.SAT].values)}


def windows(D, x, y, u):
    """rows: window start (on X's clock), level and anchor sum on X and on Y"""
    dx, Vx = D[x]
    dy, Vy = D[y]
    rows = []
    for lo in range(660, 1275, W):
        m = np.arange(lo, min(lo + W, 1275))
        my = np.clip(np.rint(ev.prayer_warp(dx, dy, m)).astype(int), 0, 1439)
        ux, uy = Vx[m, UI[u]], Vy[my, UI[u]]
        ax = sum(Vx[m, UI[c]] for c in ANCH)
        ay = sum(Vy[my, UI[c]] for c in ANCH)
        okx, oky = np.isfinite(ux) & np.isfinite(ax), np.isfinite(uy) & np.isfinite(ay)
        if okx.sum() < MIN_N or oky.sum() < MIN_N:
            continue
        rows.append(dict(w=lo, ux=ux[okx].mean(), uy=uy[oky].mean(), ax=ax[okx].mean(), ay=ay[oky].mean()))
    return pd.DataFrame(rows)


def loo(T, stat):
    """leave-one-window-out predictions of ux for the four forms"""
    out = {k: [] for k in ("P-level", "A-level", "P-share", "A-share")}
    r = T.ux / T.uy
    d = T.ux - T.uy
    sx, sy = T.ux / T.ax, T.uy / T.ay
    s = sx / sy
    ds = sx - sy
    for i in range(len(T)):
        o = np.arange(len(T)) != i
        out["P-level"].append(T.uy.iloc[i] * stat(r[o]))
        out["A-level"].append(max(T.uy.iloc[i] + stat(d[o]), 0.1))
        out["P-share"].append(T.ax.iloc[i] * sy.iloc[i] * stat(s[o]))
        out["A-share"].append(T.ax.iloc[i] * max(sy.iloc[i] + stat(ds[o]), 1e-4))
    return {k: np.array(v) for k, v in out.items()}


def main():
    lines = []
    say = C.say_to(lines)
    D = days()
    same = [("F11", "F04"), ("F18", "F11"), ("S12", "S05"), ("S19", "S12")]
    cross = [("S12", "F11"), ("S19", "F18"), ("F18", "S12"), ("S19", "F11"), ("S05", "F04")]
    say("# Round 25: how constant is a small camera from one day to another? (20-minute prayer-aligned windows)")
    allrows = []
    for kind, pairs in (("same weekday", same), ("other weekday", cross)):
        say(f"\n## {kind}: leave-one-window-out error (sum |pred - truth| / sum truth); spread of the departures")
        say(f"   {'camera':6s} {'pair':9s} {'windows':>7s} {'median ratio':>12s} {'P-level':>8s} {'A-level':>8s} {'P-share':>8s} {'A-share':>8s}"
            f" {'P-share(mean)':>13s} | departures of log share ratio: median |.|, 90th pct, largest (window)")
        for u in ("cam_B", "cam_D", "cam_G"):
            for x, y in pairs:
                T = windows(D, x, y, u)
                if len(T) < 4:
                    continue
                P = loo(T, np.median)
                Pm = loo(T, np.mean)
                err = {k: np.abs(v - T.ux).sum() / T.ux.sum() for k, v in P.items()}
                em = np.abs(Pm["P-share"] - T.ux).sum() / T.ux.sum()
                ls = np.log((T.ux / T.ax) / (T.uy / T.ay))
                dep = ls - np.median(ls)
                k = int(np.argmax(np.abs(dep.values)))
                wk = T.w.iloc[k]
                say(f"   {u[-1]:6s} {x}/{y:5s} {len(T):7d} {np.median(T.ux / T.uy):12.3f} {err['P-level']:8.3f} {err['A-level']:8.3f} {err['P-share']:8.3f} "
                    f"{err['A-share']:8.3f} {em:13.3f} | {np.median(np.abs(dep)):.3f}, {np.percentile(np.abs(dep), 90):.3f}, "
                    f"{dep.iloc[k]:+.3f} ({wk // 60:02d}:{wk % 60:02d})")
                allrows.append(dict(kind=kind, u=u[-1], pair=f"{x}/{y}", n=len(T), **err, Pmean=em,
                                    dep_med=np.median(np.abs(dep)), dep90=np.percentile(np.abs(dep), 90)))
                T["pair"], T["u"], T["kind"] = f"{x}/{y}", u[-1], kind
                allrows[-1]["T"] = T
    R = pd.DataFrame(allrows)
    say("\n## Summary per camera (windows pooled; error weighted by level)")
    for kind in ("same weekday", "other weekday"):
        for u in "BDG":
            q = R[(R.kind == kind) & (R.u == u)]
            if not len(q):
                continue
            w = np.array([t.ux.sum() for t in q["T"]])
            say(f"   {kind:13s} {u}: pairs {len(q)}, windows {int(q.n.sum())}; P-level {np.average(q['P-level'], weights=w):.3f}  A-level "
                f"{np.average(q['A-level'], weights=w):.3f}  P-share {np.average(q['P-share'], weights=w):.3f}  A-share {np.average(q['A-share'], weights=w):.3f}"
                f"  | median departure {np.average(q.dep_med, weights=w):.3f}")
    say("\n## Elasticity: log(u_X / u_Y) = a_pair + e x log(AFH_X / AFH_Y), windows of the pairs above")
    for kind in ("same weekday", "other weekday"):
        for u in "BDG":
            q = R[(R.kind == kind) & (R.u == u)]
            if not len(q):
                continue
            T = pd.concat(list(q["T"]), ignore_index=True)
            yv = np.log(T.ux / T.uy).values
            xv = np.log(T.ax / T.ay).values
            P = pd.get_dummies(T.pair).values.astype(float)
            X = np.column_stack([P, xv])
            beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
            res = yv - X @ beta
            cov = np.linalg.inv(X.T @ X) * (res ** 2).sum() / max(len(yv) - X.shape[1], 1)
            e, se = beta[-1], np.sqrt(cov[-1, -1])
            # day-level: total growth of u and of AFH per pair over the matched windows
            dl = [(np.log(t.ux.sum() / t.uy.sum()), np.log(t.ax.sum() / t.ay.sum())) for t in q["T"]]
            say(f"   {kind:13s} {u}: e = {e:.2f} +- {se:.2f} ({len(yv)} windows, {len(q)} pairs; within-pair spread of the anchors' growth "
                f"{np.std(xv - P @ np.linalg.lstsq(P, xv, rcond=None)[0]):.3f}) | day level, u growth vs AFH growth: "
                + ", ".join(f"{p} {a:+.3f}/{b:+.3f}" for p, (a, b) in zip(q.pair, dl)))
    say("\n## my D example: Sat 5 against Sat 12 around the Dhuhr exit, clock windows against prayer-aligned windows")
    dx, Vx = D["S05"]
    dy, Vy = D["S12"]
    say(f"   Dhuhr: Sep 5 {ev.prayer_times(dx)['dhuhr']:.1f}, Sep 12 {ev.prayer_times(dy)['dhuhr']:.1f} (minute of day)")
    for lab, warp in (("clock", False), ("prayer-aligned", True)):
        cells = []
        for lo in (684, 720, 750, 780, 800):
            m = np.arange(lo, min(lo + 30, 818))
            my = np.clip(np.rint(ev.prayer_warp(dx, dy, m)).astype(int), 0, 1439) if warp else m
            sx = np.nansum(Vx[m, UI["cam_D"]]) / np.nansum(sum(Vx[m, UI[c]] for c in ANCH))
            sy = np.nansum(Vy[my, UI["cam_D"]]) / np.nansum(sum(Vy[my, UI[c]] for c in ANCH))
            cells.append(f"{lo // 60:02d}:{lo % 60:02d} {1000 * sx:4.0f}/{1000 * sy:4.0f} = {sx / sy:.3f}")
        say(f"   {lab:15s} " + "   ".join(cells))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
