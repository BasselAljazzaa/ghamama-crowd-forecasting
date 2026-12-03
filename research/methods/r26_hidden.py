"""
Round 26: hidden estimators built from the co-movement map, on the benches (reports/round_26_designs.md, section 3).

For a target day X with hidden camera u (all fits and patterns leave X out; on the earlier-week benches the whole week of
X is left out, as the fold's week-gap rule requires):
  PAT   u's weekday-specific pattern (methods/r26_map.pattern: prayer-aligned, median of the other same-weekday days)
  DEV   PAT x exp(sum_v b_v dev_v): dev_v = deviation of a visible partner v on X (its own weekday pattern removed,
        10-minute moving average, lags 0 and -4 minutes), b fitted by least squares on every other allowed day where u
        and the partners are seen (the deviations of those days are recomputed with X left out of their patterns)
  MIX   exp(0.5 log ours + 0.5 log DEV)
Each candidate is rescaled to our sums inside and outside the Jumu'ah window (the board-backed levels stay); minutes
without a pattern keep our value. Partners: B -> A, F, D, G; G -> B, A, F; D -> A, F, B (those visible on the view).
Smoothing (10 minutes) and lags (0, -4) were fixed from the map before this script was run.
Benches as round 25 (cache/r17_hidden__{T,J}.pkl, column LV = ours). Output: reports/figures/round26_hidden.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
from methods import compose as CP  # noqa: E402
from methods import r26_map as M  # noqa: E402

ev = C.ev
UI = ev.UI
OUT = os.path.join(ev.ROOT, "reports", "figures", "round26_hidden.txt")
SMOOTH, LAGS = 10, (0, -4)
PARTNERS = {"cam_B": ("cam_A", "cam_F", "cam_D", "cam_G"), "cam_G": ("cam_B", "cam_A", "cam_F"), "cam_D": ("cam_A", "cam_F", "cam_B")}
BAR = 0.04
rng = np.random.default_rng(26)
KEY = {"2026-09-04": "F04", "2026-09-05": "S05", "2026-09-11": "F11", "2026-09-12": "S12", "2026-09-18": "F18", "2026-09-19": "S19"}
SAME_WEEK = {"F04": "S05", "S05": "F04", "F11": "S12", "S12": "F11", "F18": "S19", "S19": "F18"}


def dev_series(D, d, v, V, exclude):
    """smoothed deviation of camera v on day d (values V), pattern from the other same-weekday days not in exclude"""
    y = V[:, UI[v]]
    if not np.isfinite(y).any():
        return np.full(1440, np.nan)
    p, n = M.pattern(D, d, v, exclude=exclude, target=y)
    ok = np.isfinite(y) & np.isfinite(p) & (p > 0)
    if ok.sum() < 30:
        return np.full(1440, np.nan)
    t = np.flatnonzero(ok)
    dv = np.log(np.maximum(y[t], 0.5)) - np.log(p[t])
    dv -= np.median(dv)
    out = np.full(1440, np.nan)
    out[t] = M.smooth_series(t, dv, SMOOTH)
    return out


def raw_dev(D, d, u, exclude):
    _, _, V = D[d]
    y = V[:, UI[u]]
    p, n = M.pattern(D, d, u, exclude=exclude)
    ok = np.isfinite(y) & np.isfinite(p) & (p > 0)
    out = np.full(1440, np.nan)
    if ok.sum() >= 30:
        t = np.flatnonzero(ok)
        dv = np.log(np.maximum(y[t], 0.5)) - np.log(p[t])
        out[t] = dv - np.median(dv)
    return out


def X_of(devs, partners):
    cols = [M.shift(devs[v], lag) for v in partners for lag in LAGS]
    return np.column_stack(cols)


def fit_beta(D, u, partners, exclude, phase=None):
    """least squares of u's minute deviation on the partners' smoothed deviations, over the allowed days
    (phase: only the minutes of that prayer phase)"""
    Ys, Xs = [], []
    for e, (day, wd, V) in D.items():
        if e in exclude or not np.isfinite(V[:, UI[u]]).any():
            continue
        ex = tuple(exclude) + (e,)
        y = raw_dev(D, e, u, tuple(exclude))
        devs = {v: dev_series(D, e, v, V, tuple(exclude)) for v in partners}
        X = X_of(devs, partners)
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        if phase is not None:
            ok &= M.phase_of(day, np.arange(1440)) == phase
        if ok.sum() >= 30:
            Ys.append(y[ok])
            Xs.append(X[ok])
    if not Ys:
        return None
    Y, X = np.concatenate(Ys), np.vstack(Xs)
    lam = 0.05 * len(Y)
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def estimate(D, xkey, view, g, exclude):
    """PAT and DEV on the rows g of one (view, hidden camera)"""
    u = g.unit.iloc[0]
    m = g.minute_of_day.values.astype(int)
    day = D[xkey][0]
    # u's pattern on X: other same-weekday days (not in exclude), scaled to one source (the level is set by the sums later)
    p, n = M.pattern(D, xkey, u, exclude=exclude, target=np.ones(1440))
    pat = p[m]
    vis = [v for v in PARTNERS[u] if np.isfinite(view.values[:, UI[v]]).any()]
    out = {"PAT": pat, "DEV": pat.copy(), "DEVX": pat.copy(), "n_src": n, "partners": "+".join(v[-1] for v in vis)}
    if vis:
        devs = {v: dev_series(D, xkey, v, view.values, exclude) for v in vis}
        b = fit_beta(D, u, vis, exclude + (xkey,))
        if b is not None:
            X = X_of(devs, vis)[m]
            Xz = np.where(np.isfinite(X), X, 0.0)
            out["DEV"] = pat * np.exp(Xz @ b)
            out["beta"] = b
        bx = fit_beta(D, u, vis, exclude + (xkey,), phase="exit")
        if bx is not None:
            X = X_of(devs, vis)[m]
            Xz = np.where(np.isfinite(X), X, 0.0)
            ex = M.phase_of(day, m) == "exit"
            out["DEVX"] = pat * np.exp(np.where(ex, Xz @ bx, 0.0))
    # oracle (diagnostic only, uses the truth): the pattern x the TRUE deviation, 10-minute moving average
    td = raw_dev(D, xkey, u, exclude)
    tt = np.flatnonzero(np.isfinite(td))
    sm = np.full(1440, np.nan)
    if len(tt):
        sm[tt] = M.smooth_series(tt, td[tt], SMOOTH)
    out["ORACLE"] = pat * np.exp(np.where(np.isfinite(sm[m]), sm[m], 0.0))
    return out


def finish(g, x):
    """minutes without a value keep ours; then the two window sums of ours"""
    base = g.LV.values.astype(float)
    x = np.where(np.isfinite(x) & (x > 0), x, np.nan)
    if np.isfinite(x).sum() < 10:
        return base
    inwd = CP._r19_in_wd(g.day.iloc[0], g.minute_of_day.values.astype(int))
    full = base.copy()
    for side in (True, False):
        i = np.flatnonzero(inwd == side)
        ok = i[np.isfinite(x[i])]
        if len(ok) >= 5:
            full[ok] = x[ok] * base[ok].sum() / x[ok].sum()
    return CP._r19_two_window(full, base, inwd)


def views():
    vs = {}
    for f in ev.build_testweek_folds():
        for t in f.targets:
            vs[t.view.name] = t.view
    for f in ev.build_folds("both_weeks_jit"):
        for t in f.targets:
            vs[t.view.name] = t.view
    return vs


def build():
    D = M.days()
    parts = []
    for nm in ("T", "J"):
        d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{nm}.pkl"))
        d["bench"] = nm
        parts.append(d)
    H = pd.concat(parts, ignore_index=True)
    VS = views()
    out, info = [], []
    cache = {}
    for (rec, u), g in H.groupby(["recording", "unit"], sort=False):
        g = g.sort_values("minute_of_day").copy()
        xkey = KEY[g.day.iloc[0]]
        bench = g.bench.iloc[0]
        exclude = (xkey,) if bench == "T" else (xkey, SAME_WEEK[xkey])
        e = estimate(D, xkey, VS[rec], g, tuple(exclude))
        g["PAT"] = finish(g, e["PAT"])
        g["DEV"] = finish(g, e["DEV"])
        g["ORACLE"] = finish(g, e["ORACLE"])
        g["DEVX"] = finish(g, e["DEVX"])
        g["MIXX"] = np.exp(0.5 * np.log(np.clip(g.LV, 0.1, None)) + 0.5 * np.log(np.clip(g.DEVX, 0.1, None)))
        g["MIXX"] = CP._r19_two_window(g.MIXX.values, g.LV.values, CP._r19_in_wd(g.day.iloc[0], g.minute_of_day.values.astype(int)))
        g["MIX"] = np.exp(0.5 * np.log(np.clip(g.LV, 0.1, None)) + 0.5 * np.log(np.clip(g.DEV, 0.1, None)))
        g["MIX"] = CP._r19_two_window(g.MIX.values, g.LV.values, CP._r19_in_wd(g.day.iloc[0], g.minute_of_day.values.astype(int)))
        key = (bench, g.day.iloc[0], u)
        if key not in cache:
            cache[key] = 1
            info.append(dict(bench=bench, day=g.day.iloc[0], unit=u, n_src=e["n_src"], partners=e["partners"],
                             beta=" ".join(f"{x:+.2f}" for x in e.get("beta", [])), covered=float(np.isfinite(e["PAT"]).mean())))
        out.append(g)
    H = pd.concat(out, ignore_index=True)
    H["evk"] = H.recording.str.replace(r"[#@].*$", "", regex=True) + "|" + H.blk.astype(str)
    return H, pd.DataFrame(info)


def delta(g, c, n=3000):
    den = np.abs(g.y - g.ref_score).sum()
    dd = (np.abs(g.y - g[c]) - np.abs(g.y - g.LV)).values / den
    s = pd.Series(dd).groupby(g.evk.values).sum().values
    bs = np.array([s[rng.integers(0, len(s), len(s))].sum() for _ in range(n)])
    return dd.sum(), np.percentile(bs, 5), np.percentile(bs, 95)


CELLS = [("T", "2026-09-19", ("cam_B", "cam_G")), ("T", "2026-09-18", ("cam_D",)), ("J", "2026-09-11", ("cam_B", "cam_G")),
         ("J", "2026-09-04", ("cam_B", "cam_G")), ("J", "2026-09-12", ("cam_D",)), ("J", "2026-09-05", ("cam_D",))]


def main():
    lines = []
    say = C.say_to(lines)
    H, I = build()
    H.to_pickle(os.path.join(ev.ROOT, "tmp", "r26", "hidden_rows.pkl"))
    say("# Round 26: hidden estimators from the co-movement map (methods/r26_hidden.py)")
    say("## 1. What each bench cell had: pattern sources, partners on the view, fitted weights (per partner: lag 0, lag -4)")
    for r in I.itertuples():
        say(f"   {r.bench}@{r.day[5:]} {r.unit[-1]}: pattern sources {r.n_src}, minutes covered {r.covered:.0%}, partners {r.partners or '-'}, b = {r.beta or '-'}")
    say("\n## 2. Hidden ratio: ours, and the change of each candidate (negative = better), 90% interval over blocks")
    res = {}
    for bn, day, units in CELLS:
        for scope in list(units) + (["all"] if len(units) > 1 else []):
            d = H[(H.bench == bn) & (H.day == day) & (H.unit.isin(units) if scope == "all" else (H.unit == scope))]
            r0 = np.abs(d.y - d.LV).sum() / np.abs(d.y - d.ref_score).sum()
            cells = []
            for c in ("PAT", "DEV", "MIX", "DEVX", "MIXX"):
                t = delta(d, c)
                res[(c, bn, day, scope)] = t[0]
                cells.append(f"{c} {t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]")
            say(f"   {bn}@{day[5:]} {scope if scope == 'all' else scope[-1]:3s}: ours {r0:.3f} | " + "   ".join(cells))
    say("\n## 3. The rule (B/G test-week cell <= -0.040 and the D test-week cell the same way)")
    for c in ("DEV", "MIX", "PAT", "DEVX", "MIXX"):
        a, b = res[(c, "T", "2026-09-19", "all")], res[(c, "T", "2026-09-18", "cam_D")]
        say(f"   {c}: T@09-19 B/G {a:+.3f}, T@09-18 D {b:+.3f} -> {'PASS' if (a <= -BAR and b <= 0) else 'fail'}")
    say("\n## 4. What the partners add on top of the pattern (DEV - PAT) per cell")
    for bn, day, units in CELLS:
        d = H[(H.bench == bn) & (H.day == day) & H.unit.isin(units)]
        den = np.abs(d.y - d.ref_score).sum()
        say(f"   {bn}@{day[5:]}: all phases {(np.abs(d.y - d.DEV).sum() - np.abs(d.y - d.PAT).sum()) / den:+.3f}; exit phase only "
            f"{(np.abs(d.y - d.DEVX).sum() - np.abs(d.y - d.PAT).sum()) / den:+.3f}")
    say("\n## 5. For scale: the pattern x the TRUE 10-minute deviation (uses the truth; what a perfect partner would give)")
    for bn, day, units in CELLS:
        d = H[(H.bench == bn) & (H.day == day) & H.unit.isin(units)]
        den = np.abs(d.y - d.ref_score).sum()
        r = lambda c: np.abs(d.y - d[c]).sum() / den  # noqa: E731
        gap = r("PAT") - r("ORACLE")
        say(f"   {bn}@{day[5:]}: ours {r('LV'):.3f}  pattern {r('PAT'):.3f}  pattern + partners {r('DEV'):.3f}  pattern + true deviation {r('ORACLE'):.3f}"
            f"  -> the partners recover {(r('PAT') - r('DEV')) / gap if gap > 0 else float('nan'):+.0%} of what the true deviation is worth")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
