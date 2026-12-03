"""
Round 36: forward kinds under the host's interpretation (a) (reports/round_36_designs.md).
Inputs of a hole: rows <= now of its recording, the hole's timestamp, prayer times. Rows after `now` enter ONLY through
the parameters of a per-recording curve fitted on that recording's released rows.

Per-recording curve ("shaped bridge"), camera u, recording R:
  P_u(t)  prayer-aligned log profile of u from OTHER days (same weekday when available, else any; 5-min smoothing)
  r_u(t)  = log V_u(t) - P_u(t) at R's released minutes; the fitted curve is the piecewise-linear interpolation of r_u
          between released minutes (fitted on all of R's released rows), so  S_u(t) = exp(P_u(t) + r_u(t)).
  At a forecast minute t in (now, next block): S_u(t) interpolates r_u between the end of the block at `now` (mean over
  the last 3 released minutes) and the start of the next released block (mean over its first 3 minutes).
Forecast = exp((1 - w_h) log v2 + w_h log S), w_h per horizon h learned on J leave-one-day-out (grid 0..1).
The last cycle of a recording (no later block) keeps v2.
Hidden-future (hidden camera): AFR (round 13) fed with the blended forecasts of the visible cameras instead of v2's;
HF = exp(0.5 log v2_HF + 0.5 log AFR_x(blend)).
Bench J (both_weeks_jit: real layouts on Sep 4/5/11/12; per-recording fits use only that view's released rows).
    python methods/r36_bridge.py run | table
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

OUT = os.path.join(ev.CACHE_DIR, "r36", "j")
assert os.path.abspath(OUT).startswith(ev.ROOT)


def profile(day, weekday, u, sources):
    """log profile of camera u on `day`'s clock from other days (prayer-warped), smoothed."""
    j = ev.UI[u]
    t = np.arange(1440)
    same, other = [], []
    for s in sources:
        if s.day == day:
            continue
        wp = np.rint(ev.prayer_warp(day, s.day, t)).astype(int).clip(0, 1439)
        x = s.values[wp, j]
        x = np.where(np.isfinite(x) & (x > 0), np.log(np.clip(x, 0.5, None)), np.nan)
        (same if s.weekday == weekday else other).append(x)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps = np.nanmean(np.vstack(same), 0) if same else np.full(1440, np.nan)
        po = np.nanmean(np.vstack(other), 0) if other else np.full(1440, np.nan)
    p = np.where(np.isfinite(ps), ps, po)
    return pd.Series(p).rolling(5, center=True, min_periods=1).mean().values


def bridge_rows(view, holes, sources):
    """shaped and plain bridges for forecast holes of `view` (rows of `holes` with kind forecast)."""
    V = view.values
    out = pd.DataFrame(index=holes.index, columns=["S", "L", "nxt"], dtype=float)
    for u, g in holes.groupby("unit"):
        j = ev.UI[u]
        col = V[:, j]
        fin = np.flatnonzero(np.isfinite(col) & (col > 0))
        if len(fin) < 10:
            continue
        P = profile(view.day, view.weekday, u, sources)
        for now, gn in g.groupby("now_minute_of_day"):
            now = int(now)
            left = fin[fin <= now]
            right = fin[fin > now + 15]
            if not len(left) or not len(right) or now - left.max() > 5:
                continue
            a = left[-3:]
            b0 = right.min()
            b = right[right <= b0 + 2][:3]
            ta, tb = float(a.mean()), float(b.mean())
            la, lb = np.log(col[a]).mean(), np.log(col[b]).mean()
            ra = np.nanmean(np.log(col[a]) - P[a]) if np.isfinite(P[a]).any() else np.nan
            rb = np.nanmean(np.log(col[b]) - P[b]) if np.isfinite(P[b]).any() else np.nan
            m = gn.minute_of_day.values.astype(int)
            fr = (m - ta) / (tb - ta)
            L = np.exp(la * (1 - fr) + lb * fr)
            S = np.exp(P[m] + ra * (1 - fr) + rb * fr) if np.isfinite(ra) and np.isfinite(rb) else L
            S = np.where(np.isfinite(S), S, L)
            out.loc[gn.index, "S"] = S
            out.loc[gn.index, "L"] = L
            out.loc[gn.index, "nxt"] = b0 - now
    return out


def job(i):
    path = os.path.join(OUT, f"J_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = ev.build_folds("both_weeks_jit")[i]
    a = V2Algorithm(0).fit(f.train)
    out = []
    srcs = list(f.train.full.values()) + [r for n, r in f.train.released.items()]
    for t in f.targets:
        h = t.holes[t.holes.kind.isin(ev.FORWARD_KINDS) & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        if "ref_score" not in h:
            h["ref_score"] = h.reference
        h = h.reset_index(drop=True)
        h["v2"] = ev.predict_target(a, ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings))
        fc = h.kind == "forecast"
        B = bridge_rows(t.view, h[fc], [s for s in srcs if s.name != t.view.name])
        h.loc[fc, ["S", "L", "nxt"]] = B.values
        h["fold"], h["target"], h["fold_i"] = f.name, t.view.name, i
        out.append(h)
    pd.concat(out, ignore_index=True).to_pickle(path)
    return path, time.time() - t0


def run(workers=10):
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, range(10)):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def lg(x):
    return np.log(np.clip(np.asarray(x, float), 0.5, None))


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


W_GRID = np.round(np.linspace(0, 1, 11), 2)


def learn_w(F, col="S"):
    """w per horizon minimising the summed absolute error on F (rows with a bridge)."""
    w = {}
    for hz, g in F.groupby("horizon"):
        errs = [np.abs(np.exp((1 - x) * lg(g.v2) + x * lg(g[col])) - g.y).sum() for x in W_GRID]
        w[int(hz)] = float(W_GRID[int(np.argmin(errs))])
    return w


def apply_w(F, w, col="S"):
    ww = F.horizon.astype(int).map(w).fillna(0).values
    ok = F[col].notna().values
    return np.where(ok, np.exp((1 - ww) * lg(F.v2) + ww * lg(F[col].fillna(1))), F.v2)


def table():
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "J_*.pkl")))], ignore_index=True)
    M = M[M.ref_score.notna()]
    M["day"] = M.target.str[:8]
    F = M[M.kind == "forecast"].copy()
    L = ["# Round 36: (a)-forecast on J (real layouts, truth inside the blank). Ratio per day; w learned leave-one-day-out"]
    F["blend"] = np.nan
    F["blendL"] = np.nan
    W = {}
    for d in sorted(F.day.unique()):
        tr = F[(F.day != d) & F.S.notna()]
        w = learn_w(tr, "S"); wl = learn_w(tr, "L")
        W[d] = w
        te = F.day == d
        F.loc[te, "blend"] = apply_w(F[te], w, "S")
        F.loc[te, "blendL"] = apply_w(F[te], wl, "L")
    for c in ("S", "L"):
        F[c + "_f"] = F[c].fillna(F.v2)
    for d, g in F.groupby("day"):
        cov = g.S.notna().mean()
        L.append(f"   {d}: n {len(g):5d} bridge coverage {cov:.0%} | v2 {ratio(g, 'v2'):.3f} | shaped bridge alone {ratio(g, 'S_f'):.3f}"
                 f" | plain bridge alone {ratio(g, 'L_f'):.3f} | v2 + shaped (learned w) {ratio(g, 'blend'):.3f}"
                 f" | v2 + plain {ratio(g, 'blendL'):.3f}")
    wall = learn_w(F[F.S.notna()], "S")
    L.append("   w per horizon (all J days): " + " ".join(f"{h}:{w:.1f}" for h, w in sorted(wall.items())))
    for d, w in W.items():
        L.append(f"   w learned without {d}: " + " ".join(f"{w[h]:.1f}" for h in sorted(w)))
    F.to_pickle(os.path.join(ev.CACHE_DIR, "r36", "j_forecast.pkl"))
    pd.to_pickle(wall, os.path.join(ev.CACHE_DIR, "r36", "w_forecast.pkl"))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round36_forecast.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
