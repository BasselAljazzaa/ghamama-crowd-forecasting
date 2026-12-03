"""
Round 31, tasks A and B: forecast of the big cameras A / E / F.

Rows: every scored forecast row of the J and T bench tables (cache/r22/r20_tabs.pkl, ours = v2) and of TL
(cache/r28/tl_table.pkl, v2). last = the forecast reference (last released value before `now`), m = log(v2 / last).
A  learned gate: pred = last x exp(alpha x m), alpha in [0, 1] from a LightGBM fitted (weighted L1 = people-weighted MAE:
   target clip(r / m, -0.5, 1.5) with r = log(y / last), weight |m| x last) on A/E/F rows of the OTHER days only
   (leave-one-day-out over Sep 4, 5, 11, 12, 18, 19). Features (all known at `now`): camera, horizon, m, |m|, minutes
   from each prayer's adhan (clipped +-120), minutes to the next adhan, weekday, the camera's volatility over the 10
   minutes before `now` (std of 1-minute log changes) and its 10-minute trend.
B  one crowd: m_bar = mean of v2's m over the visible big cameras (A, E, F) at the same (recording, now, horizon);
   B1 pred = last x exp(m_bar) (the common move split by each camera's current level), B2 = last x exp((m + m_bar) / 2).
Judged on the forecast KIND ratio of each cell (only A/E/F rows change). Output: reports/figures/round31_forecast.txt,
cache/r31/fc_table.pkl.   python methods/r31_gate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures", "round31_forecast.txt")
BIG = ["cam_A", "cam_E", "cam_F"]
DAYS = ["2026-09-04", "2026-09-05", "2026-09-11", "2026-09-12", "2026-09-18", "2026-09-19"]


def load_rows():
    O = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "r20_tabs.pkl"))["forecast"]
    O = O.rename(columns={"ours": "v2"})
    O["recording"] = O.id.str.rsplit("_", n=2).str[0].str.rsplit("_cam", n=1).str[0]
    O["recording"] = O.id.str.replace(r"_cam_[A-M]_\d{4}$", "", regex=True)
    hh = O.id.str[-4:]
    O["minute_of_day"] = hh.str[:2].astype(int) * 60 + hh.str[2:].astype(int)
    O["horizon"] = O.minute_of_day - O.now_minute_of_day
    TL = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl"))
    TL = TL[TL.kind == "forecast"].assign(bench="TL")
    cols = ["id", "bench", "layout", "day", "recording", "unit", "minute_of_day", "now_minute_of_day", "horizon", "y", "ref_score", "v2"]
    D = pd.concat([O[cols], TL[cols]], ignore_index=True)
    D = D[D.unit.isin(ev.SCORED_UNITS) & D.ref_score.notna() & (D.ref_score > 0)].reset_index(drop=True)
    return D


def add_features(D):
    full, rel, _ = ev.load_data()
    src = {r.day: r.values for r in full.values() if r.day in ("2026-09-11", "2026-09-12")}
    for r in full.values():
        if r.day in ("2026-09-04", "2026-09-05"):
            V = src.setdefault(r.day, np.full((1440, 13), np.nan))
            ok = np.isfinite(r.values)
            V[ok] = r.values[ok]
    for r in rel.values():
        src[r.day] = r.values
    vol, trd = np.full(len(D), np.nan), np.full(len(D), np.nan)
    for (day, u, now), idx in D.groupby(["day", "unit", "now_minute_of_day"]).groups.items():
        V = src[day][:, ev.UI[u]]
        now = int(now)
        x = np.log(np.clip(V[max(now - 10, 0):now + 1], 1, None))
        d = np.diff(x)
        vol[idx] = np.nanstd(d) if np.isfinite(d).sum() >= 4 else np.nan
        ok = np.flatnonzero(np.isfinite(x))
        trd[idx] = (x[ok[-1]] - x[ok[0]]) if len(ok) >= 2 else np.nan
    D["vol"], D["trend"] = vol, trd
    D["last"] = D.ref_score
    D["m"] = np.log(np.clip(D.v2, .5, None) / np.clip(D["last"], .5, None))
    D["r"] = np.log(np.clip(D.y, .5, None) / np.clip(D["last"], .5, None))
    nxt = np.full(len(D), np.nan)
    for p in ev.DAY_PRAYERS:
        D["to_" + p] = 0.0
    for day, idx in D.groupby("day").groups.items():
        P = ev.prayer_times(day)
        mins = D.loc[idx, "minute_of_day"].values
        for p in ev.DAY_PRAYERS:
            D.loc[idx, "to_" + p] = np.clip(mins - P[p], -120, 120)
        nows = D.loc[idx, "now_minute_of_day"].values
        diffs = np.array([[P[p] - n for p in ev.DAY_PRAYERS] for n in nows])
        diffs[diffs < 0] = 999
        nxt[np.asarray(idx)] = np.clip(diffs.min(1), 0, 300)
    D["to_next"] = nxt
    D["fri"] = D.layout.astype(str).str.startswith("Fri").astype(int)
    D["ucode"] = D.unit.map({u: i for i, u in enumerate(ev.UNITS)})
    # phase of the target minute, by the nearest preceding / following adhan
    ph = []
    for day, g in D.groupby("day"):
        P = ev.prayer_times(day)
        for i, mm in zip(g.index, g.minute_of_day.values):
            best = None
            for p in ev.DAY_PRAYERS:
                d = mm - P[p]
                if -30 <= d < 0:
                    best = f"{p}-pre"
                elif 0 <= d < 15:
                    best = best or f"{p}-prayer"
                elif 15 <= d < 50:
                    best = f"{p}-exit"
                elif 50 <= d < 90 and best is None:
                    best = f"{p}-after"
            ph.append((i, best or "quiet"))
    D.loc[[i for i, _ in ph], "phase"] = [p for _, p in ph]
    return D


FEATS = ["ucode", "horizon", "m", "am", "to_dhuhr", "to_asr", "to_maghrib", "to_isha", "to_next", "fri", "vol", "trend"]


def gate(D):
    import lightgbm as lgb
    D["am"] = D.m.abs()
    D["alpha"] = 1.0
    big = D.unit.isin(BIG) & (D.m.abs() > 1e-3)
    z = np.clip(D.r / D.m.where(D.m.abs() > 1e-3), -0.5, 1.5)
    w = D.m.abs() * D["last"]
    for d in DAYS:
        tr = big & (D.day != d) & z.notna()
        te = big & (D.day == d)
        if not te.any():
            continue
        mdl = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=300, learning_rate=0.03, num_leaves=15,
                                min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=31)
        mdl.fit(D.loc[tr, FEATS], z[tr], sample_weight=w[tr])
        D.loc[te, "alpha"] = np.clip(mdl.predict(D.loc[te, FEATS]), 0, 1)
    D["gate"] = D["last"] * np.exp(D.alpha * D.m)
    return D


def crowd(D):
    b = D[D.unit.isin(BIG)]
    mbar = b.groupby(["bench", "recording", "now_minute_of_day", "horizon"]).m.mean().rename("mbar")
    D = D.merge(mbar, left_on=["bench", "recording", "now_minute_of_day", "horizon"], right_index=True, how="left")
    isb = D.unit.isin(BIG) & D.mbar.notna()
    D["B1"] = np.where(isb, D["last"] * np.exp(D.mbar), D.v2)
    D["B2"] = np.where(isb, D["last"] * np.exp(0.5 * D.m + 0.5 * D.mbar), D.v2)
    return D


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def boot(g, c, n=1000, seed=31):
    rng = np.random.default_rng(seed)
    k = g.recording.str[:13] + "|" + g.now_minute_of_day.astype(int).astype(str)
    E = k.unique()
    idx = {e: np.flatnonzero(k.values == e) for e in E}
    bs = []
    for _ in range(n):
        s = g.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])]
        bs.append(ratio(s, c) - ratio(s, "v2"))
    return np.quantile(bs, .05), np.quantile(bs, .95)


def main():
    D = add_features(load_rows())
    D = gate(D)
    D = crowd(D)
    D.to_pickle(os.path.join(ev.CACHE_DIR, "r31", "fc_table.pkl"))
    L = ["# Round 31 forecast A (learned gate on A/E/F, leave-one-day-out) and B (one crowd). Change of the forecast KIND ratio vs v2",
         "# [90% interval by resampling `now` cycles]"]
    for (b, day), g in D.groupby(["bench", "day"]):
        g = g.reset_index(drop=True)
        s = f"{b:2s} {day} n {len(g):5d} v2 {ratio(g, 'v2'):.3f} | mean alpha (A/E/F) {g[g.unit.isin(BIG)].alpha.mean():.2f} |"
        for c in ("gate", "B1", "B2"):
            lo, hi = boot(g, c)
            s += f" {c} {ratio(g, c) - ratio(g, 'v2'):+.3f} [{lo:+.3f},{hi:+.3f}] |"
        L.append(s)
    L.append("\n## by phase (A/E/F rows only; change of their ratio vs v2), cells pooled per bench x weekday")
    D["wd"] = np.where(D.layout.astype(str).str.startswith("Fri"), "Fri", "Sat")
    for (b, wd), g in D[D.unit.isin(BIG)].groupby(["bench", "wd"]):
        parts = []
        for ph, q in g.groupby("phase"):
            if len(q) < 60:
                continue
            parts.append(f"{ph} {ratio(q, 'v2'):.2f}->{ratio(q, 'gate') - ratio(q, 'v2'):+.2f}/{ratio(q, 'B2') - ratio(q, 'v2'):+.2f} (a {q.alpha.mean():.2f})")
        L.append(f"   {b} {wd}: " + "; ".join(parts))
    txt = "\n".join(L)
    print(txt)
    open(FIG, "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
