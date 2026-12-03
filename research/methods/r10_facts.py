"""
Round 10: the descriptive facts and oracle experiments behind reports/round_10_designs.md (section 1),
plus two diagnostics used in the report. Nothing here selects a method.

  F1  hidden ratio as a function of the precision of the block level (true block level + noise)
  F2  hidden-future oracles: true level of each 15-minute cycle; true level over the 5/10/20 minutes up
      to `now`; true previous-block level relative to H6
  F3  which cameras carry D's block level from one day to another (leave one day out)
  F5  cameras I-M: correlation with D / B / G beyond A, E, F; L/A on Friday vs Saturday; proxy test
  F6  missing: coverage of the other day's shape
  X1  (report) day-level bias of the anchor level and of H6 per bench day
  X2  (report) D's deviation from the other-week climatology on Sep 11, 12, 18
Output: reports/figures/round10_facts.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods.hidden import window_means  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round10_facts.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def blocks_truth():
    """Block means (truth) of every camera on every full day (Saturday layout's blocks, prayer-aligned)
    and on the released test days; block index = position in the Saturday layout."""
    full, rel, _ = ev.load_data()
    st = np.array([b[0] for b in ev.released_blocks(rel[ev.LAYOUTS["Sat"]])])
    rows = []

    def add(rec, view, T):
        for b in ev.released_blocks(view):
            m = ev.prayer_warp(rec.day, "2026-09-19", b[0])
            d = dict(day=rec.day, start=int(b[0]), bi=int(np.argmin(np.abs(st - m))))
            for u in ev.UNITS:
                x = T[b, ev.UI[u]]
                d[u[-1]] = np.nanmean(x) if np.isfinite(x).sum() >= 5 else np.nan
            rows.append(d)
    for rec in full.values():
        view, _ = ev.transplant(rec, "Sat")
        add(rec, view, rec.values)
    for r in ev.LAYOUTS.values():
        add(rel[r], rel[r], rel[r].values)
    B = pd.DataFrame(rows)
    B["fri"] = pd.to_datetime(B.day).dt.dayofweek == 4
    B["wk"] = B.day.map(ev.week_of)
    return B


def f1(P):
    say("== F1: hidden ratio with the true block level + log-noise (20 draws) ==")
    X = P["FJ"].copy()
    kb = X.recording + "|" + X.unit + "|" + X.cycle.astype(str)
    X["kt"] = np.log(X.groupby(kb).y.transform("sum") / X.groupby(kb).H6.transform("sum"))
    rng = np.random.default_rng(0)
    keys = kb.unique()
    for lay in ("Sat", "Fri"):
        g = X[X.layout == lay]
        k = kb[g.index]
        w = g.groupby(k).y.sum()
        kt = g.groupby(k).kt.first()
        say(f"  {lay}: H6 {ratio(g, 'H6'):.3f}; H6 block log-error RMS (level-weighted) {np.sqrt((kt ** 2 * w).sum() / w.sum()):.3f}")
        for s in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
            r = []
            for _ in range(20):
                e = pd.Series(rng.normal(0, s, len(keys)), index=keys)
                r.append(ratio(g.assign(p=g.H6 * np.exp(g.kt + e.reindex(k).values)), "p"))
            say(f"    noise sd {s:.2f} -> {np.mean(r):.3f}")


def f2(P):
    say("\n== F2: hidden-future oracles (J) ==")
    full, _, _ = ev.load_data()
    hf = P["J"][P["J"].kind == "hidden-future"].copy()
    hf["base"] = hf.recording.str.split("@").str[0]
    k = hf.recording + "|" + hf.unit + "|" + hf.now_minute_of_day.astype(str)
    hf["cyc"] = hf.v2 * hf.groupby(k).y.transform("mean") / hf.groupby(k).v2.transform("mean")
    first = hf.sort_values("horizon").groupby(k[hf.sort_values("horizon").index]).v2.apply(lambda s: s.iloc[:3].mean())
    hf["h13"] = k.map(first)
    H = P["FJ"].groupby(["recording", "unit", "cycle"]).agg(ys=("y", "sum"), hs=("H6", "sum"))
    kb = (H.ys / H.hs).reindex(pd.MultiIndex.from_arrays([hf.recording, hf.unit, hf.now_minute_of_day])).values
    hf["prevblk"] = hf.v2 * np.where(np.isfinite(kb), kb, 1.0)
    for w in (5, 10, 20):
        tr = [np.nanmean(full[b].values[int(n) - w + 1:int(n) + 1, ev.UI[u]]) for b, u, n in
              zip(hf.base, hf.unit, hf.now_minute_of_day)]
        hf[f"now{w}"] = hf.v2 * np.array(tr) / hf.h13
    for lay in ("Sat", "Fri"):
        g = hf[hf.layout == lay]
        say(f"  {lay}: v2 {ratio(g, 'v2'):.3f} | true cycle level {ratio(g, 'cyc'):.3f} | true level at now: 5 min "
            f"{ratio(g, 'now5'):.3f}, 10 min {ratio(g, 'now10'):.3f}, 20 min {ratio(g, 'now20'):.3f} | true previous-block "
            f"level vs H6 {ratio(g, 'prevblk'):.3f}")


def f3(B):
    say("\n== F3: D's block level from one anchor camera, leave one day out (same block; same weekday type in blocks 0-2) ==")
    D = B[np.isfinite(B.D)]
    cams = list("ABCEFGH")
    res = []
    for _, r in D.iterrows():
        o = D[(D.day != r.day) & (D.bi == r.bi)]
        if r.bi <= 2:
            o = o[o.fri == r.fri]
        d = dict(day=r.day, bi=r.bi)
        for c in cams:
            v = np.log(o.D / o[c]).dropna()
            d[c] = (np.log(r[c]) + v.mean() - np.log(r.D)) if len(v) and np.isfinite(r[c]) else np.nan
        res.append(d)
    R = pd.DataFrame(res)
    say("  RMS per anchor: " + "  ".join(f"{c} {np.sqrt(np.nanmean(R[c] ** 2)):.3f}" for c in cams))
    for combo in ("AFH", "ACFH", "BG", "ABCEFGH"):
        e = R[list(combo)].mean(1)
        say(f"  {combo:8s} RMS {np.sqrt(np.nanmean(e ** 2)):.3f}; Sep 12 only {np.sqrt(np.nanmean(e[R.day == '2026-09-12'] ** 2)):.3f}")
    say("  D/A per block and day:\n" + D.assign(DA=D.D / D.A).pivot_table(index="bi", columns="day", values="DA").round(3).to_string())


def f5(B):
    say("\n== F5: cameras I-M (released test rows) ==")
    _, rel, _ = ev.load_data()
    for lay, tgt in (("Fri", "cam_D"), ("Sat", "cam_B"), ("Sat", "cam_G")):
        V = rel[ev.LAYOUTS[lay]].values
        S = window_means(V, -4, 4)
        with np.errstate(all="ignore"):
            base = np.nanmean(np.log(S[:, [ev.UI[c] for c in ("cam_A", "cam_E", "cam_F")]]), 1)
            y = np.log(S[:, ev.UI[tgt]]) - base
            out = []
            for c in ("cam_C", "cam_H") + tuple(ev.UNITS[8:]):
                x = np.log(S[:, ev.UI[c]]) - base
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 30:
                    out.append(f"{c[-1]} {np.corrcoef(x[ok], y[ok])[0, 1]:+.2f} (n={ok.sum()})")
        say(f"  {lay} corr of log({tgt[-1]}/AEF) with log(camera/AEF): " + "  ".join(out))
    F, S = B[B.day == "2026-09-18"].set_index("bi"), B[B.day == "2026-09-19"].set_index("bi")
    say("  L/A per block, Friday / Saturday: " + "  ".join(
        f"b{b} {F.loc[b, 'L'] / F.loc[b, 'A']:.3f}/{S.loc[b, 'L'] / S.loc[b, 'A']:.3f}"
        for b in F.index if b in S.index and np.isfinite(F.loc[b, "L"]) and np.isfinite(S.loc[b, "L"])))
    tr = B[B.day < "2026-09-18"]
    rms = lambda s: float(np.sqrt(np.nanmean(np.square(s))))  # noqa: E731
    say("  proxy test on blocks with I-M on both days (C, H as the hidden camera; same-week ratio vs climatology):")
    for X in ("C", "H"):
        cells = []
        for Y in "ACEFHIJKLM":
            if Y == X:
                continue
            es, ec = [], []
            for Tg, Ot, wd in ((S, F, 5), (F, S, 4)):
                for b in Tg.index:
                    if b not in Ot.index or not (b in (4, 5, 6, 7, 11)):
                        continue
                    if np.isfinite(Tg.loc[b, X]) and np.isfinite(Tg.loc[b, Y]) and np.isfinite(Ot.loc[b, X]) and np.isfinite(Ot.loc[b, Y]):
                        es.append(np.log(Tg.loc[b, Y] * Ot.loc[b, X] / Ot.loc[b, Y] / Tg.loc[b, X]))
                    t = tr[tr.bi == b]
                    v = np.log(t[X] / t[Y]).dropna()
                    if len(v) and np.isfinite(Tg.loc[b, Y]) and np.isfinite(Tg.loc[b, X]):
                        ec.append(np.log(Tg.loc[b, Y]) + v.mean() - np.log(Tg.loc[b, X]))
            cells.append(f"{Y} sw {rms(es) if es else np.nan:.2f} / clim {rms(ec) if ec else np.nan:.2f}")
        say(f"    {X}: " + "  ".join(cells))


def f6():
    say("\n== F6: missing gaps with the same camera released at the warped gap and ends on the other test day ==")
    _, rel, holes = ev.load_data()
    m = holes[(holes.kind == "missing") & holes.unit.isin(ev.SCORED_UNITS)].sort_values(["recording", "unit", "minute_of_day"])
    run = (m.groupby(["recording", "unit"]).minute_of_day.diff() != 1).cumsum()
    tot = ok = okh = 0
    for _, g in m.groupby(run):
        r, u = g.recording.iloc[0], g.unit.iloc[0]
        o = [x for x in ev.LAYOUTS.values() if x != r][0]
        t = np.arange(g.minute_of_day.min() - 1, g.minute_of_day.max() + 2)
        tp = np.rint(ev.prayer_warp(rel[r].day, rel[o].day, t)).astype(int)
        good = bool(np.isfinite(rel[o].values[tp, ev.UI[u]]).all())
        tot, ok, okh = tot + 1, ok + good, okh + good * len(g)
    say(f"  gaps {tot}, covered {ok}; holes covered {okh} of {len(m)}")


def x1():
    say("\n== X1: day level of the anchor level (exp L, lambda = 1) and of H6, over the true day sum ==")
    O = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    for nm in ("HJ", "HT"):
        X = O[nm].copy()
        X["base"] = X.recording.str.replace(r"[@#].*$", "", regex=True)
        X = X[np.isfinite(X.L)].assign(anc=lambda d: np.exp(d.L))
        g = X.groupby(["layout", "base", "unit"]).agg(y=("y", "sum"), H6=("H6", "sum"), anc=("anc", "sum"))
        say((g.H6 / g.y).round(3).rename("H6/true").to_frame().join((g.anc / g.y).round(3).rename("anchor/true")).to_string())


def x2(B):
    say("\n== X2: D's deviation from the other-week big-camera climatology (log) per block ==")
    D = B[np.isfinite(B.D)]

    def dev(day):
        out = {}
        for _, x in D[D.day == day].iterrows():
            o = D[(D.wk != x.wk) & (D.bi == x.bi)]
            if x.bi <= 2:
                o = o[o.fri == x.fri]
            es = [np.log(x.D / x[c]) - np.log(o.D / o[c]).dropna().mean() for c in "ACEFH"
                  if np.isfinite(x[c]) and np.log(o.D / o[c]).notna().any()]
            if es:
                out[x.bi] = np.mean(es)
        return pd.Series(out)
    T = pd.DataFrame({d: dev(d) for d in ("2026-09-11", "2026-09-12", "2026-09-18")})
    say(T.round(3).to_string())
    m = T.iloc[:, :2].dropna()
    say(f"  corr Sep 11 vs Sep 12: {m.corr().iloc[0, 1]:.2f} (n={len(m)}). Caveat: for blocks 3-8 and 11 the other-week "
        f"climatology of week 1 is Sep 18 alone, so both days share the same comparison (mechanical correlation).")


if __name__ == "__main__":
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    B = blocks_truth()
    f1(P)
    f2(P)
    f3(B)
    f5(B)
    f6()
    x1()
    x2(B)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
