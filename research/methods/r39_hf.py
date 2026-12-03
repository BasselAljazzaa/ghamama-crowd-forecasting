"""
Round 39, task 5: hidden-future from the flow, and the hidden-kind check.
HF: pred = v2_HF * exp(g[unit group, hb] * S_d) on rows whose target minute is in the after phase; S_d = the A/E/F crowd move
  (methods/r39_flow.py), d = 4 for D (D follows A by 4.2 +- 0.8 min after the prayers), d = 5 for B / G (B 5.4 +- 0.3).
  g fitted on J's hidden-future rows (D: Saturday layouts on Sep 5 / 12; B, G: Friday layouts on Sep 4 / 11), grid 0..3;
  J leave-one-day-out / leave-one-week-out; T / TL / TW (fit on all J). TW / TL / T Friday = D hidden all day (test-week truth
  for HF-D), Saturday = B / G hidden (truth for HF-B/G). Baseline v2; on TL also AFR (Friday B/G production) and pick 2's
  growth hedge is not replicated (it scales v2 per cycle; reported as v2).
Hidden kind: for D (and B, G) on every day where it is observed, copy of the best partner (v2's own source rule:
  the quantile-grid L1 scale on the OTHER days) vs the same copy with the partner shifted by the phase delay
  (after phase: d minutes, else 0): MAE ratio shifted / unshifted per day, on 3-min smoothed partner.
    python methods/r39_hf.py -> reports/figures/round39_hf.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_flow as FL  # noqa: E402
from methods import r39_model as MD  # noqa: E402
from methods.r39_fingerprints import day_values, recordings  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
GRP = {"cam_D": "D", "cam_B": "BG", "cam_G": "BG"}
DEL = {"D": 4, "BG": 5}


def prep(M):
    M = M[M.kind == "hidden-future"].copy()
    M = M[M.unit.isin(list(GRP))]
    M["grp"] = M.unit.map(GRP)
    M["hb"] = M.h.map(MD.HB)
    Smat = M[[f"S{k}" for k in FL.DS]].values
    d = M.grp.map(DEL).astype(int).values
    M["S"] = np.nan_to_num(Smat[np.arange(len(M)), d - 1])
    M["day"] = M.day.astype(str)
    M["cyc"] = M.view.astype(str) + "@" + M.now.astype(str)
    return M.reset_index(drop=True)


def fit(M):
    g = {}
    for key, q in M[M.phase == "after"].groupby(["grp", "hb"]):
        v, s, y = q.v2.values, q.S.values, q.y.values
        e = [np.abs(v * np.exp(x * s) - y).sum() for x in MD.GRID]
        g[key] = float(MD.GRID[int(np.argmin(e))])
    return g


def apply(M, g):
    gg = np.array([g.get(k, 0.0) for k in zip(M.grp, M.hb)])
    gg = np.where(M.phase.values == "after", gg, 0.0)
    return M.v2.values * np.exp(gg * M.S.values)


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    say("# Round 39, task 5: hidden-future from the flow (methods/r39_hf.py). delta = new - v2 ratio (per day, HF rows of "
        "the camera group); negative = better")
    B = {b: prep(FL.load(b)) for b in ("J", "T", "TL", "TW")}
    J = B["J"]
    for grp in ("D", "BG"):
        Jg = J[J.grp == grp].copy()
        say(f"\n## {grp} (d = {DEL[grp]})  J rows {len(Jg)} days {sorted(Jg.day.unique())}")
        Jg["lodo"] = np.nan
        for d in sorted(Jg.day.unique()):
            te = Jg.day == d
            Jg.loc[te, "lodo"] = apply(Jg[te], fit(Jg[~te]))
        t = MD.table_by(Jg, "day", "lodo")
        say("  J LODO  " + " | ".join(f"{k[5:]} {a:.3f}->{b:.3f} ({c:+.4f})" for k, a, b, c in zip(t.key, t.v2, t.new, t.delta)))
        wk = {"W1": ("2026-09-04", "2026-09-05"), "W2": ("2026-09-11", "2026-09-12")}
        Jg["lowo"] = np.nan
        parts = []
        for w, days in wk.items():
            te = Jg.day.isin(days)
            if not te.any() or not (~te).any():
                continue
            Jg.loc[te, "lowo"] = apply(Jg[te], fit(Jg[~te]))
            r = Jg[te]
            parts.append(f"{w} {MD.ratio(r, 'v2'):.3f}->{MD.ratio(r, 'lowo'):.3f} ({MD.ratio(r, 'lowo') - MD.ratio(r, 'v2'):+.4f})")
        say("  J LOWO  " + " | ".join(parts))
        g = fit(Jg)
        say(f"  gains (all J): {g}")
        for b in ("T", "TL", "TW"):
            q = B[b][B[b].grp == grp].copy()
            if not len(q):
                continue
            q["pred"] = apply(q, g)
            t = MD.table_by(q, "day")
            cells = []
            for k, a, bb, c in zip(t.key, t.v2, t.new, t.delta):
                lo, hi, pw = MD.resample(q[q.day == k])
                n, sh = MD.cycle_share(q[q.day == k])
                cells.append(f"{k[5:]} {a:.3f}->{bb:.3f} ({c:+.4f}; 80% [{lo:+.4f}, {hi:+.4f}]; P(worse) {pw:.2f}; "
                             f"cycles changed {n}, improved {sh:.0%})")
            say(f"  {b:3s}     " + " | ".join(cells))
            ph = []
            for (dd, p), r in q.groupby(["day", "phase"]):
                den = (r.ref_score - r.y).abs().sum()
                ph.append(f"{dd[5:]} {p} {((r.pred - r.y).abs().sum() - (r.v2 - r.y).abs().sum()) / den:+.4f}")
            say(f"          phase deltas: " + " ".join(ph))
            byh = q.assign(dE=(q.pred - q.y).abs() - (q.v2 - q.y).abs()).groupby(["day", "hb"]).dE.sum()
            den = q.groupby("day").apply(lambda r: (r.ref_score - r.y).abs().sum())
            say("          by horizon bucket: " + " ".join(f"{a[5:]}/{h} {v / den[a]:+.4f}" for (a, h), v in byh.items()))
    if "afr" in pd.read_pickle(os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl")).columns:
        TLt = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl"))
        q = TLt[(TLt.kind == "hidden-future") & TLt.unit.isin(["cam_B", "cam_G"])]
        say(f"\n  TL Sat B/G HF: v2 {MD.ratio(q.rename(columns={'v2': 'v2'}), 'v2'):.3f} vs AFR (Friday production) "
            f"{MD.ratio(q, 'afr'):.3f}")
    hidden_check(say)
    open(os.path.join(FIG, "round39_hf.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def hidden_check(say):
    say("\n## Hidden kind: copy of the best partner, level-scaled (k fitted on the OTHER days, quantile-grid L1 as v2), "
        "unshifted vs shifted by the after-phase delay")
    recs, full, released = recordings()
    D = day_values(recs)
    wd = {r.day: r.weekday for r in recs}
    days = sorted(D)
    for tgt, dly in (("cam_D", 4), ("cam_B", 5), ("cam_G", 5)):
        for part in ("cam_A", "cam_E", "cam_F", "cam_B" if tgt != "cam_B" else "cam_D"):
            row = []
            for d in days:
                y = D[d][:, ev.UI[tgt]]
                if np.isfinite(y).sum() < 60:
                    continue
                # k on the other days
                num, den = [], []
                for o in days:
                    if o == d:
                        continue
                    yo, po = D[o][:, ev.UI[tgt]], D[o][:, ev.UI[part]]
                    m = np.isfinite(yo) & np.isfinite(po) & (po > 0)
                    num.append(yo[m]), den.append(po[m])
                yo, po = np.concatenate(num), np.concatenate(den)
                if len(yo) < 60:
                    continue
                ks = np.quantile(yo / po, np.linspace(.02, .98, 97))
                k = ks[int(np.argmin([np.abs(yo - kk * po).mean() for kk in ks]))]
                p = pd.Series(D[d][:, ev.UI[part]]).rolling(3, center=True, min_periods=1).mean().values
                t = np.arange(1440)
                ph = np.array([FL.phase_of(d, wd[d], x) == "after" for x in t])
                src = np.where(ph, np.clip(t - dly, 0, 1439), t)
                c0, c1 = k * p, k * p[src]
                m = np.isfinite(y) & np.isfinite(c0) & np.isfinite(c1)
                ma = m & ph
                if m.sum() < 30:
                    continue
                e0, e1 = np.abs(c0[m] - y[m]).mean(), np.abs(c1[m] - y[m]).mean()
                a0 = np.abs(c0[ma] - y[ma]).mean() if ma.sum() else np.nan
                a1 = np.abs(c1[ma] - y[ma]).mean() if ma.sum() else np.nan
                row.append(f"{d[5:]} all {e1 / e0:.3f} after {a1 / a0 if ma.sum() else np.nan:.3f} (n {m.sum()}/{ma.sum()})")
            if row:
                say(f"  {tgt[-1]} <- {part[-1]} shifted {dly} after prayers, MAE shifted/unshifted: " + " | ".join(row))


if __name__ == "__main__":
    main()
