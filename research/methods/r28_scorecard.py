"""
Round 28, task A: scorecard of the board-tested FORWARD changes on the TL bench (methods/r28_tl.py), next to bench T
(round 22 scorecard and round 23 table) and the board. Change of the kind ratio (negative = better); 90% interval from
resampling released blocks (all `now` positions m of one block move together). Board cells: Friday forecast for forecast
changes, Friday B/G hidden-future for HF changes; their TL mirrors: TL Fri 18 forecast, TL Sat 19 B/G hidden-future
(B/G masked all day, as on the real Friday). The other TL cell of each kind is shown for information.
Also: the same with every horizon weighted equally (the real holes have horizons 1..15 equally; TL has more short ones).
Output: reports/figures/round28_tl_scorecard.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r28_tl as TL  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round28_tl_scorecard.txt")
FLOOR = 0.04
SC = ev.SCORED_UNITS


def ratio(g, c, w=None):
    w = np.ones(len(g)) if w is None else w
    return float((w * (g[c] - g.y).abs()).sum() / (w * (g.ref_score - g.y).abs()).sum())


def cell(d, lay, kind, units=None):
    q = d[(d.layout == lay) & (d.kind == kind) & d.unit.isin(units or SC) & (d.ref_score > 0)].copy()
    q["blk"] = q.layout + q.cycle.astype(str)
    q["hw"] = 1.0 / q.groupby("horizon").horizon.transform("size")
    return q.reset_index(drop=True)


def change(q, new, base, n=2000, seed=28, weighted=False):
    rng = np.random.default_rng(seed)
    B = q.blk.unique()
    idx = {b: np.flatnonzero(q.blk.values == b) for b in B}
    w = q.hw.values if weighted else None
    d0 = ratio(q, new, w) - ratio(q, base, w)
    bs = []
    for _ in range(n):
        ii = np.concatenate([idx[b] for b in rng.choice(B, len(B))])
        s = q.iloc[ii]
        ws = s.hw.values if weighted else None
        bs.append(ratio(s, new, ws) - ratio(s, base, ws))
    return d0, np.quantile(bs, 0.05), np.quantile(bs, 0.95)


# (label, kind, new column, base column, board change, T change, board verdict note)
CHANGES = [
    ("v1 -> v2 (forecast)", "forecast", "v2", "v1", -0.276, -0.042, ""),
    ("v2 -> prayer curve", "forecast", "pc", "v2", +0.480, +0.106, ""),
    ("v2 -> COMB", "forecast", "comb", "r12_v2", +0.016, -0.008, ""),
    ("v2 -> C2 partner move", "hidden-future", "c2", "v2", +0.056, +0.075, ""),
    ("v2 -> AFR", "hidden-future", "afr", "v2", -0.060, -0.049, ""),
    ("AFR -> 0.75 AFR + 0.25 fresh (round 20)", "hidden-future", "mix20", "afr", +0.016, -0.034, ""),
    ("AFR -> AFR x 0.92 (P3)", "hidden-future", "p92", "afr", +0.020, -0.075, ""),
    ("AFR -> 0.8 AFR + 0.2 reference (round 19)", "hidden-future", "ref19", "afr", +0.056, -0.021,
     "board +0.056 is hidden + HF together"),
]
MIRROR = {"forecast": "Fri", "hidden-future": "Sat"}


def main():
    d = pd.read_pickle(TL.TABLE)
    d["mix20"] = 0.75 * d.afr + 0.25 * d.fresh
    d["p92"] = 0.92 * d.afr
    d["ref19"] = 0.8 * d.afr + 0.2 * d.reference
    lines = []
    say = lines.append
    say("# Round 28: board-tested forward changes on TL (real `now` geometry) vs T vs the board")
    say("# change of the kind ratio, negative = better; [90% interval over released blocks]; hw = horizons weighted equally")
    say("# board cell mirror: forecast -> TL Fri 18 forecast; hidden-future (Friday B/G) -> TL Sat 19 B/G hidden-future")
    say("\n## Base ratios on TL")
    for lay in ("Fri", "Sat"):
        for kind in ("forecast", "hidden-future"):
            q = cell(d, lay, kind)
            cols = [c for c in ("v1", "v2", "r12_v2", "pc", "comb", "fresh", "c2", "afr") if c in q and np.isfinite(q[c]).all()]
            say(f"   TL {lay} {kind:13s} n {len(q):4d} blocks {q.blk.nunique():2d} | " + "  ".join(f"{c} {ratio(q, c):.3f}" for c in cols))
    say("\n## Scorecard")
    rows = []
    for lab, kind, new, base, board, tval, note in CHANGES:
        lay = MIRROR[kind]
        q = cell(d, lay, kind)
        ok = np.isfinite(q[new]) & np.isfinite(q[base])
        q = q[ok].reset_index(drop=True)
        c, lo, hi = change(q, new, base)
        cw, low, hiw = change(q, new, base, weighted=True)
        lay2 = "Sat" if lay == "Fri" else "Fri"
        q2 = cell(d, lay2, kind)
        q2 = q2[np.isfinite(q2[new]) & np.isfinite(q2[base])].reset_index(drop=True)
        c2_, lo2, hi2 = change(q2, new, base) if len(q2) else (np.nan, np.nan, np.nan)
        rows.append(dict(change=lab, kind=kind, board=board, T=tval, TL=c, lo=lo, hi=hi, TLw=cw, note=note, other=c2_))
        say(f"   {lab:44s} board {board:+.3f} | T {tval:+.3f} | TL {lay} {c:+.3f} [{lo:+.3f},{hi:+.3f}] hw {cw:+.3f} [{low:+.3f},{hiw:+.3f}]"
            f" | other TL cell ({lay2}) {c2_:+.3f} [{lo2:+.3f},{hi2:+.3f}]" + (f"  ({note})" if note else ""))
    R = pd.DataFrame(rows)

    def call(x):
        return "adopt" if x <= -FLOOR else ("reject" if x >= FLOOR else "no reading")

    def board_says(b):
        return "gain" if b <= -0.012 else ("loss" if b >= 0.012 else "flat")

    def right(cl, bs):
        if cl == "adopt":
            return "OK" if bs == "gain" else "WRONG ADOPTION"
        if cl == "reject":
            return "OK" if bs != "gain" else "WRONG REJECTION"
        return "OK" if bs != "gain" else "MISSED GAIN"

    say("\n## Rule (adopt if <= -0.04 on the mirror cell, reject if >= +0.04), per bench")
    say(f"   {'change':44s} {'board':>12s} | {'T':>7s} {'call':10s} {'':15s} | {'TL':>7s} {'call':10s} {'':15s} | sign agrees: T / TL")
    score = {"T": [0, 0, 0], "TL": [0, 0, 0]}   # right decisions, sign agreements, clear sign agreements
    for r in R.itertuples():
        bs = board_says(r.board)
        out = f"   {r.change:44s} {r.board:+.3f} ({bs:4s}) |"
        sg = []
        for b, x in (("T", r.T), ("TL", r.TL)):
            cl = call(x)
            ok = right(cl, bs)
            score[b][0] += ok == "OK"
            agree = np.sign(x) == np.sign(r.board)
            score[b][1] += bool(agree)
            sg.append("yes" if agree else "NO")
            out += f" {x:+.3f} {cl:10s} {ok:15s} |"
        say(out + " " + " / ".join(sg))
    n = len(R)
    say(f"   decisions right: T {score['T'][0]} of {n}, TL {score['TL'][0]} of {n}; sign agrees with the board: T {score['T'][1]} of {n}, "
        f"TL {score['TL'][1]} of {n}")
    big = R[R.board.abs() >= 0.012]
    say("   correlation with the board over the 8 changes (Pearson / Spearman): "
        f"T {np.corrcoef(R['T'], R.board)[0, 1]:+.2f} / {R['T'].rank().corr(R.board.rank()):+.2f}, "
        f"TL {np.corrcoef(R.TL, R.board)[0, 1]:+.2f} / {R.TL.rank().corr(R.board.rank()):+.2f}")
    say("   HF changes only (the cases where T misled the board): "
        + ", ".join(f"{r.change.split('->')[1].strip()[:28]}: board {r.board:+.3f}, T {r.T:+.3f}, TL {r.TL:+.3f}" for r in R[R.kind == "hidden-future"].itertuples()))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    pd.to_pickle(R, os.path.join(ev.CACHE_DIR, "r28", "tl_scorecard.pkl"))


if __name__ == "__main__":
    main()
