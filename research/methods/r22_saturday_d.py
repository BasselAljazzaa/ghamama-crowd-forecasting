"""
Round 22: camera D on Saturday (reports/round_22_designs.md, sections 3 and 4.1).

  A  levels of the real Saturday D rows of each file, in units of Sep 12's D at the prayer-aligned minutes
  B  week-over-week growth per camera (ratio of sums and MAE-style median), Friday and Saturday
  C  the hidden shape mix (0.65 ours + 0.35 fresh, level kept) on the three D bench days, block-resampled
  D  cost of a level error (bench curves) and the expected better-of-two D part for candidate pairs
Reads data/, the upload files, fresh/pred_fresh.csv and round 20's bench table (tmp/r20_tabs.pkl: ours / fresh per
row on J = Sep 5, Sep 12 with D hidden, T = Sep 18 with D hidden). Output: reports/figures/round22_saturday_d.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402

ev = C.ev
OUT = os.path.join(ev.ROOT, "reports", "figures", "round22_saturday_d.txt")
DAYS = ["2026-09-05", "2026-09-12", "2026-09-18"]
GRID = np.round(np.arange(0.5, 1.8, 0.005), 3)
REL = np.round(np.arange(0.60, 1.601, 0.005), 3)
rng = np.random.default_rng(22)


def warped(src, dst_day):
    m = np.arange(1440)
    ms = np.rint(ev.prayer_warp(dst_day, src.day, m)).astype(int).clip(0, 1439)
    return src.values[ms]


def smooth(v, k=2):
    return np.column_stack([pd.Series(v[:, j]).rolling(2 * k + 1, center=True, min_periods=1).mean().values
                            for j in range(v.shape[1])])


def part_a(say):
    full, rel, holes = ev.load_data()
    sub = lambda n: pd.read_csv(os.path.join(ev.ROOT, "submissions", n)).set_index("id").people  # noqa: E731
    S = {"safe": sub("sub_r14_fri_jumua.csv"), "hedge": sub("sub_r13_nocomb_hedge.csv"), "v2": sub("submission_v2.csv"),
         "fresh": pd.read_csv(os.path.join(ev.ROOT, "fresh", "pred_fresh.csv")).set_index("id").people,
         "S0 (hedge + shape mix)": sub("sub_r21_sat_h_hedge.csv")}
    W = smooth(warped(full["20260912_1100"], "2026-09-19"))
    say("## A. Real Saturday D rows: sum of the file / sum of Sep 12's D at the same prayer-aligned minutes")
    for kind in ("hidden", "hidden-future"):
        h = holes[(holes.recording == C.SAT) & (holes.unit == "cam_D") & (holes.kind == kind)]
        prev = W[h.minute_of_day.values, ev.UI["cam_D"]]
        ok = np.isfinite(prev)
        say(f"  {kind:14s} " + "  ".join(f"{k} {s.reindex(h.id).values[ok].sum() / prev[ok].sum():.3f}" for k, s in S.items()))


def part_b(say):
    full, rel, _ = ev.load_data()
    say("\n## B. Growth over the same weekday a week earlier (prayer-aligned minutes released on both days)")
    for lab, cur, prev in (("Fri Sep 18 / Sep 11", rel[C.FRI], full["20260911_1100"]),
                           ("Sat Sep 19 / Sep 12", rel[C.SAT], full["20260912_1100"])):
        Wr, Ws = warped(prev, cur.day), smooth(warped(prev, cur.day))
        cells = []
        for u in ev.SCORED_UNITS:
            j = ev.UI[u]
            ok = np.isfinite(cur.values[:, j]) & np.isfinite(Wr[:, j])
            if ok.sum() < 20:
                continue
            y, p = cur.values[ok, j], Ws[ok, j]
            k = GRID[int(np.argmin([np.abs(y - g * p).sum() for g in GRID]))]
            cells.append(f"{u[-1]} {y.sum() / Wr[ok, j].sum():.3f}/{k:.3f}")
        say(f"  {lab}: ratio of sums / MAE-best factor on last week's smoothed profile:  " + "  ".join(cells))


def tabs():
    T20 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r20_tabs.pkl"))
    H, F = T20["hidden"], T20["hidden-future"]
    return H[H.unit == "cam_D"].copy(), F[F.unit == "cam_D"].copy()


def kbest(y, p):
    return GRID[int(np.argmin([np.abs(y - g * p).sum() for g in GRID]))]


def part_c(say, H):
    say("\n## C. Saturday D hidden shape mix (0.65 ours + 0.35 fresh rescaled to our sum), per bench day")
    H["minute"] = H.id.str[-4:].str[:2].astype(int) * 60 + H.id.str[-2:].astype(int)
    for day in DAYS:
        q = H[H.day == day].sort_values("minute")
        y, o, f, ref = q.y.values, q.ours.values, q.fresh.values, q.ref_score.values
        mix = 0.65 * o + 0.35 * f * o.sum() / f.sum()
        den = np.abs(y - ref).sum()
        blk = (q.minute // 20).values                   # one event per ~20-minute stretch; copies of a block share it
        g = pd.Series((np.abs(y - mix) - np.abs(y - o)) / den).groupby(blk).sum()
        bs = [g.values[rng.integers(0, len(g), len(g))].sum() for _ in range(4000)]
        say(f"  {day} ({q.bench.iloc[0]}): ours {np.abs(y - o).sum() / den:.3f} -> mix {np.abs(y - mix).sum() / den:.3f}: {g.sum():+.3f} "
            f"[{np.percentile(bs, 5):+.3f}, {np.percentile(bs, 95):+.3f}]; stretches better {int((g < 0).sum())}/{len(g)}; "
            f"MAE-best level factor ours {kbest(y, o):.3f}, mix {kbest(y, mix):.3f}; mean |change| {np.abs(mix - o).mean() / o.mean():.1%} of the level")


def curves(q, w):
    y, ref, o, f = q.y.values, q.ref_score.values, q.ours.values, q.fresh.values
    den = np.abs(y - ref).sum()
    mix = (1 - w) * o + w * f
    k = kbest(y, o)
    cp = np.array([np.abs(y - r * k * o).sum() / den for r in REL])
    cm = np.array([np.abs(y - r * k * o.sum() / mix.sum() * mix).sum() / den for r in REL])
    return cp, cm


def part_d(say, H, F):
    hp = np.mean([curves(H[H.day == d], 0.35)[0] for d in DAYS], 0)
    hm = np.mean([curves(H[H.day == d], 0.35)[1] for d in DAYS], 0)
    fp = np.mean([curves(F[F.day == d], 0.45)[0] for d in DAYS], 0)
    say("\n## D. Cost of a level error (mean of the three D bench days; level relative to the MAE-best level)")
    say("  level     hidden ours   hidden mix   hidden-future v2")
    for r in (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20):
        i = int(np.argmin(np.abs(REL - r)))
        say(f"  {r:.2f}      {hp[i]:.3f}         {hm[i]:.3f}        {fp[i]:.3f}")
    th = np.round(np.arange(0.80, 1.4501, 0.005), 3)

    def cost(shape, Lh, Lf, g=1.0):
        a, b = np.interp(Lh / th, REL, hp), np.interp(Lh / th, REL, hm)
        return ((a if shape == "plain" else a + g * (b - a)) + np.interp(Lf / th, REL, fp)) / 4

    GH = [(1.0, 0.35), (0.5, 0.35), (0.0, 0.20), (-0.5, 0.10)]

    def evp(pair, mu, sd, Gs=GH):
        w = norm.pdf(th, mu, sd)
        w /= w.sum()
        return sum(pg * np.sum(w * np.minimum(cost(*pair[0], g), cost(*pair[1], g))) for g, pg in Gs)

    SAFE, HEDGE, S0 = ("plain", 0.964, 0.987), ("plain", 1.067, 1.058), ("mix", 1.067, 1.058)
    bel = {"N(1.03,.06)": (1.03, 0.06), "N(1.06,.07)": (1.06, 0.07), "N(1.085,.075)": (1.085, 0.075),
           "N(1.12,.08)": (1.12, 0.08), "N(0.97,.05)": (0.97, 0.05)}
    cands = {"safe + hedge (today's pair)": (SAFE, HEDGE), "safe + S0 (hedge with the shape mix)": (SAFE, S0),
             "hedge + S0": (HEDGE, S0), "safe with mix + S0": (("mix", 0.964, 0.987), S0),
             "safe + hedge level 1.10": (SAFE, ("plain", 1.10, 1.10)), "safe + hedge level 1.13": (SAFE, ("plain", 1.13, 1.13)),
             "hedge + level 1.16": (HEDGE, ("plain", 1.16, 1.16)), "safe + mix at 1.10": (SAFE, ("mix", 1.10, 1.10)),
             "safe + mix at 1.13": (SAFE, ("mix", 1.13, 1.13))}
    say("\n  Expected D part of the Saturday score, better of two picks, change vs today's pair (negative = better).")
    say("  Columns: belief about D's MAE-best level in units of Sep 12's D (mean, spread). Share of the bench's mix gain that")
    say("  is real: 35% all, 35% half, 20% none, 10% the mix hurts by half its bench gain.")
    R = pd.DataFrame({n: {b: evp(p, *v) for b, v in bel.items()} for n, p in cands.items()}).T
    say((R - R.iloc[0]).round(4).to_string())
    R0 = pd.DataFrame({n: {b: evp(p, *v, Gs=[(-0.5, 1.0)]) for b, v in bel.items()} for n, p in cands.items()}).T
    say("\n  The same if the mix surely hurts by half its bench gain:")
    say((R0 - R0.iloc[0]).round(4).to_string())
    R1 = pd.DataFrame({n: {b: evp(p, *v, Gs=[(1.0, 1.0)]) for b, v in bel.items()} for n, p in cands.items()}).T
    say("\n  The same with the bench taken at face value:")
    say((R1 - R1.iloc[0]).round(4).to_string())
    say("\n  D part of the Saturday score by D's true level (rows), mix gain taken at half:")
    t = pd.DataFrame({"safe": cost(*SAFE), "hedge": cost(*HEDGE), "S0": cost(*S0, 0.5)}, index=th)
    say(t.loc[[0.95, 1.00, 1.03, 1.06, 1.09, 1.12, 1.15, 1.20, 1.25]].round(4).to_string())


def main():
    lines = []
    say = C.say_to(lines)
    say("# Round 22: camera D on Saturday")
    part_a(say)
    part_b(say)
    H, F = tabs()
    part_c(say, H)
    part_d(say, H, F)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
