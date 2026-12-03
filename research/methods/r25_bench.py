"""
Round 25: weekday-specific block levels for the small hidden cameras on the benches (reports/round_25_designs.md).

Every candidate changes only the LEVEL of each released block of the hidden camera: our minute values (LV = H6 with
LV-CL, the method of the safe pick) are multiplied by one factor per block, then rescaled so that the camera's sums
inside and outside the Jumu'ah window (Dhuhr -90 .. +90) are ours. Blocks a candidate cannot reach keep factor 1.

Block-level sources (prayer-aligned: each block's minutes moved to the source day by ev.prayer_warp):
  OWN      the hidden camera's own level on the source days        (elasticity 0)
  SHARE    its share of A+F+H on the source days x today's A+F+H    (elasticity 1; my reading)
  E05      geometric mean of OWN and SHARE                          (elasticity 0.5, the measured value)
Combination over source days: each source's offset to the most complete source = median over common blocks of the log
ratio (proportional; "A-" variants: median of the difference, additive), then the median over sources.
Source sets: WD = same weekday only; ALL = every allowed source (the weekday pooled, as LV-CL after Dhuhr + 80).
Also from round 17: LVWD = LV-CL with same-weekday ratios only. "/2" = half the log move (as LV-CL's lambda 0.5).

Benches: T@09-19 (B, G hidden on a Saturday, test week), T@09-18 (D hidden on a Friday, test week), J@09-11, J@09-04
(B, G hidden on earlier Fridays), J@09-12, J@09-05 (D on earlier Saturdays). Tables: cache/r17_hidden__{T,J}.pkl.
Sources a bench hole may read: methods/r10_level.hidden_sources (the fold's training days and other released views).
Section 0 re-runs round 23's bench re-check (methods/r23_bench.py parts A and G); section 6 looks at the real Friday.
Output: reports/figures/round25_bench.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import compose as CP  # noqa: E402

ev = C.ev
UI = ev.UI
OUT = os.path.join(ev.ROOT, "reports", "figures", "round25_bench.txt")
ANCH = ("cam_A", "cam_F", "cam_H")
MIN_N = 5
BAR = 0.04
rng = np.random.default_rng(25)


def is_fri(wd):
    return str(wd).startswith("Fri")


def block_vals(view_day, S, minutes, u):
    """(level of u, level of A+F+H) on source S at the prayer-aligned image of `minutes`"""
    tp = np.clip(np.rint(ev.prayer_warp(view_day, S.day, np.asarray(minutes, float))).astype(int), 0, 1439)
    x = S.values[tp, UI[u]]
    a = sum(S.values[tp, UI[c]] for c in ANCH)
    ok = np.isfinite(x) & np.isfinite(a)
    if ok.sum() < MIN_N or x[ok].mean() <= 0:
        return np.nan, np.nan
    return float(x[ok].mean()), float(a[ok].mean())


def combine(M, additive=False):
    """M: sources x blocks (NaN = not covered). Offsets to the most complete source by the median over common
    blocks (log ratio, or difference if additive), then the median over sources per block."""
    if M.shape[0] == 0:
        return np.full(M.shape[1], np.nan)
    ref = int(np.argmax(np.isfinite(M).sum(1)))
    out = []
    for i in range(M.shape[0]):
        ok = np.isfinite(M[i]) & np.isfinite(M[ref])
        if ok.sum() < 2 and i != ref:
            continue
        if additive:
            out.append(M[i] - (np.median(M[i, ok] - M[ref, ok]) if i != ref else 0.0))
        else:
            out.append(M[i] / (np.exp(np.median(np.log(M[i, ok] / M[ref, ok]))) if i != ref else 1.0))
    with np.errstate(all="ignore"):
        return np.nanmedian(np.vstack(out), axis=0) if out else np.full(M.shape[1], np.nan)


def candidates(view, g, sources):
    """block levels for one (target view, hidden camera) group g (rows sorted by minute, column blk)"""
    u = g.unit.iloc[0]
    blks = sorted(g.blk.unique())
    mins = [g.minute_of_day.values[g.blk.values == b].astype(int) for b in blks]
    with np.errstate(all="ignore"):
        aT = np.array([np.nanmean(sum(view.values[m, UI[c]] for c in ANCH)) for m in mins])
    ours = np.array([g.LV.values[g.blk.values == b].mean() for b in blks])
    out = {}
    for sset in ("WD", "ALL"):
        src = [S for S in sources if (sset == "ALL" or is_fri(S.weekday) == is_fri(view.weekday)) and np.isfinite(S.values[:, UI[u]]).any()]
        L = np.array([[block_vals(view.day, S, m, u)[0] for m in mins] for S in src]).reshape(len(src), len(blks))
        A = np.array([[block_vals(view.day, S, m, u)[1] for m in mins] for S in src]).reshape(len(src), len(blks))
        own = combine(L)
        share = combine(L / A) * aT
        share_add = combine(L / A, additive=True) * aT
        own_add = combine(L, additive=True)
        for nm, lev in (("OWN", own), ("SHARE", share), ("A-SHARE", share_add), ("A-OWN", own_add),
                        ("E05", np.sqrt(own * share))):
            out[f"{nm}-{sset}"] = lev
        out[f"n_src-{sset}"] = len(src)
    return blks, ours, out


def apply_levels(g, blks, ours, lev, lam=1.0):
    """our minute values x block factor (lev / ours)^lam, then the two window sums restored"""
    with np.errstate(all="ignore"):
        f = np.where(np.isfinite(lev) & (lev > 0), (np.clip(np.nan_to_num(lev, nan=1.0), 1e-3, None) / ours) ** lam, 1.0)
    p = g.LV.values.astype(float).copy()
    for b, k in zip(blks, f):
        p[g.blk.values == b] *= k
    inwd = CP._r19_in_wd(g.day.iloc[0], g.minute_of_day.values.astype(int))
    return CP._r19_two_window(p, g.LV.values.astype(float), inwd)


def views_and_sources():
    vs = {}
    for f in ev.build_testweek_folds():
        for t in f.targets:
            vs[t.view.name] = (t.view, LV.hidden_sources(f, t))
    for f in ev.build_folds("both_weeks_jit"):
        for t in f.targets:
            vs[t.view.name] = (t.view, LV.hidden_sources(f, t))
    return vs


def build():
    parts = []
    for nm in ("T", "J"):
        d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{nm}.pkl"))
        d["bench"] = nm
        parts.append(d)
    H = pd.concat(parts, ignore_index=True)
    VS = views_and_sources()
    out, blevels = [], []
    for (rec, u), g in H.groupby(["recording", "unit"], sort=False):
        g = g.sort_values("minute_of_day").copy()
        view, src = VS[rec]
        blks, ours, cand = candidates(view, g, src)
        for k, lev in cand.items():
            if k.startswith("n_src"):
                continue
            g[k] = apply_levels(g, blks, ours, lev)
            if k in ("E05-WD", "SHARE-WD", "OWN-WD", "E05-ALL"):
                g[k + "/2"] = apply_levels(g, blks, ours, lev, lam=0.5)
        # LVWD: the round 17 same-weekday anchor climatology, as a block level (sums kept)
        lw = np.array([g.LVWD.values[g.blk.values == b].mean() for b in blks])
        g["LVWD"] = apply_levels(g, blks, ours, lw)
        g["LVWD/2"] = apply_levels(g, blks, ours, lw, lam=0.5)
        truth = np.array([g.y.values[g.blk.values == b].mean() for b in blks])
        for k in ("E05-WD", "E05-ALL", "SHARE-WD", "SHARE-ALL", "OWN-WD", "OWN-ALL"):
            blevels.append(pd.DataFrame(dict(bench=g.bench.iloc[0], day=g.day.iloc[0], rec=rec, unit=u, blk=blks,
                                             m0=[int(g.minute_of_day.values[g.blk.values == b].min()) for b in blks],
                                             cand=k, lev=cand[k], ours=ours, y=truth, n_wd=cand["n_src-WD"], n_all=cand["n_src-ALL"])))
        out.append(g)
    H = pd.concat(out, ignore_index=True)
    H["evk"] = H.recording.str.replace(r"[#@].*$", "", regex=True) + "|" + H.blk.astype(str)
    return H, pd.concat(blevels, ignore_index=True)


def delta(g, c, n=3000):
    den = np.abs(g.y - g.ref_score).sum()
    dd = (np.abs(g.y - g[c]) - np.abs(g.y - g.LV)).values / den
    s = pd.Series(dd).groupby(g.evk.values).sum().values
    bs = np.array([s[rng.integers(0, len(s), len(s))].sum() for _ in range(n)])
    return dd.sum(), np.percentile(bs, 5), np.percentile(bs, 95)


CELLS = [("T", "2026-09-19", ("cam_B", "cam_G")), ("T", "2026-09-18", ("cam_D",)), ("J", "2026-09-11", ("cam_B", "cam_G")),
         ("J", "2026-09-04", ("cam_B", "cam_G")), ("J", "2026-09-12", ("cam_D",)), ("J", "2026-09-05", ("cam_D",))]


def real_friday(say):
    """the weekday effect on the real Friday 18 (no truth): pooled against same-weekday block levels of B and G, for
    LV-CL (round 17 table: LV against LVWD) and for E05; day level removed"""
    full, rel, holes = ev.load_data()
    R = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r17_hidden__R.pkl"))
    say("\n## 6. The real test days (no truth): how far the pooled weekday moves the hidden camera, per block (log ratio, day level removed)")
    for rec, other, u in ((C.FRI, C.SAT, "cam_B"), (C.FRI, C.SAT, "cam_G"), (C.SAT, C.FRI, "cam_D")):
        view = rel[rec]
        src = list(full.values()) + [rel[other]]
        P = ev.prayer_times(view.day)
        g = R[(R.recording == rec) & (R.unit == u)].sort_values("minute_of_day").copy()
        blks, ours, cand = candidates(view, g, src)
        lv = np.array([g.LV.values[g.blk.values == b].mean() for b in blks])
        lw = np.array([g.LVWD.values[g.blk.values == b].mean() for b in blks])
        m0 = np.array([int(g.minute_of_day.values[g.blk.values == b].min()) for b in blks])
        a = np.log(lv / lw)
        a = a - np.median(a)
        e = np.log(cand["E05-ALL"] / cand["E05-WD"])
        e = e - np.nanmedian(e)
        say(f"   {u[-1]} ({view.day[5:]}): block start   " + " ".join(f"{x // 60:02d}:{x % 60:02d}" for x in m0))
        say("      LV-CL / LVWD       " + " ".join(f"{x:+.2f}" for x in a))
        say("      E05 ALL / WD       " + " ".join(f"{x:+.2f}" if np.isfinite(x) else "   . " for x in e))
        late = m0 >= P["maghrib"] - 60
        say(f"      from Maghrib - 60 on: LV-CL sits {np.mean(a[late]):+.3f} above the same-weekday level, E05 pooled {np.nanmean(e[late]):+.3f}"
            f" (same-weekday sources: {cand['n_src-WD']} recordings; in the evening: {'Sep 11 only' if rec == C.FRI else 'Sep 12 and the Sep 5 evening recording'})")


def main():
    lines = []
    say = C.say_to(lines)
    from methods import r23_bench as R23
    say("# Round 25 bench re-check (round 23 parts A and G, cached tables, unchanged)")
    R23.section_a(say)
    R23.section_g(say, R23.hidden_table())
    say("")
    H, BL = build()
    H.to_pickle(os.path.join(ev.ROOT, "tmp", "r25", "bench_rows.pkl"))
    say("# Round 25: weekday-specific block levels for the small hidden cameras (methods/r25_bench.py)")
    say("## 1. Block-level error of each source of levels, day level removed (median |log error| per block; the day level")
    say("##    is set by the board-backed factors in the real file, so only the pattern across blocks matters here)")
    say(f"   {'cell':10s} {'camera':6s} {'blocks':>6s} {'ours':>6s} " + " ".join(f"{k:>10s}" for k in ("OWN-WD", "SHARE-WD", "E05-WD", "OWN-ALL", "SHARE-ALL", "E05-ALL"))
        + "   sources WD / ALL")
    for bn, day, units in CELLS:
        for u in units:
            q = BL[(BL.bench == bn) & (BL.day == day) & (BL.unit == u)]
            if not len(q):
                continue
            o = q[q.cand == "E05-WD"]
            eo = np.log(o.ours / o.y)
            eo = eo - eo.groupby(o.rec).transform("median")
            cells = []
            for k in ("OWN-WD", "SHARE-WD", "E05-WD", "OWN-ALL", "SHARE-ALL", "E05-ALL"):
                z = q[q.cand == k]
                e = np.log(z.lev / z.y)
                e = e - e.groupby(z.rec).transform("median")
                cells.append(f"{np.nanmedian(np.abs(e)):10.3f}" if np.isfinite(e).any() else f"{'-':>10s}")
            say(f"   {bn}@{day[5:]:5s} {u[-1]:6s} {o.blk.nunique():6d} {np.median(np.abs(eo)):6.3f} " + " ".join(cells)
                + f"   {int(o.n_wd.median())} / {int(o.n_all.median())}")
    say("\n## 2. Change of the hidden ratio vs ours (negative = better), 90% interval over released blocks")
    cands = [("LVWD (round 17: same-weekday anchor ratios), full", "LVWD"), ("LVWD, half", "LVWD/2"),
             ("OWN-WD (own same-weekday profile), full", "OWN-WD"), ("OWN-WD, half", "OWN-WD/2"),
             ("SHARE-WD (share of A+F+H, same weekday), full", "SHARE-WD"), ("SHARE-WD, half", "SHARE-WD/2"),
             ("A-SHARE-WD (the same, additive offsets)", "A-SHARE-WD"), ("A-OWN-WD (own profile, additive offsets)", "A-OWN-WD"),
             ("E05-WD (elasticity 0.5, same weekday), full", "E05-WD"), ("E05-WD, half  <- main candidate", "E05-WD/2"),
             ("E05-ALL (weekdays pooled), full", "E05-ALL"), ("E05-ALL, half", "E05-ALL/2"),
             ("SHARE-ALL (weekdays pooled)", "SHARE-ALL"), ("OWN-ALL (weekdays pooled)", "OWN-ALL")]
    res = {}
    for lab, c in cands:
        cells = []
        for bn, day, units in CELLS:
            d = H[(H.bench == bn) & (H.day == day) & H.unit.isin(units)]
            t = delta(d, c)
            res[(c, bn, day)] = t
            cells.append(f"{bn}@{day[5:]} {t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]")
        say(f"   {lab:48s} " + "  ".join(cells))
    say("\n## 3. The rule for the main candidate and the closest others (test-week cells: T@09-19 for B/G, T@09-18 for D)")
    for c in ("E05-WD/2", "E05-WD", "OWN-WD/2", "SHARE-WD", "LVWD/2"):
        a, b = res[(c, "T", "2026-09-19")][0], res[(c, "T", "2026-09-18")][0]
        ok = a <= -BAR and b <= 0
        say(f"   {c:10s} T@09-19 (B/G) {a:+.3f}, T@09-18 (D) {b:+.3f} -> {'PASS' if ok else 'fail'} (needs <= -0.040 on B/G and the same direction on D)")
    say("\n## 4. Per camera, the main candidate and its pooled twin")
    for bn, day, units in CELLS:
        for u in units:
            d = H[(H.bench == bn) & (H.day == day) & (H.unit == u)]
            r0 = np.abs(d.y - d.LV).sum() / np.abs(d.y - d.ref_score).sum()
            say(f"   {bn}@{day[5:]} {u[-1]}: ours {r0:.3f}; " + "; ".join(
                f"{c} {np.abs(d.y - d[c]).sum() / np.abs(d.y - d.ref_score).sum() - r0:+.3f}" for c in ("E05-WD/2", "E05-ALL/2", "OWN-WD/2", "SHARE-WD/2")))
    say("\n## 5. Weekday bias: the pooled level against the same-weekday level, per block (E05, log ratio ALL / WD, day level removed)")
    for bn, day, units in CELLS:
        for u in units:
            a = BL[(BL.bench == bn) & (BL.day == day) & (BL.unit == u) & (BL.cand == "E05-ALL")]
            w = BL[(BL.bench == bn) & (BL.day == day) & (BL.unit == u) & (BL.cand == "E05-WD")]
            if not len(a):
                continue
            with np.errstate(all="ignore"):
                r = np.log(a.lev.values / w.lev.values)
                r = r - np.nanmedian(r)
            dh = ev.prayer_times(day)["dhuhr"]
            mid = a.m0.values < dh + 80
            late = a.m0.values >= ev.prayer_times(day)["maghrib"] - 60
            f = lambda z: f"{np.nanmean(z):+.3f}" if np.isfinite(z).any() else "  -   "  # noqa: E731
            say(f"   {bn}@{day[5:]} {u[-1]}: midday blocks {f(r[mid])}, from Maghrib - 60 on {f(r[late])}, other blocks {f(r[~mid & ~late])}")
    real_friday(say)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
