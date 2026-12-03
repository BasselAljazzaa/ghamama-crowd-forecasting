"""
Round 16 evaluation (reports/round_16_designs.md). Reads cache/r16_bench__{testweek,both_weeks_jit,real}.pkl
(methods/r16_bench.py) and round 14's missing benches (cache/r14_ideas.pkl: CDH and group on J / T, same hole ids).

  check    the recomputed H6 + LV-CL / v2 equal the cached bench values of earlier rounds
  A        task A: deltas used, rule TA per kind (designs 1.4), the Sep 19 Isha rows of T
  B        task B: dissection, oracles, floor (2.1, 2.2, 2.4); ideas B1-B3 (+B4 if registered) under TB-Sat / TB-Fri
Output: reports/figures/round16_eval.txt, cache/r16_eval.pkl. Bench tables only (evaluation), plus the real-test
deltas for the record.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import hidden as H  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round16_eval.txt")
PKL = os.path.join(ev.CACHE_DIR, "r16_eval.pkl")
DES = {"J": "both_weeks_jit", "T": "testweek"}


def load(name):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r16_bench__{name}.pkl"))


def benches():
    B = {k: load(d)["df"] for k, d in DES.items()}
    for k, d in B.items():
        d["bench"] = k
    return B


# ------------------------------------------------------------------------------------------------ helpers
def sel(d, kind, lay):
    return d[(d.kind == kind) & (d.layout == lay) & d.unit.isin(ev.SCORED_UNITS) & np.isfinite(d.y)].reset_index(drop=True)


def pr(q, a, b):
    return S.paired(q, a, b)


def phase_of(day, t):
    m, p = H.adhan_position(day, t)
    names = np.array(H.PRAYER_NAMES + ("none",))
    pn = names[np.where(p >= 0, p, len(names) - 1)]
    ph = pd.cut(m, [-61, -10, 15, 40, 70, 91], labels=["pre", "adhan..+15", "exit +15..40", "decay +40..70", "late"])
    return pn, np.asarray(ph.astype(str))


def add_phase(d):
    pn, ph = [], []
    for day, g in d.groupby("day"):
        a, b = phase_of(day, g.minute_of_day.values)
        pn.append(pd.Series(a, index=g.index))
        ph.append(pd.Series(b, index=g.index))
    d["prayer"] = pd.concat(pn).reindex(d.index).values
    d["phase"] = pd.concat(ph).reindex(d.index).values
    return d


# ------------------------------------------------------------------------------------------------ check
def check(B, say):
    say("## Check: recomputed parts vs earlier rounds' bench caches (same hole ids)")
    H10 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    for b, key in (("J", "HJ"), ("T", "HT")):
        old = H10[key].set_index("id")
        new = B[b][B[b].kind == "hidden"].set_index("id")
        com = new.index.intersection(old.index)
        for c_new, c_old in (("H6", "H6"), ("LV", "LV-CL")):
            for lay in ("Fri", "Sat"):
                ii = com[new.loc[com, "layout"] == lay]
                if len(ii):
                    d = (new.loc[ii, c_new] - old.loc[ii, c_old]).abs()
                    say(f"  {key} {lay} {c_new}: n {len(ii)}, max |diff| {d.max():.4f}, mean {d.mean():.5f}")
    M14 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    for b in ("J", "T"):
        if b in M14 and "v2" in M14[b]:
            old = M14[b].set_index("id")
            new = B[b][B[b].kind == "missing"].set_index("id")
            com = new.index.intersection(old.index)
            d = (new.loc[com, "v2"] - old.loc[com, "v2"]).abs()
            say(f"  missing {b}: common ids {len(com)} of {len(new)}, v2 max |diff| {d.max():.4f}")


# ------------------------------------------------------------------------------------------------ task A
def missing_cdh(B):
    """CDH (and its realigned version) on the missing rows, from round 14's group + CDH columns."""
    M14 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    out = {}
    for b in ("J", "T"):
        d = B[b][(B[b].kind == "missing")].copy()
        old = M14[b].set_index("id")
        d = d[d.id.isin(old.index)].copy()
        cdh = old.CDH.reindex(d.id).values
        v2o = old.v2.reindex(d.id).values
        # CDH = 0.5 v2 + 0.5 group, or v2 alone (C/D/H rule): weight of v2 inside CDH
        grp = old.group.reindex(d.id).values if "group" in old else np.full(len(d), np.nan)
        w = np.where(np.abs(cdh - v2o) < 1e-6, 1.0, 0.5)
        d["CDH"] = cdh
        d["CDH_s"] = cdh + w * (d.v2_s.values - d.v2.values)
        d["grp"] = grp
        out[b] = d
    return out


TA_BENCH = {  # kind -> (Saturday-type benches, Friday-type benches): (bench, layout)
    "hidden": ([("J", "Sat"), ("T", "Fri")], [("J", "Fri"), ("T", "Sat")]),
    "forecast": ([("J", "Sat"), ("T", "Sat")], [("J", "Fri"), ("T", "Fri")]),
    "missing": ([("J", "Sat"), ("T", "Sat")], [("J", "Fri"), ("T", "Fri")]),
    "hidden-future": ([("J", "Sat"), ("T", "Fri")], [("J", "Fri"), ("T", "Sat")]),
}
TA_COLS = {"hidden": ("LV_s", "LV"), "forecast": ("v2_s", "v2"), "missing": ("CDH_s", "CDH"),
           "hidden-future": ("v2_s", "v2")}


def task_a(B, MB, say):
    say("\n## Task A. Deltas used (minutes; observed leader delay - prior), benches and real test")
    for name in ("testweek", "both_weeks_jit", "real"):
        if not os.path.exists(os.path.join(ev.CACHE_DIR, f"r16_bench__{name}.pkl")):
            continue
        dg = load(name)["diag"]
        full = dg[dg.upto.isna()]
        q = full.groupby(["day", "prayer"]).agg(n=("delta", "size"), used=("used", "sum"), delta=("delta", "mean"),
                                                dmin=("delta", "min"), dmax=("delta", "max")).round(1)
        say(f"\n{name}, whole view (hidden, missing):\n{q.to_string()}")
        fw = dg[dg.upto.notna()]
        if len(fw):
            q = fw.groupby(["day", "prayer"]).agg(n=("delta", "size"), used=("used", "sum"),
                                                  delta_used=("delta", lambda x: np.nan)).drop(columns="delta_used")
            q["mean_used"] = fw[fw.used].groupby(["day", "prayer"]).delta.mean().round(1)
            say(f"{name}, at `now` (forecast, hidden-future): cycles fitted / used\n{q.to_string()}")
    res = {}
    say("\n## Task A. Rule TA: realigned vs current, ratio (diff ± std, P(better))")
    for kind, (satb, frib) in TA_BENCH.items():
        a, b = TA_COLS[kind]
        say(f"\n{kind}: {a} vs {b}")
        rows, pools, sens = {}, {}, {}
        for side, lst in (("Sat", satb), ("Fri", frib)):
            parts = []
            for bn, lay in lst:
                d = MB[bn] if kind == "missing" else B[bn]
                q = sel(d, kind, lay)
                if kind == "missing":
                    q = q[np.isfinite(q[a]) & np.isfinite(q[b])].reset_index(drop=True)
                p = pr(q, a, b)
                nch = int(((q[a] - q[b]).abs() > 1e-6).sum())
                rows[(side, bn, lay)] = p
                say(f"  {side}-type {bn}-{lay}: {S.fmt(p)}  rows changed {nch} of {len(q)}  harm {S.harm(p)}")
                if bn == "J":     # amendment 5.1.2: sensitivity without the Sep 5 evening recording
                    q2 = q[~q.recording.str.startswith("20260905_1900")].reset_index(drop=True)
                    sens[(side, bn, lay)] = pr(q2, a, b)
                    say(f"      (without 20260905_1900: {S.fmt(sens[(side, bn, lay)])})")
                parts.append(q.assign(recording=bn + "|" + q.recording))
            pool = pd.concat(parts, ignore_index=True)
            pools[side] = pr(pool, a, b)
        any_harm = any(S.harm(p) for p in rows.values())          # designs 1.4 condition 2: every bench of the kind
        for side, lst in (("Sat", satb), ("Fri", frib)):
            pp = pools[side]
            c1 = all(rows[(side, bn, lay)][1] <= 0 for bn, lay in lst) and pp[3] >= 0.80
            ok = c1 and not any_harm
            say(f"  {side}-type pool: {S.fmt(pp)}; condition 1 {'met' if c1 else 'not met'}, condition 2 (no clear harm on "
                f"any bench of the kind) {'met' if not any_harm else 'NOT met'} -> rule TA {side}: {'ACCEPTED' if ok else 'rejected'}")
            res[(kind, side)] = dict(ok=ok, c1=c1, harm=any_harm, rows=rows, pool=pp, sens=sens)
    # the Sep 19 Isha block on T (the direct check) and isha-window rows of every bench
    say("\n## Task A. Isha-window rows (adhan -30..+75) only, and T's Sep 19 Isha rows")
    for kind in ("hidden", "forecast", "missing", "hidden-future"):
        a, b = TA_COLS[kind]
        for bn in ("J", "T"):
            d = MB[bn] if kind == "missing" else B[bn]
            for lay in ("Fri", "Sat"):
                q = sel(d, kind, lay)
                if kind == "missing":
                    q = q[np.isfinite(q[a])]
                isha = np.array([ev.prayer_times(x)["isha"] for x in q.day])
                q = q[(q.minute_of_day - isha >= -30) & (q.minute_of_day - isha <= 75)].reset_index(drop=True)
                if len(q) < 10:
                    continue
                say(f"  {kind:13s} {bn}-{lay} Isha window: {S.fmt(pr(q, a, b))}  n {len(q)}  "
                    f"days {sorted(q.day.unique())}")
    return res


# ------------------------------------------------------------------------------------------------ task B
def block_key(d):
    return d.recording + "|" + d.unit + "|" + d.blk.astype(int).astype(str)


def dissect(q, col, say, label):
    q = q[(q.y > 0) & (q[col] > 0)].copy()
    q["e"] = np.log(q[col] / q.y)
    du = q.recording + "|" + q.unit
    bk = block_key(q)
    dlev = np.log(q.groupby(du)[col].transform("sum") / q.groupby(du).y.transform("sum"))
    blev = np.log(q.groupby(bk)[col].transform("sum") / q.groupby(bk).y.transform("sum"))
    q["d_day"], q["d_blk"], q["d_min"] = dlev, blev - dlev, q.e - blev
    w = q.y / q.y.sum()
    rms = {c: float(np.sqrt(np.sum(w * q[c] ** 2))) for c in ("e", "d_day", "d_blk", "d_min")}
    say(f"  {label}: level-weighted RMS log error total {rms['e']:.3f} = day {rms['d_day']:.3f}, "
        f"block {rms['d_blk']:.3f}, minute {rms['d_min']:.3f}")
    return rms


def oracles(q, col):
    q = q.copy()
    du = q.recording + "|" + q.unit
    bk = block_key(q)
    out = {"base": q[col].values}
    out["O-day"] = (q[col] * q.groupby(du).y.transform("sum") / q.groupby(du)[col].transform("sum")).values
    out["O-block"] = (q[col] * q.groupby(bk).y.transform("sum") / q.groupby(bk)[col].transform("sum")).values
    out["O-shape"] = (q.groupby(bk)[col].transform("mean") * q.y / q.groupby(bk).y.transform("mean")).values
    # O-time: best shift of the ratio path to the reference source within each block
    ot = q[col].values.copy()
    for k, g in q.groupby(bk):
        g = g.sort_values("minute_of_day")
        ref = np.clip(g.reference.values.astype(float), 0.5, None)
        r = g[col].values / ref
        best, bp = np.inf, g[col].values
        for s in range(-8, 9):
            idx = np.clip(np.arange(len(g)) - s, 0, len(g) - 1)
            p = r[idx] * ref
            e = np.abs(p - g.y.values).sum()
            if e < best:
                best, bp = e, p
        ot[q.index.get_indexer(g.index)] = bp
    out["O-time"] = ot
    ys2 = q.groupby(bk, group_keys=False).apply(
        lambda g: g.sort_values("minute_of_day").y.rolling(5, center=True, min_periods=1).mean()).reindex(q.index)
    out["O-shape-s2"] = (q.groupby(bk)[col].transform("mean") * ys2 / ys2.groupby(bk).transform("mean")).values
    for k in (1, 2, 3):
        out[f"floor±{k}"] = q.groupby(bk, group_keys=False).apply(
            lambda g: g.sort_values("minute_of_day").y.rolling(2 * k + 1, center=True, min_periods=1).mean()
        ).reindex(q.index).values
    return out


def ratio_of(q, p):
    return float(np.abs(q.y - p).sum() / np.abs(q.y - q.ref_score).sum())


def recentre(q, p, base):
    du = (q.recording + "|" + q.unit).values
    s = pd.Series(p, index=q.index)
    f = pd.Series(base, index=q.index).groupby(du).transform("sum") / s.groupby(du).transform("sum")
    return (s * f).values


def b1_pred(q):
    """designs B1: p' = p * exp(0.5 * (f_c - log p_c)) in blocks with f; block sums kept."""
    p = q.LV.values.astype(float)
    out = p.copy()
    bk = block_key(q).values
    f = q.b1_f.values
    for k in np.unique(bk):
        i = np.flatnonzero((bk == k) & np.isfinite(f))
        if len(i) < 3:
            continue
        lp = np.log(np.clip(p[i], 0.1, None))
        new = p[i] * np.exp(0.5 * ((f[i] - f[i].mean()) - (lp - lp.mean())))
        out[i] = new * p[i].sum() / new.sum()
    return out


def block_table(B):
    """One row per (bench, layout, recording, unit, blk): lh6, L, Lsw, ly (log mean truth)."""
    rows = []
    for bn, d in B.items():
        q = d[(d.kind == "hidden") & np.isfinite(d.y) & (d.blk >= 0)]
        g = q.groupby(["layout", "recording", "unit", "blk"])
        t = g.agg(lh6=("lh6", "first"), L=("L", "first"), Lsw=("Lsw", "first"), my=("y", "mean"), n=("y", "size"))
        t["ly"] = np.log(t.my)
        t["bench"] = bn
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


def blue(E: np.ndarray) -> np.ndarray:
    Sg = np.cov(E.T)
    w = np.linalg.solve(Sg, np.ones(len(Sg)))
    return w / w.sum()


def b3_pred(d_rows, BT, bench_name, lay, guard=False):
    """designs B3: block level = BLUE combination of (lh6, L[, Lsw]) with covariance from the OTHER benches.
    guard (amendment 5.2, B3r): the same-week estimator only where |Lsw - L| <= the largest |Lsw - L| of the blocks
    the covariance came from."""
    tag = (bench_name, lay)
    other = BT[~((BT.bench == tag[0]) & (BT.layout == tag[1]))]
    o2 = other.dropna(subset=["L"])
    w2 = blue(np.column_stack([o2.lh6 - o2.ly, o2.L - o2.ly]))
    o3 = other.dropna(subset=["L", "Lsw"])
    w3 = blue(np.column_stack([o3.lh6 - o3.ly, o3.L - o3.ly, o3.Lsw - o3.ly])) if len(o3) > 10 else None
    q = d_rows
    lh, L, Ls = q.lh6.values, q.L.values, q.Lsw.values
    Lp = np.where(np.isfinite(L), w2[0] * lh + w2[1] * L, lh)
    if w3 is not None:
        m3 = np.isfinite(L) & np.isfinite(Ls)
        if guard:
            m3 &= np.abs(Ls - L) <= float(np.max(np.abs(o3.Lsw - o3.L)))
        Lp = np.where(m3, w3[0] * lh + w3[1] * L + w3[2] * Ls, Lp)
    p = q.H6.values * np.exp(Lp - lh)
    return recentre(q, p, q.H6.values), w2, w3


def task_b(B, say):
    for d in B.values():
        add_phase(d)
    BT = block_table(B)
    hb = {("HJ", "Sat"): ("J", "Sat"), ("HT-D18", "Fri"): ("T", "Fri"), ("HJ", "Fri"): ("J", "Fri"),
          ("HT-BG19", "Sat"): ("T", "Sat")}
    res = {}
    say("\n## Task B. Dissection of the base (H6 + LV-CL) hidden error")
    for (nm, lay), (bn, l2) in hb.items():
        name = f"{nm}-{lay}"
        q = sel(B[bn], "hidden", l2)
        say(f"\n{name} ({', '.join(sorted(q.unit.unique()))}): ratio {ratio_of(q, q.LV):.3f} (H6 {ratio_of(q, q.H6):.3f}), "
            f"rows {len(q)}, level pred/truth {q.LV.sum() / q.y.sum():.3f}")
        res[(name, "rms")] = dissect(q, "LV", say, "split")
        # by prayer x phase: share of absolute error and ratio
        q["ae"], q["re"] = np.abs(q.y - q.LV), np.abs(q.y - q.ref_score)
        t = q.groupby(["prayer", "phase"]).agg(n=("ae", "size"), err_share=("ae", "sum"), ratio=("ae", "sum"),
                                              ref=("re", "sum"), bias=("LV", "sum"), y=("y", "sum"))
        t["ratio"] = t.ratio / t.ref
        t["err_share"] = t.err_share / q.ae.sum()
        t["bias"] = t.bias / t.y
        say(t.drop(columns=["ref", "y"]).round(3).to_string())
        # oracles
        O = oracles(q, "LV")
        say("  what if we knew: " + ", ".join(f"{k} {ratio_of(q, v):.3f}" for k, v in O.items()))
        res[(name, "oracle")] = {k: ratio_of(q, v) for k, v in O.items()}
    # ideas
    say("\n## Task B. Ideas vs the base (LV), paired")
    say("B3 weights are printed with each bench (leave-one-bench-out covariance).")
    for (nm, lay), (bn, l2) in hb.items():
        name = f"{nm}-{lay}"
        q = sel(B[bn], "hidden", l2)
        q["B1"] = b1_pred(q)
        q["B2"] = q.LV_lag
        q["B3"], w2, w3 = b3_pred(q, BT, bn, l2)
        q["B3r"] = b3_pred(q, BT, bn, l2, guard=True)[0]
        say(f"\n{name}-{lay}: B3 weights (H6, anchors) {np.round(w2, 3)}; with same-week {None if w3 is None else np.round(w3, 3)}")
        for c in ("B1", "B2", "B3", "B3r"):
            nch = int(((q[c] - q.LV).abs() > 1e-6).sum())
            p = pr(q, c, "LV")
            res[(name, c)] = p
            say(f"  {c}: {S.fmt(p)}  rows changed {nch} of {len(q)}  harm {S.harm(p)}")
        q["d3"] = np.isfinite(q.Lsw) & np.isfinite(q.L)
        for c in ("B1", "B3", "B3r"):
            for (day, d3), g in q.groupby(["day", "d3"]):
                g = g.reset_index(drop=True)
                if len(g) >= 20 and ((g[c] - g.LV).abs() > 1e-6).any():
                    say(f"     {c} breakdown {day} {'same-week blocks' if d3 else 'other blocks'}: {S.fmt(pr(g, c, 'LV'))} n {len(g)}")
        if nm == "HJ":
            q12 = q[q.day == ("2026-09-12" if lay == "Sat" else "2026-09-11")].reset_index(drop=True)
            p = pr(q12, "B1", "LV")
            res[(name, "B1-day")] = p
            say(f"  B1 on its own bench day ({q12.day.iloc[0] if len(q12) else '-'}): {S.fmt(p)}")
    return res, BT


def verdicts(res, vfri, say):
    say("\n## Task B. Verdicts (TB-Sat: HJ-Sat diff <= -0.008, P >= 0.80 (B1: P >= 0.90 on its own day); HT-D18 diff"
        " <= +0.002; no clear harm.  TB-Fri: HJ-Fri and HT-BG19 both better, pool P >= 0.80, pool diff <= -0.008, no harm)")
    out = {}
    for c in ("B1", "B2", "B3", "B3r"):
        js, ts = res[("HJ-Sat", c)], res[("HT-D18-Fri", c)]
        if c == "B1":
            jd = res[("HJ-Sat", "B1-day")]
            sat = jd[1] <= -0.008 and jd[3] >= 0.90 and not S.harm(jd) and not S.harm(js)
        else:
            sat = js[1] <= -0.008 and js[3] >= 0.80 and ts[1] <= 0.002 and not S.harm(js) and not S.harm(ts)
        jf, tf = res[("HJ-Fri", c)], res[("HT-BG19-Sat", c)]
        pp = vfri[c][0]
        if c == "B1":
            jd = res[("HJ-Fri", "B1-day")]
            fri = jd[1] <= -0.008 and jd[3] >= 0.80 and not S.harm(jd)
        else:
            fri = jf[1] < 0 and tf[1] < 0 and pp[3] >= 0.80 and pp[1] <= -0.008 and not S.harm(jf) and not S.harm(tf)
        out[(c, "Sat")], out[(c, "Fri")] = sat, fri
        say(f"  {c}: Saturday D {'ACCEPTED' if sat else 'rejected'}; Friday B/G {'ACCEPTED' if fri else 'rejected'}")
    return out


def main():
    lines = []
    say = C.say_to(lines)
    B = benches()
    check(B, say)
    MB = missing_cdh(B)
    ra = task_a(B, MB, say)
    rb, BT = task_b(B, say)
    # Friday pooled verdicts need both HJ-Fri and HT-BG19 rows: recompute on the pool
    say("\n## Task B. Friday B/G pool (HJ-Fri + HT-BG19)")
    vfri = {}
    for c in ("B1", "B2", "B3", "B3r"):
        parts = []
        for bn, lay in (("J", "Fri"), ("T", "Sat")):
            q = sel(B[bn], "hidden", lay)
            q["B1"] = b1_pred(q)
            q["B2"] = q.LV_lag
            q["B3"] = b3_pred(q, BT, bn, lay)[0]
            q["B3r"] = b3_pred(q, BT, bn, lay, guard=True)[0]
            parts.append(q.assign(recording=bn + "|" + q.recording))
        pool = pd.concat(parts, ignore_index=True)
        pp = pr(pool, c, "LV")
        say(f"  {c}: pool {S.fmt(pp)}")
        vfri[c] = (pp, None)
    vs = verdicts(rb, vfri, say)
    pd.to_pickle(dict(ra=ra, rb=rb, vs=vs, vfri=vfri, BT=BT), PKL)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
