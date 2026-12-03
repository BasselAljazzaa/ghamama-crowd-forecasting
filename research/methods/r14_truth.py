"""
Round 14, task B step 1: the truth test of every missing bench (reports/round_14_designs.md, section 1.4) and the
why-diagnostics (section 1.5). Writes reports/figures/round14_truth.txt.

Benches: T and J from the round 3 caches (v2, v1, group), TX and TC from methods/r14_missbench.py.
M4 = 0.5 v2 + 0.5 group; CDH = M4 except v2 alone on C/D/H where group = the straight line.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round14_truth.txt")
METH = ["v1", "group", "v2", "M4", "CDH"]
BOARD = {"v1": 0.760, "group": 0.740, "v2": 0.656, "M4": 0.660, "CDH": 0.652}


def _cached(name):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, name)).holes


def old_bench(design: str) -> pd.DataFrame:
    v1name = "v1r2__testweek__fold_full__s0.pkl" if design == "testweek" else "v1__both_weeks_jit__fold_full__s0.pkl"
    v2 = _cached(f"v2__{design}__fold_full__s0.pkl")
    D = v2[v2.kind == "missing"].copy().rename(columns={"pred": "v2"})
    if "ref_score" not in D:
        D["ref_score"] = D["reference"]
    for n, f in (("v1", v1name), ("group", f"miss_group__{design}__fold_full__s0.pkl")):
        x = _cached(f).set_index("id").pred
        D[n] = x.reindex(D.id).values
    return derive(D)


def derive(D: pd.DataFrame) -> pd.DataFrame:
    D = D.copy()
    D["M4"] = 0.5 * D.v2 + 0.5 * D.group
    cdh = D.unit.isin(["cam_C", "cam_D", "cam_H"]) & ((D.group - D.reference).abs() < 1e-6)
    D["CDH"] = np.where(cdh, D.v2, D.M4)
    if "ref_score" not in D:
        D["ref_score"] = D["reference"]
    return D


def new_bench(name: str) -> pd.DataFrame:
    return derive(pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r14_mb_{name}.pkl")))


def add_gap_ids(D: pd.DataFrame) -> pd.DataFrame:
    """gap = run of consecutive minutes (recording, unit); cluster = gaps of one recording overlapping in time."""
    D = D.sort_values(["recording", "unit", "minute_of_day"]).copy()
    D["gap"] = ((D.groupby(["recording", "unit"]).minute_of_day.diff() != 1)).cumsum()
    g = D.groupby("gap").agg(rec=("recording", "first"), a=("minute_of_day", "min"), e=("minute_of_day", "max"))
    g = g.sort_values(["rec", "a"])
    cl, cur_rec, cur_end, k = {}, None, -10, 0
    for gid, x in g.iterrows():
        if x.rec != cur_rec or x.a - 1 > cur_end:
            k += 1
            cur_rec, cur_end = x.rec, x.e + 1
        else:
            cur_end = max(cur_end, x.e + 1)
        cl[gid] = k
    D["cluster"] = D.gap.map(cl)
    return D


def ratios(D: pd.DataFrame) -> dict:
    den = np.abs(D.y - D.ref_score).sum()
    return {m: float(np.abs(D.y - D[m]).sum() / den) for m in METH}


def test(r: dict) -> dict:
    c = {"1 v2<group<v1": r["v2"] < r["group"] < r["v1"],
         "2 group-v2 in [+0.028,+0.25]": 0.028 <= r["group"] - r["v2"] <= 0.25,
         "3 v1-v2 in [+0.035,+0.31]": 0.035 <= r["v1"] - r["v2"] <= 0.31,
         "4 M4-v2 >= -0.02": r["M4"] - r["v2"] >= -0.02,
         "5 CDH-M4 <= +0.002": r["CDH"] - r["M4"] <= 0.002}
    c["PASS"] = all(c.values())
    return c


def boot(D: pd.DataFrame, n=2000, seed=0) -> dict:
    """Resample clusters: P(board ordering v2 < group < v1), P(group - v2 >= +0.028), mean/sd of group - v2."""
    rng = np.random.default_rng(seed)
    S = D.groupby("cluster").apply(lambda g: pd.Series(
        {"den": np.abs(g.y - g.ref_score).sum(), **{m: np.abs(g.y - g[m]).sum() for m in METH}}), include_groups=False)
    A = S.values
    cols = list(S.columns)
    k = len(S)
    res = []
    for _ in range(n):
        s = A[rng.integers(0, k, k)].sum(0)
        r = {m: s[cols.index(m)] / s[0] for m in METH}
        res.append((r["v2"] < r["group"] < r["v1"], r["group"] - r["v2"] >= 0.028, r["group"] - r["v2"]))
    res = np.array(res, float)
    return {"P_order": res[:, 0].mean(), "P_gv2>=.028": res[:, 1].mean(), "g-v2 mean": res[:, 2].mean(),
            "g-v2 sd": res[:, 2].std(), "clusters": k}


def diag(D: pd.DataFrame, say):
    """Why-diagnostics: share of the top 3 clusters; v2 - group by gap class, camera, length, co-missing."""
    den = np.abs(D.y - D.ref_score)
    e = {m: np.abs(D.y - D[m]) for m in METH}
    tot = den.sum()
    top = den.groupby(D.cluster).sum().sort_values(ascending=False)
    say(f"    clusters {len(top)}; top-3 share of the reference error {top.iloc[:3].sum() / tot:.2f}")
    G = D.groupby("gap")
    line_ratio = G.y.sum() / G.reference.sum()
    cls = pd.cut(line_ratio, [0, 0.90, 0.95, 1.05, 1.10, 99], labels=["dip>10%", "dip5-10", "calm", "rise5-10", "rise>10%"])
    D = D.assign(cls=D.gap.map(cls), L=D.gap.map(G.size()), nclu=D.cluster.map(D.groupby("cluster").unit.nunique()))
    D["Lb"] = pd.cut(D.L, [0, 5, 10, 99], labels=["L1-5", "L6-10", "L11+"])
    D["co"] = np.where(D.nclu > 1, "co-missing", "alone")
    for col in ("cls", "unit", "Lb", "co"):
        cells = []
        for k, idx in D.groupby(col, observed=True).groups.items():
            d = den.loc[idx].sum()
            cells.append(f"{str(k)[-8:]}: share {d / tot:.2f} v2 {e['v2'].loc[idx].sum() / d:.2f} grp "
                         f"{e['group'].loc[idx].sum() / d:.2f} v1 {e['v1'].loc[idx].sum() / d:.2f} "
                         f"(g-v2 {(e['group'].loc[idx].sum() - e['v2'].loc[idx].sum()) / tot:+.3f})")
        say(f"    by {col}: " + " | ".join(cells))


def main(names=("T", "J", "TX", "TC")):
    lines = []
    say = say_to(lines)
    say("# Round 14: missing bench truth test (designs section 1.4). Ratios on the Friday-layout component;")
    say("# board: " + ", ".join(f"{m} {v:.3f}" for m, v in BOARD.items()))
    benches = {}
    for n in names:
        try:
            benches[n] = old_bench({"T": "testweek", "J": "both_weeks_jit"}[n]) if n in ("T", "J") else new_bench(n)
        except FileNotFoundError:
            say(f"{n}: not available")
    if "J" in benches:
        J = benches["J"]
        wk = J.day.map(ev.week_of)
        benches["J-wk0"] = J[wk == 0]
        benches["J-wk1"] = J[wk == 1]
    for n, D in benches.items():
        D = add_gap_ids(D)
        for lay in ("Fri", "Sat"):
            d = D[D.layout == lay]
            if not len(d):
                continue
            r = ratios(d)
            t = test(r)
            b = boot(d)
            say(f"\n## {n}-{lay}: " + "  ".join(f"{m} {v:.3f}" for m, v in r.items()) +
                f"   | g-v2 {r['group'] - r['v2']:+.3f}  v1-v2 {r['v1'] - r['v2']:+.3f}  M4-v2 {r['M4'] - r['v2']:+.3f}  "
                f"CDH-M4 {r['CDH'] - r['M4']:+.3f}  rows {len(d)}")
            if lay == "Fri":
                say("   test: " + "; ".join(f"{k} {'yes' if v else 'NO'}" for k, v in t.items()))
            say(f"   bootstrap over {b['clusters']} clusters: P(v2<group<v1) {b['P_order']:.2f}, "
                f"P(group-v2 >= +0.028) {b['P_gv2>=.028']:.2f}, group-v2 {b['g-v2 mean']:+.3f} ± {b['g-v2 sd']:.3f}")
            diag(d, say)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("T", "J", "TX", "TC"))
