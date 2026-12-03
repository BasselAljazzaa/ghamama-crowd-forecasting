"""
Round 29, S1: the round 28 imam file's missing T reading (test-week Saturday forecast folds, `now` 0-10 min into
its block) and intervals by resampling cycles on TL, J and T. Reuses methods/r28_imam.job unchanged, with a T bench
added (folds testweek:20260919_1100#F+0..2); output cache/r29/imamT/T_<i>.pkl, table reports/figures/round29_s1.txt.
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r28_imam as I  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r29", "imamT")
assert os.path.abspath(OUT).startswith(ev.ROOT)
_orig = I.bench_folds


def bench_folds(bench):
    if bench == "T":
        return [(i, f) for i, f in enumerate(ev.build_testweek_folds()) if "#F+" in f.name and f.targets[0].layout == "Sat"]
    return _orig(bench)


def job(args):
    I.bench_folds = bench_folds
    I.OUT = OUT
    return I.job(args)


def run():
    os.makedirs(OUT, exist_ok=True)
    jobs = [("T", i) for i, _ in bench_folds("T")]
    with ProcessPoolExecutor(max_workers=3) as ex:
        for p, s, info in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def boot(q, col, base, key, n=4000, seed=29):
    rng = np.random.default_rng(seed)
    E = q[key].unique()
    idx = {e: np.flatnonzero(q[key].values == e) for e in E}
    x = ratio(q, col) - ratio(q, base)
    bs = []
    for _ in range(n):
        s = q.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])]
        bs.append(ratio(s, col) - ratio(s, base))
    return x, np.quantile(bs, .05), np.quantile(bs, .95), float(np.mean(np.array(bs) < 0))


def table():
    T = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "T_*.pkl")))], ignore_index=True)
    R = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(I.OUT, "TL_*.pkl")) + glob.glob(os.path.join(I.OUT, "J_*.pkl")))],
                  ignore_index=True)
    M = pd.concat([T, R], ignore_index=True)
    M = M[(M.kind == "forecast") & (M.ref_score > 0)]
    lines = ["# Round 29 S1: the round 28 imam timing (aw = predict-time clock shift inside exit windows) on Saturday forecast.",
             "# Change of the forecast ratio vs v2 (negative = better); 90% interval and P(better) by resampling CYCLES "
             "(event = day | `now` cycle; replicas = jitters / m positions / T replicas pooled inside the event)"]
    for (bn, day), q in M.groupby(["bench", "day"]):
        q = q.reset_index(drop=True)
        q["ek"] = q.day + "|" + q.cycle.astype(int).astype(str)
        info = q.attrs if False else None
        x, lo, hi, pb = boot(q, "aw", "v2", "ek")
        xa, loa, hia, pba = boot(q, "a", "v2", "ek")
        per = q.groupby("ek").apply(lambda g: ratio(g, "aw") - ratio(g, "v2"))
        lines.append(f"\n## {bn} {day}: n {len(q)}, cycles {q.ek.nunique()}, v2 {ratio(q, 'v2'):.3f}, exit-window rows {q.exitwin.mean():.0%}")
        lines.append(f"   aw {x:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(better) {pb:.2f};   a (whole day) {xa:+.3f} [{loa:+.3f}, {hia:+.3f}]")
        lines.append("   per cycle (aw - v2, cycles with exit-window rows): " +
                     "  ".join(f"{k.split('|')[1]} {v:+.3f}" for k, v in per.items() if q[q.ek == k].exitwin.any()))
        if bn == "T":
            sh = pd.read_pickle(sorted(glob.glob(os.path.join(OUT, "T_*.pkl")))[0]).attrs.get("info", {})
            lines.append(f"   shifts used: { {k: {p: round(v, 2) for p, v in d['shift_a'].items()} for k, d in sh.items()} }")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(ev.ROOT, "reports", "figures", "round29_s1.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "table":
        table()
