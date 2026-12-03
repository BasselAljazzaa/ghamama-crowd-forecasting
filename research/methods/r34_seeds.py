"""
Round 34, audit item 6: variance and capacity of v2's forward models.
  seedK   V2Algorithm(K) for K = 1..4 (forward predictions); ENS = mean of seeds 0..4 (seed 0 = the cached v2)
  hp1     v2 with the forecast and hidden-future LightGBM at num_leaves 31, min_data_in_leaf 30, 800 / 500 rounds
Benches T (forecast folds), TL, J.   python methods/r34_seeds.py run | table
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
from baselines import V2Algorithm  # noqa: E402
from methods import r34_geom as G  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r34", "seeds")
assert os.path.abspath(OUT).startswith(ev.ROOT)


class HP1(V2Algorithm):
    def fit(self, train):
        models = self.v1["models"]
        orig = models.Stack.fit

        def new_fit(s):
            F = s.b["F"]; s.fF = models.feats(F)
            s.mF = models.fit(F[s.fF], np.log(F.y / F.base), F.base.clip(2), 800, params=dict(num_leaves=31, min_data_in_leaf=30))
            H = s.b["HF"]; s.fH = models.feats(H); pa = s.hbase(H)
            s.mH = models.fit(H[s.fH], np.log(H.y) - pa, np.exp(pa).clip(2), 500, params=dict(num_leaves=31, min_data_in_leaf=20))
            s.mD = {}; s.fD = {}
            for u, D_ in s.b["HD"].items():
                s.fD[u] = [c for c in models.feats(D_) if c != "u"]; pa = s.hbase(D_)
                s.mD[u] = models.fit(D_[s.fD[u]], np.log(D_.y) - pa, np.exp(pa).clip(1), s.r["HD"], params=dict(min_data_in_leaf=30))
            M = s.b["MS"]; s.fM = models.feats(M); s.mM = models.fit(M[s.fM], np.log(M.y / M.base), M.base.clip(2), s.r["MS"])
        models.Stack.fit = new_fit
        try:
            return super().fit(train)
        finally:
            models.Stack.fit = orig


def job(args):
    bench, i, mode = args
    path = os.path.join(OUT, f"{bench}_{i}_{mode}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    f = dict(G.folds(bench))[i]
    a = (HP1(0) if mode == "hp1" else V2Algorithm(int(mode[4:]))).fit(f.train)
    out = []
    for t in f.targets:
        h = t.holes[t.holes.kind.isin(ev.FORWARD_KINDS) & t.holes.unit.isin(ev.SCORED_UNITS)].reset_index(drop=True)
        if not len(h):
            continue
        h = h.copy()
        h["pred"] = ev.predict_target(a, ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings))
        out.append(h[["id", "kind", "unit", "now_minute_of_day", "pred"]].assign(bench=bench, recording=t.view.name))
    pd.concat(out, ignore_index=True).to_pickle(path)
    return path, time.time() - t0


def run(workers=8):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(b, i, m) for m in ("hp1", "seed1", "seed2", "seed3", "seed4") for b in ("T", "TL", "J") for i, _ in G.folds(b)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def table():
    B = G.base_table()
    modes = [m for m in ("hp1", "seed1", "seed2", "seed3", "seed4") if glob.glob(os.path.join(OUT, f"*_{m}.pkl"))]
    for mode in modes:
        P = pd.concat([pd.read_pickle(p) for p in glob.glob(os.path.join(OUT, f"*_{mode}.pkl"))], ignore_index=True)
        B = B.merge(P[["id", "bench", "pred"]].rename(columns={"pred": mode}), on=["id", "bench"], how="left")
    seeds = [m for m in modes if m.startswith("seed")]
    if seeds:
        B["ENS"] = B[["v2"] + seeds].mean(axis=1, skipna=False)
    cols = [c for c in ("hp1", "ENS") if c in B]
    L = ["# Round 34 audit 6: v2 capacity (hp1) and a 5-seed ensemble (ENS). Change of the kind ratio vs v2 [90% by cycles]"]
    rng = np.random.default_rng(34)
    for (b, day, kind), g in B.groupby(["bench", "day", "kind"]):
        g = g.dropna(subset=["v2"] + cols).reset_index(drop=True)
        if not len(g):
            continue
        k = g.recording.str[:13] + "|" + g.id.str[-4:].str[:2]
        E = k.unique(); idx = {e: np.flatnonzero(k.values == e) for e in E}
        s = f"{b:2s} {day} {kind:13s} n {len(g):5d} v2 {G.ratio(g, 'v2'):.3f}"
        for c in cols:
            bs = [G.ratio(q, c) - G.ratio(q, "v2") for q in (g.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])] for _ in range(400))]
            s += f" | {c} {G.ratio(g, c) - G.ratio(g, 'v2'):+.3f} [{np.quantile(bs, .05):+.3f},{np.quantile(bs, .95):+.3f}]"
        L.append(s)
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round34_seeds.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
