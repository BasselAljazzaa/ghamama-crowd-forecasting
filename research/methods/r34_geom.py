"""
Round 34, audit item 1: training geometry of v2's forecast / hidden-future examples.
v2 builds examples (reference/v2/build.py) in two ways:
  full training days: random_mask -> released blocks of 20-29 min, 30 blank minutes, `now` at each block END (the real
                      test geometry: 19-28 minutes of history after a 30-minute blank);
  released views (both test days and, in a fold, the target's own masked view): `now` every 2 minutes from block start + 4,
                      horizons inside the block -> history 4 ... 28 minutes.
Variants (forecast + hidden-future examples only; hidden / missing unchanged):
  G1  examples from released views dropped;   G2  kept only with >= 15 minutes of in-block history.
    python methods/r34_geom.py stats | run | table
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

OUT = os.path.join(ev.CACHE_DIR, "r34", "geom")
assert os.path.abspath(OUT).startswith(ev.ROOT)


def history_of(b, recs, build):
    """in-block history (now - block start) of each F / HF example, NaN for full-day (random-mask) examples."""
    starts = {}
    for name, rec in recs.items():
        if rec.day in build.TRAIN_DAYS:
            continue
        bl = build.blocks(rec)
        starts[name] = bl
    out = {}
    for k in ("F", "HF"):
        X = b[k]
        hist = np.full(len(X), np.nan)
        for name, bl in starts.items():
            m = (X.rec == name).values if "rec" in X else np.zeros(len(X), bool)
            if not m.any():
                continue
            nows = X.now.values[m]
            a = np.array([max([s for s, e in bl if s <= n] or [n]) for n in nows])
            hist[m] = nows - a
        out[k] = hist
    return out


class V2G(V2Algorithm):
    MODE = "base"

    def fit(self, train):
        build = self.v1["build"]
        orig = build.build
        mode = self.MODE

        def new_build(recs, exclude, seed=0, nmask=6):
            b = orig(recs, exclude, seed=seed, nmask=nmask)
            H = history_of(b, recs, build)
            self.geom = {k: (pd.Series(H[k]).isna().mean(), np.nanpercentile(H[k], [10, 50, 90]) if np.isfinite(H[k]).any() else None,
                             len(H[k])) for k in H}
            if mode != "base":
                for k in ("F", "HF"):
                    keep = np.isnan(H[k]) if mode == "G1" else (np.isnan(H[k]) | (H[k] >= 15))
                    b[k] = b[k][keep].reset_index(drop=True)
            return b
        build.build = new_build
        try:
            super().fit(train)
        finally:
            build.build = orig
        return self


def _hist_of(rec, nows, maxgap=3):
    """consecutive released minutes up to each now (any camera finite; gaps <= maxgap bridged), causal."""
    ok = np.isfinite(rec.V).any(axis=1)
    out = {}
    for n in set(int(x) for x in nows):
        t, gap = n, 0
        while t > 0:
            if ok[t - 1]:
                gap = 0
            else:
                gap += 1
                if gap > maxgap:
                    break
            t -= 1
        out[n] = n - t - gap
    return out


class V2H(V2Algorithm):
    """G3: v2 with one extra causal feature `hist` (in-block history at `now`) for forecast and hidden-future."""

    def fit(self, train):
        lib, build, models = self.v1["lib"], self.v1["build"], self.v1["models"]
        ofx, ohx = lib.forecast_X, lib.hf_X

        def fx(rec, items, prof):
            X, b = ofx(rec, items, prof)
            if len(X):
                H = _hist_of(rec, X.now.values)
                X["hist"] = X.now.astype(int).map(H).values
            return X, b

        def hx(rec, items, prof):
            X = ohx(rec, items, prof)
            if len(X):
                H = _hist_of(rec, X.now.values)
                X["hist"] = X.now.astype(int).map(H).values
            return X
        self._patch = (fx, hx)
        saved = {m: (m.forecast_X, m.hf_X) for m in (build, models)}
        for m in (build, models):
            m.forecast_X, m.hf_X = fx, hx
        try:
            super().fit(train)
        finally:
            for m, (a, b) in saved.items():
                m.forecast_X, m.hf_X = a, b
        orig_pred = self.stack.predict
        import types

        def pred(s, m, h):
            sv = {mm: (mm.forecast_X, mm.hf_X) for mm in (build, models)}
            for mm in (build, models):
                mm.forecast_X, mm.hf_X = fx, hx
            try:
                return orig_pred(m, h)
            finally:
                for mm, (a, b) in sv.items():
                    mm.forecast_X, mm.hf_X = a, b
        self.stack.predict = types.MethodType(pred, self.stack)
        return self


def algo(mode):
    if mode == "G3":
        return V2H(0)
    return type(f"V2{mode}", (V2G,), {"MODE": mode})(0)


def stats():
    f = ev.real_fold()
    a = algo("base").fit(f.train)
    print("real fold, share of examples from full days (random masks) and in-block history of the rest (p10/p50/p90), n:")
    for k, (fullshare, pct, n) in a.geom.items():
        print(f"  {k}: from full days {fullshare:.0%}; released-view history p10/p50/p90 {pct}; n {n}")
    _, rel, holes = ev.load_data()
    h = holes[holes.kind == "forecast"]
    hist = []
    for name, g in h.groupby("recording"):
        bl = ev.released_blocks(rel[name])
        for n in g.now_minute_of_day.unique():
            s = max(int(b[0]) for b in bl if int(b[0]) <= n)
            hist.append(n - s)
    print("real test forecast cycles: in-block history at now:", sorted(int(x) for x in hist))


def folds(bench):
    if bench == "T":
        return [(i, f) for i, f in enumerate(ev.build_testweek_folds()) if "#F+" in f.name]
    if bench == "TL":
        from methods import r28_tl as TL
        return list(enumerate(TL.folds()))
    return list(enumerate(ev.build_folds("both_weeks_jit")))


def job(args):
    bench, i, mode = args
    path = os.path.join(OUT, f"{bench}_{i}_{mode}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    f = dict(folds(bench))[i]
    a = algo(mode).fit(f.train)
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


def run(workers=8, modes=("G1", "G2")):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(b, i, m) for b in ("T", "TL", "J") for i, _ in folds(b) for m in modes]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def base_table():
    O = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "r20_tabs.pkl"))
    parts = []
    for kind in ("forecast", "hidden-future"):
        q = O[kind].rename(columns={"ours": "v2"}).assign(kind=kind)
        if kind == "hidden-future":           # r20 HF 'ours' is AFR on B/G: use v2 from the TL/J tables instead where possible
            q = q.assign(v2=np.nan)
        q["recording"] = q.id.str.replace(r"_cam_[A-M]_\d{4}$", "", regex=True)
        parts.append(q[["id", "bench", "day", "layout", "recording", "unit", "kind", "y", "ref_score", "v2"]])
    TL = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl")).assign(bench="TL")
    parts.append(TL[["id", "bench", "day", "layout", "recording", "unit", "kind", "y", "ref_score", "v2"]])
    B = pd.concat(parts, ignore_index=True)
    return B[B.unit.isin(ev.SCORED_UNITS) & B.ref_score.notna()]


def table():
    B = base_table()
    for mode in [m for m in ("G1", "G2", "G3") if glob.glob(os.path.join(OUT, f"*_{m}.pkl"))]:
        P = pd.concat([pd.read_pickle(p) for p in glob.glob(os.path.join(OUT, f"*_{mode}.pkl"))], ignore_index=True)
        B = B.merge(P[["id", "bench", "pred"]].rename(columns={"pred": mode}), on=["id", "bench"], how="left")
    L = ["# Round 34 audit 1: v2 retrained without (G1) / with only long-history (G2) released-view forward examples.",
         "# Change of the kind ratio vs v2. (HF on T/J: v2 not cached here -> forecast only on T/J; TL has both kinds.)"]
    rng = np.random.default_rng(34)
    for (b, day, kind), g in B.groupby(["bench", "day", "kind"]):
        cs = [c for c in ("G1", "G2", "G3") if c in g]
        g = g.dropna(subset=["v2"] + cs).reset_index(drop=True)
        if not len(g):
            continue
        k = g.recording.str[:13] + "|" + g.id.str[-4:].str[:2]
        E = k.unique(); idx = {e: np.flatnonzero(k.values == e) for e in E}
        s = f"{b:2s} {day} {kind:13s} n {len(g):5d} v2 {ratio(g, 'v2'):.3f}"
        for c in cs:
            bs = [ratio(q, c) - ratio(q, "v2") for q in (g.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])] for _ in range(400))]
            s += f" | {c} {ratio(g, c) - ratio(g, 'v2'):+.3f} [{np.quantile(bs, .05):+.3f},{np.quantile(bs, .95):+.3f}]"
        L.append(s)
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round34_geom.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run3":
        run(4, ("G3",))
    else:
        {"stats": stats, "run": run, "table": table}[sys.argv[1]]()
