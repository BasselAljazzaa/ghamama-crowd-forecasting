"""
Round 33, idea A: sample weights of v2's FORECAST model by camera size (everything else in v2 unchanged).
v2 now: target log(y / base), L1, weight base.clip(2) (base = the camera's 5-minute mean at `now`).
  w1  weight = 1 + exp(pa_t), pa_t = v2's own all-days profile (log median) of the camera at the target's
      prayer-aligned minute (smooth, from training days, no noise at `now`); NaN -> base
  w2  target (y - base) / S_c with weight S_c, prediction base + S_c x model (L1 on that = absolute error in people);
      S_c = the camera's 90th percentile over the forecast training examples
Benches: T forecast folds (testweek #F+), TL (methods/r28_tl folds), J (both_weeks_jit); base v2 from the cached tables
(r20 tabs for T/J, cache/r28/tl_table.pkl for TL; deterministic, checked on one fold).
    python methods/r33_weights.py run | table   -> cache/r33/w/*.pkl, reports/figures/round33_weights.txt
"""
from __future__ import annotations

import glob
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from baselines import V2Algorithm  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r33", "w")
assert os.path.abspath(OUT).startswith(ev.ROOT)


def make_algo(mode, seed=0):
    a = V2Algorithm(seed)
    models = a.v1["models"]
    orig_fit = models.Stack.fit

    def new_fit(s):
        orig_fit(s)                                   # every model as v2 (forecast refitted below)
        F = s.b["F"]
        if mode == "w1":
            w = np.where(np.isfinite(F.pa_t), 1 + np.exp(F.pa_t), F.base.clip(2))
            s.mF = models.fit(F[s.fF], np.log(F.y / F.base), w, s.r["F"])
        elif mode == "w2":
            S = F.groupby("u").y.quantile(0.9).clip(lower=2)
            s.S = S.to_dict()
            Su = F.u.map(S).values
            s.mF = models.fit(F[s.fF], (F.y - F.base) / Su, Su, s.r["F"])

    orig_pred = models.Stack.predict

    def new_pred(s, m, h):
        out = orig_pred(s, m, h)
        if mode != "w2":
            return out
        f = out[out.kind == "forecast"]
        if len(f):
            prof = s.prof
            items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in f.groupby(["now_minute_of_day", "j"], sort=False)]
            X, b = models.forecast_X(m, items, prof)
            ord_ = pd.concat([g for _, g in f.groupby(["now_minute_of_day", "j"], sort=False)]).index
            Su = np.array([s.S.get(int(j), 2.0) for j in X.u.values])
            out.loc[ord_, "p"] = np.clip(b + Su * models.pred(s.mF, X[s.fF]), 0, None)
        return out

    class W(V2Algorithm):
        def fit(self, train):
            models.Stack.fit = new_fit
            try:
                super().fit(train)
            finally:
                models.Stack.fit = orig_fit
            self.stack.predict = types.MethodType(new_pred, self.stack)
            return self
    return W(seed)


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
    a = (V2Algorithm(0) if mode == "base" else make_algo(mode)).fit(f.train)
    out = []
    for t in f.targets:
        h = t.holes[(t.holes.kind == "forecast") & t.holes.unit.isin(ev.SCORED_UNITS)].reset_index(drop=True)
        if not len(h):
            continue
        h = h.copy()
        h["pred"] = ev.predict_target(a, ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings))
        out.append(h[["id", "unit", "now_minute_of_day", "minute_of_day", "pred"]].assign(bench=bench, recording=t.view.name))
    pd.concat(out, ignore_index=True).to_pickle(path)
    return path, time.time() - t0


def run(workers=8):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(b, i, m) for b in ("T", "TL", "J") for i, _ in folds(b) for m in ("w1", "w2")] + [("T", 3, "base")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def table():
    O = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "r20_tabs.pkl"))["forecast"].rename(columns={"ours": "v2"})
    O["recording"] = O.id.str.replace(r"_cam_[A-M]_\d{4}$", "", regex=True)
    TL = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl"))
    TL = TL[TL.kind == "forecast"].assign(bench="TL")
    cols = ["id", "bench", "day", "layout", "recording", "unit", "now_minute_of_day", "y", "ref_score", "v2"]
    B = pd.concat([O[cols], TL[cols]], ignore_index=True)
    B = B[B.unit.isin(ev.SCORED_UNITS) & B.ref_score.notna()]
    L = ["# Round 33 idea A: v2 forecast sample weights. Change of the forecast KIND ratio vs v2 [90% by `now` cycles]"]
    chk = pd.read_pickle(os.path.join(OUT, "T_3_base.pkl")).merge(B[B.bench == "T"][["id", "v2"]], on="id")
    L.append(f"# check: refit base v2 vs cached T table on fold 3: max |diff| {float((chk.pred - chk.v2).abs().max()):.2e} ({len(chk)} rows)")
    for mode in ("w1", "w2"):
        P = pd.concat([pd.read_pickle(p) for p in glob.glob(os.path.join(OUT, f"*_{mode}.pkl"))], ignore_index=True)
        B = B.merge(P[["id", "bench", "pred"]].rename(columns={"pred": mode}), on=["id", "bench"], how="left")
    rng = np.random.default_rng(33)
    for (b, day), g in B.groupby(["bench", "day"]):
        g = g.dropna(subset=["w1", "w2"]).reset_index(drop=True)
        k = g.recording.str[:13] + "|" + g.now_minute_of_day.astype(int).astype(str)
        E = k.unique(); idx = {e: np.flatnonzero(k.values == e) for e in E}
        s = f"{b:2s} {day} n {len(g):5d} v2 {ratio(g, 'v2'):.3f}"
        for c in ("w1", "w2"):
            bs = [ratio(q, c) - ratio(q, "v2") for q in (g.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])] for _ in range(500))]
            big = g[g.unit.isin(["cam_A", "cam_E", "cam_F"])]
            s += f" | {c} {ratio(g, c) - ratio(g, 'v2'):+.3f} [{np.quantile(bs, .05):+.3f},{np.quantile(bs, .95):+.3f}] (A/E/F {ratio(big, c) - ratio(big, 'v2'):+.3f})"
        L.append(s)
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ev.ROOT, "reports", "figures", "round33_weights.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
