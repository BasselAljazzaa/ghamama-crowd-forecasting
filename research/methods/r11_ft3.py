"""
Round 11, third wave (reports/round_11_designs.md, section 8).

    <tsenv>/python methods/r11_ft3.py finetune        # FT-F5 and FT-X for the five training sets
    <tsenv>/python methods/r11_ft3.py J T D real       # predictions -> cache/r11_fm3__<bench>.pkl

Columns: FT-F5 (forecast), FT-M (missing), FT-H (hidden), FT-HF5 (hidden-future).
Models (Chronos-2 fully fine-tuned, cache/r11_ft/<key>_<model>/finetuned-ckpt):
  F5  the FT-F schema (target = camera; known covariates an, ps, pt), 500 steps
  X   cross-camera: target = camera; known covariates x_A..x_H (the other scored cameras; the target's own
      slot blank) + ps, pt; 300 steps, batch 64, context 256, horizon 32
Training sets and reading rules: as methods/r11_ft.py (week-gap safe; forward holes read the view
truncated at `now` and earlier recordings only; missing / hidden read the whole released table).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r11_fm as F  # noqa: E402
from methods import r11_ft as T  # noqa: E402

MODELS = {"F5": dict(learning_rate=1e-5, num_steps=500, batch_size=32, context_length=256, prediction_length=15),
          "X": dict(learning_rate=1e-5, num_steps=300, batch_size=64, context_length=256, prediction_length=32)}
SLOTS = [f"x_{c[-1]}" for c in F.SCORED]
_P = {}


def x_cov(V, idx, target_unit, minutes_day=None, day=None, reverse=False):
    """Fixed X schema over the row indices idx of grid V."""
    cov = {}
    for c, s in zip(F.SCORED, SLOTS):
        cov[s] = np.full(len(idx), np.nan) if c == target_unit else V[idx, ev.UI[c]]
    pc = F.prayer_cov(day, idx)
    cov["ps"], cov["pt"] = (pc["p_to"], pc["p_since"]) if reverse else (pc["p_since"], pc["p_to"])
    return cov


def fit_inputs_x(recs):
    out = []
    for d in recs:
        s, e = F.span(d)
        idx = np.arange(s, e + 1)
        for c in F.SCORED:
            y = d.values[idx, ev.UI[c]]
            if np.isfinite(y).sum() < 60:
                continue
            cov = x_cov(d.values, idx, c, day=d.day)
            out.append({"target": y.astype(np.float32),
                        "past_covariates": {k: np.asarray(v, np.float32) for k, v in cov.items()},
                        "future_covariates": {k: None for k in cov}})
    return out


def finetune(arg):
    key, model = arg
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    out_dir = os.path.join(T.FT_DIR, f"{key}_{model}")
    ck = os.path.join(out_dir, "finetuned-ckpt")
    if os.path.exists(os.path.join(ck, "config.json")):
        return ck
    t0 = time.time()
    recs = T.training_recs(key)
    inputs = T.fit_inputs(recs) if model == "F5" else fit_inputs_x(recs)
    a = dict(MODELS[model])
    pl = a.pop("prediction_length")
    F.pipe().fit(inputs, prediction_length=pl, output_dir=out_dir, report_to=[], save_strategy="no",
                 logging_steps=100, seed=0, **a)
    with open(os.path.join(out_dir, "info.txt"), "w") as fh:
        fh.write(f"{key}_{model}: {len(inputs)} series, {time.time() - t0:.0f}s, {MODELS[model]}\n")
    print(f"fine-tune {key}_{model}: {len(inputs)} series, {time.time() - t0:.0f}s", flush=True)
    return ck


def pipe_of(key, model):
    k = f"{key}_{model}"
    if k not in _P:
        import torch
        from chronos import BaseChronosPipeline
        torch.set_num_threads(F.THREADS)
        _P[k] = BaseChronosPipeline.from_pretrained(os.path.join(T.FT_DIR, k, "finetuned-ckpt"),
                                                    device_map="cpu", dtype=torch.float32)
    return _P[k]


# ---------------------------------------------------------------------------------------------
def predict_missing(view, holes, key):
    V = view.values
    s0, e0 = F.span(view)
    res = pd.DataFrame(index=holes.index, columns=["FT-M"], dtype=float)
    items, meta = [], []
    for u, g in holes.groupby("unit"):
        j = ev.UI[u]
        for gap in F.runs(g.minute_of_day.values):
            a, b = int(gap[0]), int(gap[-1])
            for d in ("fwd", "bwd"):
                if d == "fwd":
                    ctx, fut, end = np.arange(s0, a), np.arange(a, min(b + 2, 1440)), b + 1
                else:
                    ctx, fut, end = np.arange(e0, b, -1), np.arange(b, max(a - 2, -1), -1), a - 1
                if len(ctx) < 5 or np.isfinite(V[ctx, j]).sum() < 5:
                    continue
                rev = d == "bwd"
                items.append({"target": V[ctx, j], "past": x_cov(V, ctx, u, day=view.day, reverse=rev),
                              "future": x_cov(V, fut, u, day=view.day, reverse=rev), "H": len(fut)})
                meta.append((u, a, b, d, fut, end))
    paths = T.run_with(pipe_of(key, "X"), items) if items else []
    acc = {}
    for (u, a, b, d, fut, end), p in zip(meta, paths):
        L = b - a + 1
        path = p[:L].copy()
        far = V[end, ev.UI[u]] if 0 <= end < 1440 else np.nan
        if len(p) > L and np.isfinite(far):
            path = path + (far - p[L]) * np.arange(1, L + 1) / (L + 1)
        acc.setdefault((u, a, b), {})[d] = pd.Series(path, index=fut[:L])
    for (u, a, b), dd in acc.items():
        t = np.arange(a, b + 1)
        wf = (b + 1 - t) / (b - a + 2)
        f = dd.get("fwd", pd.Series(dtype=float)).reindex(t).values
        bw = dd.get("bwd", pd.Series(dtype=float)).reindex(t).values
        p = bw if not np.isfinite(f).all() else f if not np.isfinite(bw).all() else wf * f + (1 - wf) * bw
        m = (holes.unit == u) & holes.minute_of_day.between(a, b)
        res.loc[m, "FT-M"] = pd.Series(np.clip(p, 0, None), index=t).reindex(holes.minute_of_day[m].astype(int)).values
    return res


def hidden_item_x(recs, view, u, s, e_fut, V_fut):
    recs = [r for r in recs if np.isfinite(r.values[:, ev.UI[u]]).sum() >= 30]
    if not recs:
        return None
    T_, C = [], {}
    for r in F.order_days(recs, view.weekday):
        rs, re_ = F.span(r)
        idx = np.arange(rs, re_ + 1)
        T_ += [r.values[idx, ev.UI[u]], np.full(F.SEP, np.nan)]
        cv = x_cov(r.values, idx, u, day=r.day)
        for k, v in cv.items():
            C.setdefault(k, []).extend([v, np.full(F.SEP, np.nan)])
    t = np.arange(s, e_fut + 1)
    return {"target": np.concatenate(T_), "past": {k: np.concatenate(v) for k, v in C.items()},
            "future": x_cov(V_fut, t, u, day=view.day), "H": len(t)}


def predict_hidden(train, view, holes, key):
    res = pd.DataFrame(index=holes.index, columns=["FT-H"], dtype=float)
    recs = F.static_recs(train, view)
    s, e = F.span(view)
    items, meta = [], []
    for u in sorted(holes.unit.unique()):
        it = hidden_item_x(recs, view, u, s, e, view.values)
        if it is not None:
            items.append(it)
            meta.append(u)
    for u, p in zip(meta, T.run_with(pipe_of(key, "X"), items) if items else []):
        m = (holes.unit == u).values
        res.loc[m, "FT-H"] = p[holes.minute_of_day[m].astype(int).values - s]
    return res


def predict_forward(train, view_full, holes, key):
    res = pd.DataFrame(index=holes.index, columns=["FT-F5", "FT-HF5"], dtype=float)
    recs_e = F.earlier_recs(train, view_full)
    for now, g in holes.groupby("now_minute_of_day"):
        now = int(now)
        view = view_full.truncated(now)
        fc, hf = g[g.kind == "forecast"], g[g.kind == "hidden-future"]
        hid = sorted(hf.unit.unique())
        need = set(fc.unit)
        for u in hid:
            need |= set(F.visible(view, ev.HIDDEN_PLACES.get(u, (u,))))
        items, cams = [], []
        for c in sorted(need):
            it = T.schema_item(view, recs_e, c, now)
            if it is not None:
                items.append(it)
                cams.append(c)
        P = dict(zip(cams, T.run_with(pipe_of(key, "F5"), items))) if items else {}
        for i, x in fc.iterrows():
            p = P.get(x.unit)
            if p is not None:
                res.at[i, "FT-F5"] = p[int(x.horizon) - 1]
        if hid:
            s, _ = F.span(view)
            its, meta = [], []
            for u in hid:
                Vf = view.values.copy()
                for c, p in P.items():
                    if c not in ev.HIDDEN_PLACES.get(u, (u,)):
                        Vf[now + 1:now + 1 + F.H_MAX, ev.UI[c]] = p
                it = hidden_item_x(recs_e, view, u, s, now + F.H_MAX, Vf)
                if it is not None:
                    its.append(it)
                    meta.append(u)
            for u, p in zip(meta, T.run_with(pipe_of(key, "X"), its) if its else []):
                for i, x in hf[hf.unit == u].iterrows():
                    res.at[i, "FT-HF5"] = p[int(x.minute_of_day) - s]
    return res


def run_target(args):
    bench, i = args
    fold, t = F.bench_targets(bench)[i]
    key = T.key_for(bench, fold, t)
    t0 = time.time()
    h = t.holes.copy()
    if "layout" not in h:
        h["layout"] = t.layout
    out = pd.DataFrame(index=h.index, columns=["FT-F5", "FT-M", "FT-H", "FT-HF5"], dtype=float)
    if bench != "D":
        ms = h[h.kind == "missing"]
        if len(ms):
            r = predict_missing(t.view, ms[ev.HOLE_COLUMNS], key)
            out.loc[r.index, r.columns] = r.values
        hd = h[h.kind == "hidden"]
        if len(hd):
            r = predict_hidden(fold.train, t.view, hd[ev.HOLE_COLUMNS], key)
            out.loc[r.index, r.columns] = r.values
    fw = h[h.kind.isin(ev.FORWARD_KINDS)]
    if len(fw):
        r = predict_forward(fold.train, t.view, fw[ev.HOLE_COLUMNS], key)
        out.loc[r.index, r.columns] = r.values
    print(f"{bench} {i} {t.view.name}: {time.time() - t0:.0f}s", flush=True)
    return pd.concat([h[["id", "kind", "layout"]], out], axis=1)


def run_bench(bench, workers=6):
    n = len(F.bench_targets(bench))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        parts = list(ex.map(run_target, [(bench, i) for i in range(n)]))
    df = pd.concat(parts, ignore_index=True)
    path = os.path.join(ev.CACHE_DIR, f"r11_fm3__{bench}.pkl")
    df.to_pickle(path)
    print(f"bench {bench}: {len(df)} holes, {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "finetune":
        jobs = [(k, m) for m in ("X", "F5") for k in T.KEYS]
        with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
            print(list(ex.map(finetune, jobs)))
    else:
        for b in args:
            run_bench(b)
