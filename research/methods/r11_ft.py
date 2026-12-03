"""
Round 11, second wave (reports/round_11_designs.md, section 6): Chronos-2 FINE-TUNED on the released
rows, plus two zero-shot controls / fixes.

    <tsenv>/python methods/r11_ft.py finetune          # 5 fine-tunes (w0, w1, t18, t19, real), in parallel
    <tsenv>/python methods/r11_ft.py J T D real         # predictions -> cache/r11_fm2__<bench>.pkl

Columns:
  FT-F    forecast, fine-tuned model, schema {target = camera; known future covariates an, ps, pt}
  FM-F3   the same schema with the original weights (zero-shot control)
  FT-HF   hidden-future: FM-HF1 (methods/r11_fm.py) with the visible cameras' paths after `now` from FT-F
  FM-M2   missing: FM-M1 + bridge correction to the first released minute beyond each end of the gap

an = median of the same camera on other recordings at the prayer-aligned minute (ev.prayer_warp);
ps / pt = minutes since the last / to the next adhan (0-120), from ev.prayer_times.
Fine-tuning data (week-gap safe, one fine-tune per training set):
  w0   train.csv week 0 (Sep 4/5) + released Sep 18/19       -> J folds whose targets are Sep 11/12
  w1   train.csv week 1 (Sep 11/12) + released Sep 18/19     -> J folds whose targets are Sep 4/5, FBR+
  t18  all train.csv + released Sep 19 (NOT Sep 18)          -> test-week targets on Sep 18
  t19  all train.csv + released Sep 18 (NOT Sep 19)          -> test-week targets on Sep 19
  real all train.csv + released Sep 18 and Sep 19            -> the real test ("trained on any released row")
At prediction, `an` uses EARLIER recordings only and the view is truncated at `now` (forward rule).
Settings fixed in the designs file: full fine-tuning, lr 1e-5, 200 steps, batch 32, context 256, horizon 15.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r11_fm as F  # noqa: E402

FT_DIR = os.path.join(ev.CACHE_DIR, "r11_ft")
KEYS = ("w0", "w1", "t18", "t19", "real")
FT_ARGS = dict(learning_rate=1e-5, num_steps=200, batch_size=32, context_length=256)
SCHEMA = ("an", "ps", "pt")
_FT = {}


def training_recs(key: str) -> list:
    full, released, _ = ev.load_data()
    f = list(full.values())
    r18, r19 = released[ev.LAYOUTS["Fri"]], released[ev.LAYOUTS["Sat"]]
    if key == "w0":
        return [r for r in f if r.week == 0] + [r18, r19]
    if key == "w1":
        return [r for r in f if r.week == 1] + [r18, r19]
    if key == "t18":
        return f + [r19]
    if key == "t19":
        return f + [r18]
    if key == "real":
        return f + [r18, r19]
    raise ValueError(key)


def key_for(bench: str, fold, target) -> str:
    if bench == "real":
        return "real"
    if bench == "T":
        return "t18" if target.view.day == "2026-09-18" else "t19"
    if bench == "D":
        return "w1"
    return "w0" if fold.train.target_week == 1 else "w1"


def analog(day: str, c: str, minutes: np.ndarray, recs: list) -> np.ndarray:
    """Median of camera c on `recs` at the prayer-aligned minutes of `day`."""
    j = ev.UI[c]
    rows = []
    for r in recs:
        if not np.isfinite(r.values[:, j]).any():
            continue
        src = np.rint(ev.prayer_warp(day, r.day, minutes)).astype(int)
        ok = (src >= 0) & (src < 1440)
        a = np.full(len(minutes), np.nan)
        a[ok] = r.values[src[ok], j]
        rows.append(a)
    if not rows:
        return np.full(len(minutes), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.vstack(rows), 0)


def fit_inputs(recs: list) -> list:
    out = []
    for d in recs:
        s, e = F.span(d)
        t = np.arange(s, e + 1)
        pc = F.prayer_cov(d.day, t)
        others = [r for r in recs if r.name != d.name]
        for c in F.SCORED:
            y = d.values[s:e + 1, ev.UI[c]]
            if np.isfinite(y).sum() < 60:
                continue
            cov = {"an": analog(d.day, c, t, others), "ps": pc["p_since"], "pt": pc["p_to"]}
            out.append({"target": y.astype(np.float32),
                        "past_covariates": {k: v.astype(np.float32) for k, v in cov.items()},
                        "future_covariates": {k: None for k in SCHEMA}})
    return out


def finetune(key: str) -> str:
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    out_dir = os.path.join(FT_DIR, key)
    ck = os.path.join(out_dir, "finetuned-ckpt")
    if os.path.exists(os.path.join(ck, "config.json")):
        return ck
    t0 = time.time()
    inputs = fit_inputs(training_recs(key))
    F.pipe().fit(inputs, prediction_length=F.H_MAX, output_dir=out_dir, report_to=[], save_strategy="no",
                 logging_steps=50, seed=0, **FT_ARGS)
    with open(os.path.join(out_dir, "info.txt"), "w") as fh:
        fh.write(f"{key}: {len(inputs)} series, {time.time() - t0:.0f}s, {FT_ARGS}\n")
    print(f"fine-tune {key}: {len(inputs)} series, {time.time() - t0:.0f}s", flush=True)
    return ck


def ft_pipe(key: str):
    if key not in _FT:
        import torch
        from chronos import BaseChronosPipeline
        torch.set_num_threads(F.THREADS)
        _FT[key] = BaseChronosPipeline.from_pretrained(os.path.join(FT_DIR, key, "finetuned-ckpt"),
                                                       device_map="cpu", dtype=torch.float32)
    return _FT[key]


def schema_item(view, recs_e, c, now):
    V = view.values
    s, _ = F.span(view)
    ctx = np.arange(s, now + 1)
    t = np.arange(s, now + 1 + F.H_MAX)
    y = V[ctx, ev.UI[c]]
    if np.isfinite(y).sum() < 5:
        return None
    a = analog(view.day, c, t, recs_e)
    pc = F.prayer_cov(view.day, t)
    cov = {"an": a, "ps": pc["p_since"], "pt": pc["p_to"]}
    n = len(ctx)
    return {"target": y, "past": {k: v[:n] for k, v in cov.items()}, "future": {k: v[n:] for k, v in cov.items()},
            "H": F.H_MAX}


def run_with(pipe_obj, items):
    saved = F._PIPE.get("p")
    F._PIPE["p"] = pipe_obj
    try:
        return F.run_items(items)
    finally:
        if saved is not None:
            F._PIPE["p"] = saved
        else:
            F._PIPE.pop("p", None)


def predict_forward(train, view_full, holes, key) -> pd.DataFrame:
    res = pd.DataFrame(index=holes.index, columns=["FT-F", "FM-F3", "FT-HF"], dtype=float)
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
            it = schema_item(view, recs_e, c, now)
            if it is not None:
                items.append(it)
                cams.append(c)
        P_ft = dict(zip(cams, run_with(ft_pipe(key), items))) if items else {}
        fc_cams = [c for c in cams if c in set(fc.unit)]
        P_zs = dict(zip(fc_cams, F.run_items([items[cams.index(c)] for c in fc_cams]))) if fc_cams else {}
        for col, P in (("FT-F", P_ft), ("FM-F3", P_zs)):
            for i, x in fc.iterrows():
                p = P.get(x.unit)
                if p is not None:
                    res.at[i, col] = p[int(x.horizon) - 1]
        if hid:
            s, _ = F.span(view)
            its, meta = [], []
            for u in hid:
                covs = F.visible(view, ev.HIDDEN_PLACES.get(u, (u,)))
                Vf = view.values.copy()
                for c in covs:
                    if c in P_ft:
                        Vf[now + 1:now + 1 + F.H_MAX, ev.UI[c]] = P_ft[c]
                it = F.hidden_item(recs_e, view, u, covs, s, now + F.H_MAX, Vf)
                if it is not None:
                    its.append(it)
                    meta.append(u)
            for u, p in zip(meta, F.run_items(its) if its else []):
                for i, x in hf[hf.unit == u].iterrows():
                    res.at[i, "FT-HF"] = p[int(x.minute_of_day) - s]
    return res


def predict_missing_bridge(view, holes) -> pd.DataFrame:
    """FM-M1 with each direction extended by one minute beyond the gap and corrected linearly."""
    V = view.values
    s0, e0 = F.span(view)
    res = pd.DataFrame(index=holes.index, columns=["FM-M2"], dtype=float)
    items, meta = [], []
    for u, g in holes.groupby("unit"):
        j = ev.UI[u]
        covs = F.visible(view, (u,))
        for gap in F.runs(g.minute_of_day.values):
            a, b = int(gap[0]), int(gap[-1])
            for d in ("fwd", "bwd"):
                if d == "fwd":
                    ctx, fut, end = np.arange(s0, a), np.arange(a, min(b + 2, 1440)), b + 1
                else:
                    ctx, fut, end = np.arange(e0, b, -1), np.arange(b, max(a - 2, -1), -1), a - 1
                if len(ctx) < 5 or np.isfinite(V[ctx, j]).sum() < 5:
                    continue
                cv = [c for c in covs if np.isfinite(V[ctx, ev.UI[c]]).sum() >= 5]
                items.append({"target": V[ctx, j], "past": {c: V[ctx, ev.UI[c]] for c in cv},
                              "future": {c: V[fut, ev.UI[c]] for c in cv}, "H": len(fut)})
                meta.append((u, a, b, d, fut, end))
    acc = {}
    for (u, a, b, d, fut, end), p in zip(meta, F.run_items(items) if items else []):
        L = b - a + 1
        path = p[:L].copy()
        far = V[end, ev.UI[u]] if 0 <= end < 1440 else np.nan
        if len(p) > L and np.isfinite(far):
            delta = far - p[L]
            path = path + delta * np.arange(1, L + 1) / (L + 1)
        acc.setdefault((u, a, b), {})[d] = pd.Series(path, index=fut[:L])
    for (u, a, b), dd in acc.items():
        t = np.arange(a, b + 1)
        wf = (b + 1 - t) / (b - a + 2)
        f = dd.get("fwd", pd.Series(dtype=float)).reindex(t).values
        bw = dd.get("bwd", pd.Series(dtype=float)).reindex(t).values
        p = bw if not np.isfinite(f).all() else f if not np.isfinite(bw).all() else wf * f + (1 - wf) * bw
        m = (holes.unit == u) & holes.minute_of_day.between(a, b)
        res.loc[m, "FM-M2"] = pd.Series(np.clip(p, 0, None), index=t).reindex(holes.minute_of_day[m].astype(int)).values
    return res


def run_target(args):
    bench, i = args
    fold, t = F.bench_targets(bench)[i]
    t0 = time.time()
    h = t.holes.copy()
    if "layout" not in h:
        h["layout"] = t.layout
    out = pd.DataFrame(index=h.index, columns=["FT-F", "FM-F3", "FT-HF", "FM-M2"], dtype=float)
    ms = h[h.kind == "missing"]
    if len(ms):
        r = predict_missing_bridge(t.view, ms[ev.HOLE_COLUMNS])
        out.loc[r.index, r.columns] = r.values
    fw = h[h.kind.isin(ev.FORWARD_KINDS)]
    if len(fw):
        r = predict_forward(fold.train, t.view, fw[ev.HOLE_COLUMNS], key_for(bench, fold, t))
        out.loc[r.index, r.columns] = r.values
    print(f"{bench} {i} {t.view.name}: {time.time() - t0:.0f}s", flush=True)
    return pd.concat([h[["id", "kind", "layout"]], out], axis=1)


def run_bench(bench: str, workers: int = 6):
    n = len(F.bench_targets(bench))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        parts = list(ex.map(run_target, [(bench, i) for i in range(n)]))
    df = pd.concat(parts, ignore_index=True)
    path = os.path.join(ev.CACHE_DIR, f"r11_fm2__{bench}.pkl")
    df.to_pickle(path)
    print(f"bench {bench}: {len(df)} holes, {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "finetune":
        with ProcessPoolExecutor(max_workers=len(KEYS)) as ex:
            print(list(ex.map(finetune, KEYS)))
    else:
        for b in args:
            run_bench(b)
