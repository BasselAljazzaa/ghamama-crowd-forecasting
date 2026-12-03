"""
Round 11: foundation-model (Chronos-2) designs for all four kinds (reports/round_11_designs.md, section 4).

Run with the round 7 environment (torch + chronos-forecasting; methods/r7_requirements.txt), e.g.
    HF_HOME=<hf cache> HF_HUB_OFFLINE=1 <tsenv>/python methods/r11_fm.py J T D real
Each bench is cached to cache/r11_fm__<bench>.pkl (one row per hole, one column per design).

Columns (designs file):
  FM0-F   forecast: univariate Chronos-2, target day up to `now` (round 7's C2)
  FM-F1   forecast: + known future covariates = the same camera on every allowed EARLIER day at the same
          prayer-aligned minute (ev.prayer_warp), + past-only covariates = the day's visible A-H cameras
  FM0-M   missing: univariate forward (from the left) and backward (time reversed, from the right),
          forward weight falling linearly across the gap
  FM-M1   missing: as FM0-M with the day's other visible A-H cameras as covariates, including their
          released values INSIDE the gap as known future covariates
  FM0-H   hidden: the hidden camera's own allowed days stacked, univariate, forecast over the target day
  FM-H1   hidden: stacked allowed days (hidden camera = target, visible cameras = covariates), then the
          target day with its released visible cameras as known future covariates
  FM-H2   hidden: FM-H1 + known prayer covariates (minutes since the last / to the next adhan)
  FM-HF0  hidden-future: FM-H1 on the view truncated at `now` (earlier days only), horizon to now+15,
          no covariate values after `now`
  FM-HF1  hidden-future: as FM-HF0 with the visible cameras' FM-F1 forecasts as covariates after `now`

Data each hole may read (rules, designs section 2):
  missing, hidden            the whole released table: the target's released view + train.full +
                             train.released (minus the target's own name)
  forecast, hidden-future    the view truncated at `now` (ev.Recording.truncated, as the harness) +
                             recordings of EARLIER days only (train.full and released views of another
                             week or an earlier date of the target's week)
Nothing here reads sample_submission.csv. Prayer times come from ev.prayer_times (our formula).
Model: amazon/chronos-2, Apache-2.0, revision pinned in methods/r7_ts.REVISION; median forecast; CPU.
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

H_MAX = 15
MODEL = "amazon/chronos-2"
SEP = 30                                  # NaN minutes between stacked days
SCORED = ev.SCORED_UNITS
COLS = ("FM0-F", "FM-F1", "FM0-M", "FM-M1", "FM0-H", "FM-H1", "FM-H2", "FM-HF0", "FM-HF1")
THREADS = int(os.environ.get("R11_THREADS", "4"))
_PIPE = {}


def pipe():
    if "p" not in _PIPE:
        import torch
        from chronos import BaseChronosPipeline
        from methods.r7_ts import REVISION
        torch.set_num_threads(THREADS)
        _PIPE["p"] = BaseChronosPipeline.from_pretrained(MODEL, revision=REVISION[MODEL], device_map="cpu",
                                                         dtype=torch.float32)
    return _PIPE["p"]


def run_items(items: list) -> list:
    """items: dicts with target (1-d), past (dict), future (dict), H. Returns the median path per item.
    Items are grouped by covariate schema; future covariates are padded with NaN to the group's H."""
    out = [None] * len(items)
    groups = {}
    for i, it in enumerate(items):
        key = (tuple(sorted(it["past"])), tuple(sorted(it["future"])))
        groups.setdefault(key, []).append(i)
    for (pk, fk), idx in groups.items():
        H = max(items[i]["H"] for i in idx)
        batch = []
        for i in idx:
            it = items[i]
            d = {"target": np.asarray(it["target"], np.float32)}
            if pk:
                d["past_covariates"] = {k: np.asarray(v, np.float32) for k, v in it["past"].items()}
            if fk:
                d["future_covariates"] = {k: np.concatenate([np.asarray(v, np.float32),
                                                             np.full(H - len(v), np.nan, np.float32)])
                                          for k, v in it["future"].items()}
            batch.append(d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q, _ = pipe().predict_quantiles(batch, prediction_length=H, quantile_levels=[0.5], batch_size=32)
        for i, qq in zip(idx, q):
            out[i] = np.clip(np.asarray(qq)[0, :items[i]["H"], 0], 0, None)
    return out


# ---------------------------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------------------------
def span(rec) -> tuple:
    t = np.flatnonzero(np.isfinite(rec.values).any(1))
    return (int(t[0]), int(t[-1])) if len(t) else (None, None)


def visible(rec, exclude=()) -> list:
    return [c for c in SCORED if c not in exclude and np.isfinite(rec.values[:, ev.UI[c]]).any()]


def static_recs(train, view) -> list:
    return [r for r in list(train.full.values()) + list(train.released.values()) if r.name != view.name]


def earlier_recs(train, view) -> list:
    """Recordings a forward hole may read besides its own truncated view: other weeks, or an earlier
    date of the target's week."""
    out = []
    for r in list(train.full.values()) + list(train.released.values()):
        if r.name == view.name:
            continue
        if r.week != view.week or r.day < view.day:
            out.append(r)
    return out


def order_days(recs, weekday) -> list:
    """Other-weekday days first, then same-weekday days; oldest to newest within each group."""
    return sorted(recs, key=lambda r: (r.weekday == weekday, r.day, r.name))


def prayer_cov(day, minutes) -> dict:
    p = ev.prayer_times(day)
    adh = np.array(sorted(p[k] for k in ("fajr",) + ev.DAY_PRAYERS))
    m = np.asarray(minutes, float)
    since = np.array([np.min(x - adh[adh <= x]) if (adh <= x).any() else 120.0 for x in m])
    to = np.array([np.min(adh[adh > x] - x) if (adh > x).any() else 120.0 for x in m])
    return {"p_since": np.clip(since, 0, 120), "p_to": np.clip(to, 0, 120)}


def stacked(recs, target_unit, covs, prayer=False):
    """Concatenate days: target series, covariate series (dict), optional prayer covariates."""
    T, C = [], {c: [] for c in covs}
    P = {"p_since": [], "p_to": []}
    for r in recs:
        s, e = span(r)
        if s is None:
            continue
        T.append(r.values[s:e + 1, ev.UI[target_unit]])
        for c in covs:
            C[c].append(r.values[s:e + 1, ev.UI[c]])
        if prayer:
            pc = prayer_cov(r.day, np.arange(s, e + 1))
            for k in P:
                P[k].append(pc[k])
        T.append(np.full(SEP, np.nan))
        for c in covs:
            C[c].append(np.full(SEP, np.nan))
        if prayer:
            for k in P:
                P[k].append(np.full(SEP, np.nan))
    if not T:
        return None
    out = {"target": np.concatenate(T), "cov": {c: np.concatenate(v) for c, v in C.items()}}
    if prayer:
        out["cov"].update({k: np.concatenate(v) for k, v in P.items()})
    return out


# ---------------------------------------------------------------------------------------------
# Missing
# ---------------------------------------------------------------------------------------------
def runs(minutes: np.ndarray) -> list:
    m = np.sort(np.asarray(minutes, int))
    return [g for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1) if len(g)]


def predict_missing(view, holes) -> pd.DataFrame:
    V = view.values
    s0, e0 = span(view)
    res = pd.DataFrame(index=holes.index, columns=["FM0-M", "FM-M1"], dtype=float)
    items, meta = [], []
    for u, g in holes.groupby("unit"):
        j = ev.UI[u]
        covs = [c for c in visible(view, (u,))]
        for gap in runs(g.minute_of_day.values):
            a, b = int(gap[0]), int(gap[-1])
            L = b - a + 1
            for direction in ("fwd", "bwd"):
                if direction == "fwd":
                    ctx = np.arange(s0, a)
                    fut = np.arange(a, b + 1)
                else:
                    ctx = np.arange(e0, b, -1)
                    fut = np.arange(b, a - 1, -1)
                if len(ctx) < 5 or np.isfinite(V[ctx, j]).sum() < 5:
                    continue
                for col, cv in (("FM0-M", []), ("FM-M1", covs)):
                    cv_ok = [c for c in cv if np.isfinite(V[ctx, ev.UI[c]]).sum() >= 5]
                    items.append({"target": V[ctx, j], "past": {c: V[ctx, ev.UI[c]] for c in cv_ok},
                                  "future": {c: V[fut, ev.UI[c]] for c in cv_ok}, "H": L})
                    meta.append((u, a, b, direction, col, fut))
    paths = run_items(items) if items else []
    acc = {}
    for (u, a, b, d, col, fut), p in zip(meta, paths):
        acc.setdefault((u, a, b, col), {})[d] = pd.Series(p, index=fut)
    for (u, a, b, col), dd in acc.items():
        t = np.arange(a, b + 1)
        wf = (b + 1 - t) / (b - a + 2)
        f = dd.get("fwd", pd.Series(dtype=float)).reindex(t).values
        bw = dd.get("bwd", pd.Series(dtype=float)).reindex(t).values
        if not np.isfinite(f).all():
            p = bw
        elif not np.isfinite(bw).all():
            p = f
        else:
            p = wf * f + (1 - wf) * bw
        m = (holes.unit == u) & holes.minute_of_day.between(a, b)
        res.loc[m, col] = pd.Series(p, index=t).reindex(holes.minute_of_day[m].astype(int)).values
    return res


# ---------------------------------------------------------------------------------------------
# Hidden (and the stacked context reused by hidden-future)
# ---------------------------------------------------------------------------------------------
def hidden_item(recs, view, u, covs, s, e_fut, V_fut, prayer=False, univariate=False):
    """Item predicting u over minutes s..e_fut of `view` (V_fut = the values the covariates may show)."""
    recs = [r for r in recs if np.isfinite(r.values[:, ev.UI[u]]).sum() >= 30]
    if not recs:
        return None
    st = stacked(order_days(recs, view.weekday), u, [] if univariate else covs, prayer)
    if st is None:
        return None
    t = np.arange(s, e_fut + 1)
    past, fut = {}, {}
    if not univariate:
        for c in covs:
            if np.isfinite(st["cov"][c]).sum() < 30:
                continue
            past[c], fut[c] = st["cov"][c], V_fut[t, ev.UI[c]]
        if prayer:
            pc = prayer_cov(view.day, t)
            for k in ("p_since", "p_to"):
                past[k], fut[k] = st["cov"][k], pc[k]
    return {"target": st["target"], "past": past, "future": fut, "H": len(t)}


def predict_hidden(train, view, holes) -> pd.DataFrame:
    res = pd.DataFrame(index=holes.index, columns=["FM0-H", "FM-H1", "FM-H2"], dtype=float)
    recs = static_recs(train, view)
    s, e = span(view)
    items, meta = [], []
    for u, g in holes.groupby("unit"):
        covs = visible(view, ev.HIDDEN_PLACES.get(u, (u,)))
        for col, kw in (("FM0-H", dict(univariate=True)), ("FM-H1", {}), ("FM-H2", dict(prayer=True))):
            it = hidden_item(recs, view, u, covs, s, e, view.values, **kw)
            if it is not None:
                items.append(it)
                meta.append((u, col))
    for (u, col), p in zip(meta, run_items(items) if items else []):
        m = (holes.unit == u).values
        res.loc[m, col] = p[holes.minute_of_day[m].astype(int).values - s]
    return res


# ---------------------------------------------------------------------------------------------
# Forecast and hidden-future (truncated views only)
# ---------------------------------------------------------------------------------------------
def forecast_item(view, recs, c, now, analog=True):
    """FM0-F (analog=False) / FM-F1 item for camera c at `now`; view is truncated at `now`."""
    V = view.values
    s, _ = span(view)
    ctx = np.arange(s, now + 1)
    j = ev.UI[c]
    if np.isfinite(V[ctx, j]).sum() < 5:
        return None
    past, fut = {}, {}
    if analog:
        t_all = np.arange(s, now + 1 + H_MAX)
        k = 0
        for r in sorted(recs, key=lambda r: (r.day, r.name)):
            if not np.isfinite(r.values[:, j]).any():
                continue
            src = np.rint(ev.prayer_warp(view.day, r.day, t_all)).astype(int)
            okm = (src >= 0) & (src < 1440)
            a = np.full(len(t_all), np.nan)
            a[okm] = r.values[src[okm], j]
            if np.isfinite(a[:len(ctx)]).sum() < 10 or np.isfinite(a[len(ctx):]).sum() < 8:
                continue
            past[f"a{k}"], fut[f"a{k}"] = a[:len(ctx)], a[len(ctx):]
            k += 1
        for p in visible(view, (c,)):
            if np.isfinite(V[ctx, ev.UI[p]]).sum() >= 5:
                past[f"p_{p}"] = V[ctx, ev.UI[p]]
    return {"target": V[ctx, j], "past": past, "future": fut, "H": H_MAX}


def forecast_paths(view, recs, cams, now, analog=True) -> dict:
    items, keys = [], []
    for c in cams:
        it = forecast_item(view, recs, c, now, analog)
        if it is not None:
            items.append(it)
            keys.append(c)
    return dict(zip(keys, run_items(items) if items else []))


def predict_forward(train, view_full, holes) -> pd.DataFrame:
    """Forecast and hidden-future holes of one target; every `now` uses view_full.truncated(now)."""
    res = pd.DataFrame(index=holes.index, columns=["FM0-F", "FM-F1", "FM-HF0", "FM-HF1"], dtype=float)
    recs_e = earlier_recs(train, view_full)
    for now, g in holes.groupby("now_minute_of_day"):
        now = int(now)
        view = view_full.truncated(now)            # the harness guard: nothing after `now`
        fc = g[g.kind == "forecast"]
        hf = g[g.kind == "hidden-future"]
        hid_units = sorted(hf.unit.unique())
        covs_needed = set()
        for u in hid_units:
            covs_needed |= set(visible(view, ev.HIDDEN_PLACES.get(u, (u,))))
        cams = sorted(set(fc.unit) | covs_needed)
        P0 = forecast_paths(view, recs_e, sorted(set(fc.unit)), now, analog=False)
        P1 = forecast_paths(view, recs_e, cams, now, analog=True)
        for col, P in (("FM0-F", P0), ("FM-F1", P1)):
            for i, x in fc.iterrows():
                p = P.get(x.unit)
                if p is not None:
                    res.at[i, col] = p[int(x.horizon) - 1]
        if len(hid_units):
            s, _ = span(view)
            items, meta = [], []
            for u in hid_units:
                covs = visible(view, ev.HIDDEN_PLACES.get(u, (u,)))
                Vf0 = view.values.copy()                       # nothing after now (truncated)
                Vf1 = view.values.copy()
                for c in covs:
                    if c in P1:
                        Vf1[now + 1:now + 1 + H_MAX, ev.UI[c]] = P1[c]
                for col, Vf in (("FM-HF0", Vf0), ("FM-HF1", Vf1)):
                    it = hidden_item(recs_e, view, u, covs, s, now + H_MAX, Vf)
                    if it is not None:
                        items.append(it)
                        meta.append((u, col, s))
            for (u, col, s_), p in zip(meta, run_items(items) if items else []):
                m = hf.unit == u
                for i, x in hf[m].iterrows():
                    res.at[i, col] = p[int(x.minute_of_day) - s_]
    return res


# ---------------------------------------------------------------------------------------------
# Benches
# ---------------------------------------------------------------------------------------------
def bench_targets(bench: str):
    """(fold, target) pairs of a bench. J = both_weeks_jit, T = testweek, D = FBR+ (dense), real."""
    if bench == "J":
        folds = ev.build_folds("both_weeks_jit")
    elif bench == "T":
        folds = ev.build_testweek_folds()
    elif bench == "D":
        folds = [dense_fold()]
    elif bench == "real":
        folds = [ev.real_fold()]
    else:
        raise ValueError(bench)
    return [(f, t) for f in folds for t in f.targets]


def dense_fold() -> ev.Fold:
    """FBR+ (round 9, methods/r9_models.dense_fold) with the round 11 board references."""
    from methods import r9_models as M9
    full, released, holes = ev.load_data()
    tr_full = {r: x for r, x in full.items() if x.week == 1}
    tr_rel = dict(released)
    targets = []
    for r, lay in M9.RICH:
        for J in M9.DENSE_JITTERS:
            view, h = ev.transplant(full[r], lay, "prayer", J)
            t = ev.Target(view, full[r], h, lay)
            vis = [u for u in ev.UNITS if np.isfinite(view.values[:, ev.UI[u]]).any()]
            hid = h[h.kind == "hidden"].unit.unique()
            t.sources = {u: ev.fit_hidden_source(list(tr_full.values()), u, vis) for u in hid}
            t.rankings = {u: ev.fit_hidden_ranking(list(tr_full.values()), u, vis) for u in hid}
            t.holes = ev.add_references(t.holes, view, full[r], t.sources, t.rankings)
            t.holes = t.holes[np.isfinite(t.holes.ref_score) & np.isfinite(t.holes.reference)].reset_index(drop=True)
            targets.append(t)
    tr = ev.TrainSet(tr_full, tr_rel, holes[holes.recording.isin(tr_rel)][ev.HOLE_COLUMNS].reset_index(drop=True),
                     name="dense_rich", target_week=0)
    return ev.Fold(tr.name, tr, targets)


def run_target(args):
    bench, i, kinds = args
    fold, t = bench_targets(bench)[i]
    t0 = time.time()
    h = t.holes.copy()
    if "layout" not in h:
        h["layout"] = t.layout
    out = pd.DataFrame(index=h.index, columns=list(COLS), dtype=float)
    st = h[h.kind.isin(["missing"]) & h.kind.isin(kinds)]
    if len(st):
        r = predict_missing(t.view, st[ev.HOLE_COLUMNS])
        out.loc[r.index, r.columns] = r.values
    hd = h[(h.kind == "hidden") & h.kind.isin(kinds)]
    if len(hd):
        r = predict_hidden(fold.train, t.view, hd[ev.HOLE_COLUMNS])
        out.loc[r.index, r.columns] = r.values
    fw = h[h.kind.isin(ev.FORWARD_KINDS) & h.kind.isin(kinds)]
    if len(fw):
        r = predict_forward(fold.train, t.view, fw[ev.HOLE_COLUMNS])
        out.loc[r.index, r.columns] = r.values
    h = pd.concat([h, out], axis=1)
    h["fold"] = fold.name
    print(f"{bench} {i} {t.view.name}: {len(h)} holes, {time.time() - t0:.0f}s", flush=True)
    return h


def run_bench(bench: str, kinds=ev.KINDS, workers: int = 6) -> pd.DataFrame:
    n = len(bench_targets(bench))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        parts = list(ex.map(run_target, [(bench, i, tuple(kinds)) for i in range(n)]))
    df = pd.concat(parts, ignore_index=True)
    df.attrs["seconds"] = time.time() - t0
    path = os.path.join(ev.CACHE_DIR, f"r11_fm__{bench}.pkl")
    df.to_pickle(path)
    print(f"bench {bench}: {len(df)} holes, {df.attrs['seconds']:.0f}s -> {path}", flush=True)
    return df


if __name__ == "__main__":
    kinds = ev.KINDS
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for a in sys.argv[1:]:
        if a.startswith("--kinds="):
            kinds = tuple(a.split("=")[1].split(","))
    for b in args:
        run_bench(b, kinds)
