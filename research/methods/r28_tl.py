"""
Round 28, task A: the TL bench made official (ported from tmp/r27/tl_bench.py, round 27 check 8).

TL = test-week bench with the REAL geometry of forward holes. On each test day (Fri 18, Sat 19) and for each released
block, `now` = block end - m, so the history inside the block is 13-25 minutes (the real `now`s sit 19-28 minutes in);
every camera is blanked from now+1 to the block end and the horizons 1..m inside the block are scored.
Sat 19: forecast (visible cameras) + hidden-future of B/G (masked all day, as on the real Friday).
Fri 18: forecast + hidden-future of D (masked all day, as on the real Saturday).
Training exactly as ev.build_testweek_folds: train.csv days in full, the other test day's released view with its real
holes, and the target's own masked view. Blocks whose history would be shorter than 13 minutes are skipped.

Methods replayed (one process per fold x method; results in cache/r28/tl/<method>_<fold>.pkl):
  v2     baselines.V2Algorithm, every TL hole, predicted through ev.predict_target (views truncated at `now`)
  v1     baselines.V1Algorithm, the same
  pc     methods/prayer.PrayerCurveForecast(strict=True) (forecast = last value x prayer-curve change)
  r12    methods/r12_models.R12Idea: v2 refit + PP (post-prayer model), forecast rows; for COMB
  ss     methods/r12_surge surge template SS on forecast rows; for COMB
  c2     methods/hidden.HiddenAlgorithm partner_fc (families prayer, v2hid) on hidden-future rows; C2 = mean of both
  fresh  fresh/ev_adapter.FreshAlgo (the round 20 fresh model), every TL hole
  v2wx   v2 refitted with Sat 12 blanked from 16:45 in the training days (task B)
  clean, clean2  round 27's clean models (tmp/r27/clean.py, clean2.py; task D)
AFR is computed afterwards from v2's forecasts at the same `now` (methods/r13_afr.afr_target), sources = training
days and earlier released days (r10_level.hf_sources_ok).

Usage: python methods/r28_tl.py run <method>[,<method>...] [workers]    (default MS = 4..12)
       python methods/r28_tl.py table      -> merged table cache/r28/tl_table.pkl
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from evaluation import UI, SCORED_UNITS, last_value, FORECAST_MAX_AGE, Recording, Target, TrainSet, Fold, HOLE_COLUMNS  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r28", "tl")
TABLE = os.path.join(ev.CACHE_DIR, "r28", "tl_table.pkl")
MS = tuple(int(x) for x in os.environ.get("TL_MS", "4,5,6,7,8,9,10,11,12").split(","))
MIN_HIST = 12      # now - block start >= 12 (history >= 13 minutes), as in round 27
assert os.path.abspath(OUT).startswith(ev.ROOT)


def tl_target(rec, layout, m, full):
    hid = ev.TW_HIDDEN[layout]
    T = rec.values
    V = T.copy()
    for u in hid:
        V[:, UI[u]] = np.nan
    rows = []
    for bi, b in enumerate(ev.released_blocks(rec)):
        s0, e0 = int(b[0]), int(b[-1])
        now = e0 - m
        if now - s0 < MIN_HIST:
            continue
        V[now + 1:e0 + 1, :] = np.nan
        for t in range(now + 1, e0 + 1):
            for u in SCORED_UNITS:
                if not np.isfinite(T[t, UI[u]]):
                    continue
                if u in hid:
                    rows.append((u, t, "hidden-future", now, t - now, bi))
                elif np.isfinite(last_value(V[:, UI[u]], now, FORECAST_MAX_AGE)[0]):
                    rows.append((u, t, "forecast", now, t - now, bi))
    name = f"{rec.name}#L+{m}"
    view = Recording(name, rec.day, rec.weekday, V)
    h = pd.DataFrame(rows, columns=["unit", "minute_of_day", "kind", "now_minute_of_day", "horizon", "cycle"])
    h["recording"], h["day"], h["weekday"], h["layout"] = name, rec.day, rec.weekday, layout
    hhmm = (h.minute_of_day // 60).map("{:02d}".format) + (h.minute_of_day % 60).map("{:02d}".format)
    h["id"] = name + "_" + h.unit + "_" + hhmm
    h["y"] = T[h.minute_of_day.values, h.unit.map(UI).values]
    vis = [u for u in ev.UNITS if np.isfinite(V[:, UI[u]]).any()]
    sources = {u: ev.fit_hidden_source(list(full.values()), u, vis) for u in hid}
    rankings = {u: ev.fit_hidden_ranking(list(full.values()), u, vis) for u in hid}
    h["reference"] = ev.released_references(h, view, sources)
    h["ref_score"] = h["reference"]
    fb = ev.board_references(h, view, rankings)
    ok = h.kind.isin(["hidden-future"]).values & np.isfinite(fb)
    h.loc[ok, "ref_score"] = fb[ok]
    h = h[np.isfinite(h.reference)].reset_index(drop=True)
    h["m"] = m
    return Target(view, rec, h, layout, sources, rankings)


@lru_cache(maxsize=4)
def folds(ms=MS):
    full, released, holes = ev.load_data()
    out = []
    for layout, r in ev.LAYOUTS.items():
        other = [x for x in ev.LAYOUTS.values() if x != r][0]
        for m in ms:
            t = tl_target(released[r], layout, m, full)
            tr_holes = pd.concat([holes[holes.recording == other], t.holes[HOLE_COLUMNS]], ignore_index=True)
            tr = TrainSet(dict(full), {other: released[other], t.view.name: t.view}, tr_holes[HOLE_COLUMNS],
                          name=f"tl:{t.view.name}", target_week=2)
            out.append(Fold(tr.name, tr, [t]))
    return out


def _base_cols(t):
    return t.holes.copy()


def job(args):
    method, i = args
    path = os.path.join(OUT, f"{method}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    f = folds()[i]
    t = f.targets[0]
    h = _base_cols(t)
    if method == "v2":
        from baselines import V2Algorithm
        a = V2Algorithm(0).fit(f.train)
        h["pred"] = ev.predict_target(a, t)
    elif method == "v2wx":         # task B: v2 refitted with Sat 12 blanked from 16:45 in the training days
        from baselines import V2Algorithm
        from methods.r28_satd import blank
        tr = TrainSet({k: blank(r) for k, r in f.train.full.items()}, f.train.released, f.train.holes,
                      name=f.train.name + "#noS12eve", target_week=f.train.target_week)
        a = V2Algorithm(0).fit(tr)
        h["pred"] = ev.predict_target(a, t)
    elif method in ("clean", "clean2"):     # task D: round 27's clean models (tmp/r27/clean.py, clean2.py)
        sys.path.insert(0, os.path.join(ev.ROOT, "tmp", "r27"))
        if method == "clean":
            from clean import Clean as K
        else:
            from clean2 import Clean2 as K
        a = K(0)
        a.fit(f.train)
        h["pred"] = ev.predict_target(a, t)
    elif method == "v1":
        from baselines import V1Algorithm
        a = V1Algorithm(0).fit(f.train)
        h["pred"] = ev.predict_target(a, t)
    elif method == "pc":
        from methods.prayer import PrayerCurveForecast
        a = PrayerCurveForecast(0, strict=True).fit(f.train)
        h["pred"] = ev.predict_target(a, t)
    elif method == "fresh":
        sys.path.insert(0, os.path.join(ev.ROOT, "fresh"))
        from ev_adapter import FreshAlgo
        a = FreshAlgo(0)
        a.fit(f.train)
        h["pred"] = ev.predict_target(a, t)
    elif method == "c2":
        from methods import hidden as H
        store = {}
        a = H.HiddenAlgorithm(0, store=store, partner_fc=True, hf_models=("prayer", "v2hid")).fit(f.train)
        ev.predict_target(a, t)
        hf = h.kind == "hidden-future"
        h["pred"] = np.nan
        h.loc[hf, "pred"] = [0.5 * store[x]["hf:prayer:partner_fc"] + 0.5 * store[x]["hf:v2hid:partner_fc"]
                             for x in h.id[hf]]
    elif method == "r12":
        from methods import r12_models as M
        a = M.R12Idea(0).fit(f.train)
        g = h[h.kind == "forecast"]
        parts = [a.predict_forecast(t.view.truncated(int(now)), q[HOLE_COLUMNS], truth=None, key=("tl", t.view.name))
                 for now, q in g.groupby("now_minute_of_day")]
        P = pd.concat(parts).reindex(g.index)
        P["reference"] = g.reference
        P = M.finish(P)
        h = h.join(P[["v2", "PP", "PP_raw", "b"]].rename(columns={"v2": "r12_v2"}))
    elif method == "ss":
        from methods import r12_models as M
        from methods import r12_surge as SU
        M._SURGE.clear()
        tm = SU.Templates(f.train.full)
        g = h[(h.kind == "forecast") & h.unit.isin(SCORED_UNITS)]
        P = SU.predict_holes(t.view, g, tm, truth=None, key=("tl", t.view.name))
        h = h.join(P[["SS", "ss_o", "ss_win"]])
    else:
        raise ValueError(method)
    h.to_pickle(path)
    return path, time.time() - t0


def run(methods, workers=8):
    os.makedirs(OUT, exist_ok=True)
    n = len(folds())
    jobs = [(m, i) for m in methods for i in range(n)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", f"(total {time.time() - t0:.0f}s)", flush=True)


def load(method):
    n = len(folds())
    return pd.concat([pd.read_pickle(os.path.join(OUT, f"{method}_{i}.pkl")) for i in range(n)], ignore_index=True)


def afr(v2tab):
    """AFR_x on the TL hidden-future rows from v2's forecasts at the same `now` (r13_afr.afr_target)."""
    from methods import r13_afr as A
    out = []
    for f in folds():
        t = f.targets[0]
        fc = v2tab[(v2tab.recording == t.view.name) & (v2tab.kind == "forecast") & v2tab.unit.isin(SCORED_UNITS)]
        fc = fc.rename(columns={"pred": "v2"})[["recording", "now_minute_of_day", "unit", "horizon", "v2"]]
        srcs = list(f.train.full.values()) + [r for n, r in f.train.released.items() if n != t.view.name]
        out.append(A.afr_target(t, srcs, fc))
    s = pd.concat(out)
    return s[~s.index.duplicated()]


def table():
    from methods import r13_hf_bench as HB
    d = load("v2").rename(columns={"pred": "v2"})
    for m, col in (("v1", "v1"), ("pc", "pc"), ("fresh", "fresh"), ("c2", "c2"), ("v2wx", "v2wx"), ("clean", "clean"), ("clean2", "clean2")):
        p = os.path.join(OUT, f"{m}_0.pkl")
        if os.path.exists(p):
            d[col] = load(m).set_index("id").pred.reindex(d.id).values
    if os.path.exists(os.path.join(OUT, "r12_0.pkl")) and os.path.exists(os.path.join(OUT, "ss_0.pkl")):
        R = load("r12").set_index("id")
        S = load("ss").set_index("id")
        fc = (d.kind == "forecast") & d.unit.isin(SCORED_UNITS)
        ids = d.id[fc]
        vv = np.clip(R.r12_v2.reindex(ids).values, 0.5, None)
        pp = np.clip(np.clip(0.8 * R.PP_raw.reindex(ids).values + 0.2 * R.b.reindex(ids).values, 0, None), 0.5, None)
        ss = S.SS.reindex(ids).values
        ssg = np.where(np.isfinite(ss), np.exp(0.5 * np.log(vv) + 0.5 * np.log(np.clip(ss, 0.5, None))), vv)
        d["r12_v2"] = R.r12_v2.reindex(d.id).values
        d["comb"] = np.nan
        d.loc[fc, "comb"] = np.exp(0.5 * np.log(pp) + 0.5 * np.log(ssg))
        d["ss_win"] = S.ss_win.reindex(d.id).values
    x = afr(load("v2")).reindex(d.id).values
    d["afr_x"] = x
    d["afr"] = np.where(np.isfinite(x), HB.geo(d.v2, x), d.v2)
    d.to_pickle(TABLE)
    return d


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif sys.argv[1] == "table":
        d = table()
        print(d.groupby(["layout", "kind"]).size())
    elif sys.argv[1] == "folds":
        for f in folds():
            h = f.targets[0].holes
            print(f.name, len(h), h.groupby("kind").size().to_dict(), "nows", h.now_minute_of_day.nunique())
