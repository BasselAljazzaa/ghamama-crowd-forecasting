"""
Round 41: TWX, the test-week check with the REAL hidden layout of each test day (no extra camera blanked).
TW (round 39) blanked D on Fri 18 and B/G on Sat 19, so it had no B/D/G forecast rows (B/G are absent on Fri 18 and D on
Sat 19 in the released data). TWX blanks nothing extra: D gets forecast rows on Fri 18, B/G on Sat 19 (the real Saturday
forecast holes of B/G count on the private board). Otherwise identical to TW: now = block end - m (m = 10..16), history
inside the block >= 9, horizons 1..10, v2 refitted per fold (train days in full + the other test day's released view +
the target's own masked view). Output cache/r41/twx/v2_<i>.pkl and cache/r41/feat_TWX.pkl (round-39 flow features).
    python methods/r41_twx.py run [workers]
    python methods/r41_twx.py feat
"""
from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from evaluation import TrainSet, Fold, HOLE_COLUMNS, Recording, Target  # noqa: E402
from methods import r14_common  # noqa: E402,F401
from methods import r28_tl as T28  # noqa: E402

MS = tuple(range(10, 17))
MIN_HIST = 8
MAX_H = 10
OUT = os.path.join(ev.CACHE_DIR, "r41", "twx")
assert os.path.abspath(OUT).startswith(ev.ROOT)


def target(rec, layout, m, full):
    T = rec.values
    V = T.copy()
    rows = []
    for bi, b in enumerate(ev.released_blocks(rec)):
        s0, e0 = int(b[0]), int(b[-1])
        now = e0 - m
        if now - s0 < MIN_HIST:
            continue
        V[now + 1:e0 + 1, :] = np.nan
        for t in range(now + 1, e0 + 1):
            for u in ev.SCORED_UNITS:
                if not np.isfinite(T[t, ev.UI[u]]):
                    continue
                if np.isfinite(T28.last_value(V[:, ev.UI[u]], now, ev.FORECAST_MAX_AGE)[0]):
                    rows.append((u, t, "forecast", now, t - now, bi))
    name = f"{rec.name}#X+{m}"
    view = Recording(name, rec.day, rec.weekday, V)
    h = pd.DataFrame(rows, columns=["unit", "minute_of_day", "kind", "now_minute_of_day", "horizon", "cycle"])
    h["recording"], h["day"], h["weekday"], h["layout"] = name, rec.day, rec.weekday, layout
    hhmm = (h.minute_of_day // 60).map("{:02d}".format) + (h.minute_of_day % 60).map("{:02d}".format)
    h["id"] = name + "_" + h.unit + "_" + hhmm
    h["y"] = T[h.minute_of_day.values, h.unit.map(ev.UI).values]
    h["reference"] = ev.released_references(h, view, {})
    h["ref_score"] = h["reference"]
    h = h[np.isfinite(h.reference)].reset_index(drop=True)
    h["m"] = m
    return Target(view, rec, h, layout, {}, {})


@lru_cache(maxsize=1)
def folds():
    full, released, holes = ev.load_data()
    out = []
    for layout, r in ev.LAYOUTS.items():
        other = [x for x in ev.LAYOUTS.values() if x != r][0]
        for m in MS:
            t = target(released[r], layout, m, full)
            tr_holes = pd.concat([holes[holes.recording == other], t.holes[HOLE_COLUMNS]], ignore_index=True)
            tr = TrainSet(dict(full), {other: released[other], t.view.name: t.view}, tr_holes[HOLE_COLUMNS],
                          name=f"twx:{t.view.name}", target_week=2)
            out.append(Fold(tr.name, tr, [t]))
    return out


def job(i):
    path = os.path.join(OUT, f"v2_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = folds()[i]
    t = f.targets[0]
    h = t.holes.copy()
    a = V2Algorithm(0).fit(f.train)
    h["v2"] = ev.predict_target(a, t)
    h["fold_i"] = i
    h.to_pickle(path)
    return path, time.time() - t0


def run(workers=7):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, range(len(folds()))):
            print(os.path.basename(p), f"{s:.0f}s", f"(total {time.time() - t0:.0f}s)", flush=True)


def load():
    d = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "v2_*.pkl")))], ignore_index=True)
    return d[d.horizon <= MAX_H].reset_index(drop=True)


def feat():
    from methods import r39_flow as FL
    M = load().rename(columns={"recording": "view"})
    M["fold"] = M["m"]
    views = {f.targets[0].view.name: f.targets[0].view for f in folds()}
    M = M[M.unit.isin(ev.SCORED_UNITS)].copy()
    M = M.rename(columns={"now_minute_of_day": "now", "horizon": "h", "minute_of_day": "t"})
    for c in ("now", "h", "t"):
        M[c] = M[c].astype(int)
    M["bench"] = "TWX"
    keep = ["bench", "fold", "view", "unit", "kind", "now", "h", "t", "y", "v2", "ref_score", "day", "weekday", "layout", "id"]
    M = FL.features(M[keep].reset_index(drop=True), views)
    M.to_pickle(os.path.join(ev.CACHE_DIR, "r41", "feat_TWX.pkl"))
    print("TWX", len(M), M.groupby(["day", "unit"]).size().unstack().to_string())
    return M


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    elif sys.argv[1] == "feat":
        feat()
    elif sys.argv[1] == "folds":
        for f in folds():
            h = f.targets[0].holes
            print(f.name, len(h), h.groupby("unit").size().to_dict(), "nows", h.now_minute_of_day.nunique())
