"""
Round 39: the test-week check (TW10). Inside the released blocks of Fri 18 / Sat 19, `now` = block end - m
(m = 10..16), history inside the block >= 9 minutes (MIN_HIST 8); every camera is blanked from now+1 to the block end;
horizons 1..10 are scored (k+1..k+10 from minutes <= k). Hidden all day: D on Fri 18 (as on the real Saturday), B/G on
Sat 19 (as on the real Friday) -> hidden-future rows with test-week truth. Construction = methods/r28_tl.tl_target
(the TL bench) with MIN_HIST lowered and m extended; v2 refitted per fold exactly as TL (train days in full + the other
test day's released view + the target's own masked view). Output: cache/r39/tw/v2_<i>.pkl (own folder; TL untouched).
    python methods/r39_tw.py run [workers]
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from evaluation import TrainSet, Fold, HOLE_COLUMNS  # noqa: E402
from methods import r14_common  # noqa: E402,F401  (cached load_data)
from methods import r28_tl as T28  # noqa: E402

T28.MIN_HIST = 8
MS = tuple(range(10, 17))
MAX_H = 10
OUT = os.path.join(ev.CACHE_DIR, "r39", "tw")
assert os.path.abspath(OUT).startswith(ev.ROOT)


@lru_cache(maxsize=1)
def folds():
    full, released, holes = ev.load_data()
    out = []
    for layout, r in ev.LAYOUTS.items():
        other = [x for x in ev.LAYOUTS.values() if x != r][0]
        for m in MS:
            t = T28.tl_target(released[r], layout, m, full)
            t.holes = t.holes.copy()
            tr_holes = pd.concat([holes[holes.recording == other], t.holes[HOLE_COLUMNS]], ignore_index=True)
            tr = TrainSet(dict(full), {other: released[other], t.view.name: t.view}, tr_holes[HOLE_COLUMNS],
                          name=f"tw:{t.view.name}", target_week=2)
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
    n = len(folds())
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(job, range(n)):
            print(os.path.basename(p), f"{s:.0f}s", f"(total {time.time() - t0:.0f}s)", flush=True)


def load():
    import glob
    d = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "v2_*.pkl")))], ignore_index=True)
    return d[d.horizon <= MAX_H].reset_index(drop=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    elif sys.argv[1] == "folds":
        for f in folds():
            h = f.targets[0].holes
            print(f.name, len(h), h.groupby("kind").size().to_dict(), "nows", h.now_minute_of_day.nunique())
