"""
Round 42 addendum 2: the I-M test-week check (bench IM). Cameras I-M are scored (probe_r42_fri_im_x5 = 2.187) and exist only on
the test days (released blocks from 14:00), so the check lives inside their released blocks on Fri 18 and Sat 19.
Per test day and m = 10..16 (one fold each):
  forecast  in every released block: now = block end - m (history inside the block >= MIN_HIST), targets now+1 .. block end
            (h <= 15), every camera A-M released at the target minute and with a last value <= 5 min before now
            (the organizers' forecast reference); the view is blanked after now inside the block (all cameras, like the
            real layout).
  missing   on each I-M camera, one gap of 6-11 minutes per block (length / position from a seeded rng) strictly before now - 1;
            reference = straight line over the gap (organizers' recipe on the masked view).
v2 is refitted per fold exactly like the real file (train.csv full days + the other test day's released view + this
masked view and its holes).
    python methods/r42_im.py run [workers]      -> cache/r42/im/v2_<i>.pkl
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
MIN_HIST = 5
MAX_H = 15
IM = ("cam_I", "cam_J", "cam_K", "cam_L", "cam_M")
OUT = os.path.join(ev.CACHE_DIR, "r42", "im")
assert os.path.abspath(OUT).startswith(ev.ROOT)


def target(rec, layout, m):
    T = rec.values
    V = T.copy()
    rows = []
    rng = np.random.default_rng(1000 * m + (0 if rec.weekday.startswith("Fri") else 1))
    for bi, b in enumerate(ev.released_blocks(rec)):
        s0, e0 = int(b[0]), int(b[-1])
        now = e0 - m
        if now - s0 < MIN_HIST:
            continue
        # missing gaps on I-M (before now - 1, inside the block, the camera released on both sides)
        for u in IM:
            j = ev.UI[u]
            L = int(rng.integers(6, 12))
            lo, hi = s0 + 1, now - 1 - L
            if hi <= lo:
                continue
            a = int(rng.integers(lo, hi + 1))
            g = np.arange(a, a + L)
            if not (np.isfinite(T[a - 1, j]) and np.isfinite(T[a + L, j]) and np.isfinite(T[g, j]).all()):
                continue
            V[g, j] = np.nan
            rows += [(u, int(t), "missing", np.nan, np.nan, bi) for t in g]
        V[now + 1:e0 + 1, :] = np.nan
        for t in range(now + 1, min(e0, now + MAX_H) + 1):
            for u in ev.UNITS:
                if not np.isfinite(T[t, ev.UI[u]]):
                    continue
                if np.isfinite(T28.last_value(V[:, ev.UI[u]], now, ev.FORECAST_MAX_AGE)[0]):
                    rows.append((u, t, "forecast", now, t - now, bi))
    name = f"{rec.name}#IM+{m}"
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
            t = target(released[r], layout, m)
            tr_holes = pd.concat([holes[holes.recording == other], t.holes[HOLE_COLUMNS]], ignore_index=True)
            tr = TrainSet(dict(full), {other: released[other], t.view.name: t.view}, tr_holes[HOLE_COLUMNS],
                          name=f"im:{t.view.name}", target_week=2)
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
    return pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "v2_*.pkl")))], ignore_index=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    elif sys.argv[1] == "folds":
        for f in folds():
            h = f.targets[0].holes
            print(f.name, len(h), h.groupby(["kind"]).size().to_dict(), h[h.unit.isin(IM)].groupby("kind").size().to_dict(),
                  "nows", sorted(h.now_minute_of_day.dropna().unique().astype(int)))
