"""Round 11: scramble audit of the foundation-model forward predictions on the REAL test.

    <tsenv>/python methods/r11_audit.py
For every forecast / hidden-future hole of the real test, the FM designs are run three ways:
  guarded    the normal path (the code truncates the target view at `now`, earlier recordings only);
  scrambled  every value of the target day after `now` multiplied by U(0.2, 5) (10% removed), AND every
             recording of a LATER date (Sep 19 when predicting Sep 18) scrambled the same way in full;
  full       the untruncated target view (nothing scrambled).
Predictions must be identical (max |change| = 0). Output: reports/figures/round11_audit.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r11_fm as F  # noqa: E402
from methods import r11_ft as T  # noqa: E402
from methods import r11_ft3 as X  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round11_audit.txt")


def scramble(rec, after, rng):
    v = rec.values.copy()
    tail = v[after + 1:]
    tail *= rng.uniform(0.2, 5, tail.shape)
    tail[rng.random(tail.shape) < 0.1] = np.nan
    v[after + 1:] = tail
    return ev.Recording(rec.name, rec.day, rec.weekday, v)


def run(train, view, holes, key):
    a = F.predict_forward(train, view, holes)
    b = T.predict_forward(train, view, holes, key)
    c = X.predict_forward(train, view, holes, key)
    return pd.concat([a, b, c], axis=1)


def main():
    rng = np.random.default_rng(0)
    fold = ev.real_fold()
    lines = []
    for t in fold.targets:
        h = t.holes[t.holes.kind.isin(ev.FORWARD_KINDS)][ev.HOLE_COLUMNS]
        # one call per `now` in every variant, so batches are identical and only the data differ
        base = pd.concat([run(fold.train, t.view, g, "real") for _, g in h.groupby("now_minute_of_day")]).reindex(h.index)
        # later recordings scrambled in full
        rel = {k: (scramble(r, -1, rng) if (r.week == t.view.week and r.day > t.view.day) else r)
               for k, r in fold.train.released.items()}
        tr_s = ev.TrainSet(fold.train.full, rel, fold.train.holes, "real-scrambled", fold.train.target_week)
        parts = []
        for now, g in h.groupby("now_minute_of_day"):
            v = scramble(t.view, int(now), rng)          # target day scrambled after this `now`
            parts.append(run(tr_s, v, g, "real"))
        scr = pd.concat(parts).reindex(base.index)
        full = pd.concat([run(fold.train, t.view, g, "real") for _, g in h.groupby("now_minute_of_day")]).reindex(h.index)
        ids = t.holes.id.reindex(h.index).values
        cached = {}
        for s in ("", "2", "3"):
            df = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r11_fm{s}__real.pkl")).set_index("id")
            for c in df.columns:
                if c.startswith(("FM", "FT")):
                    cached[c] = df[c]
        for col in base.columns:
            m = base[col].notna()
            if not m.any():
                continue
            d1 = float(np.abs(base[col][m] - scr[col][m]).max())
            d2 = float(np.abs(base[col][m] - full[col][m]).max())
            cv = cached[col].reindex(ids[m.values]).values
            d3 = float(np.nanmax(np.abs(base[col][m].values - cv)))
            lines.append(f"{t.view.name} {col:7s} n={int(m.sum()):5d}  max change scrambled {d1:.2e}  untruncated {d2:.2e}"
                         f"  vs cached file values {d3:.2e}")
            print(lines[-1], flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
