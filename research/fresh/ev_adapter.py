"""Phase 2: the frozen fresh model behind evaluation.py's algorithm interface.
No model logic here: it only maps the harness's recordings to fresh/build.py inputs."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from core import CAMS, NM, TRAIN_DAYS, HIDDEN, WEEKDAY   # noqa
import build


def _merge(recs):
    """day -> wide array (minute x 13 cams), several recordings of a day merged."""
    out = {}
    for r in recs:
        W = out.setdefault(r.day, np.full((NM, len(CAMS)), np.nan))
        v = r.values
        W[:] = np.where(np.isfinite(v), v, W)
    return out


class FreshAlgo:
    def __init__(self, seed=0):
        self.seed = seed
        self._cache = {}

    def fit(self, train):
        self.full = _merge(train.full.values())
        self.rel = _merge(train.released.values())
        self.miss_w = build.fit_missing_weights(self.full)

    def predict(self, rec, holes):
        v = rec.day
        R = np.array(rec.values, float)
        H = pd.DataFrame({"cam": holes.unit.str[-1].values, "m": holes.minute_of_day.astype(int).values,
                          "kind": holes.kind.values, "now_m": holes.now_minute_of_day.values,
                          "horizon": holes.horizon.values})
        # days other than the target: full (truth) days, and released views of other days
        days_avail = {d: W for d, W in self.rel.items() if d != v}
        days_avail.update(self.full)
        days_avail[v] = R
        fwd = H.kind.isin(["forecast", "hidden-future"]).any()
        # profile sources: full days + released days earlier than the target
        src = {d: W for d, W in self.full.items() if d != v}
        for d, W in self.rel.items():
            if d < v and d not in src:
                src[d] = W
        if fwd:   # forward holes: no later day at all
            days_avail = {d: W for d, W in days_avail.items() if d <= v}
        p = build.predict_day(v, days_avail, H, self.miss_w, src=src, R=R)
        return p
