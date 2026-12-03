"""
Round 17 idea I2, AFR-W (reports/round_17_designs.md, section 3): round 13's AFR for hidden-future holes with the
hidden camera's ratio to each visible camera taken from source days of the SAME weekday type only (in every block),
geo-mean with v2 as AFR. Sources are training days or EARLIER days (r10_level.hf_sources_ok): no row after `now`,
no later day of the same week. Forecast inputs: v2's forecasts at the same `now` (harness truncation), as round 13.
Output: cache/r17_afrw.pkl = {J, T, R: Series id -> AFR-W raw x (before the geo-mean)}.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402,F401
import evaluation as ev  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r13_afr as A  # noqa: E402
from methods import r13_hf_ideas as HI  # noqa: E402


def run(b):
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))[b]
    fc_all = P[(P.kind == "forecast") & P.unit.isin(ev.SCORED_UNITS)][["recording", "now_minute_of_day", "unit", "horizon", "v2"]]
    parts = []
    for f, t, srcs in HI.targets_of(b):
        if not t.holes.kind.eq("hidden-future").any():
            continue
        wd = [s for s in srcs if LV.is_fri(s.weekday) == LV.is_fri(t.view.weekday)]
        fc = fc_all[fc_all.recording == t.view.name]
        parts.append(A.afr_target(t, wd, fc))
    s = pd.concat(parts)
    return s[~s.index.duplicated()]


if __name__ == "__main__":
    out = {b: run(b) for b in ("J", "T", "R")}
    pd.to_pickle(out, os.path.join(ev.CACHE_DIR, "r17_afrw.pkl"))
    for b, s in out.items():
        print(b, len(s), "finite", int(np.isfinite(s).sum()))
