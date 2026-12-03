"""
Round 19: append the three bench predictions to submissions/prediction_log.csv BEFORE any upload, then check that the
earlier content is an exact prefix (cache/r19/log_before.bak).
harness_friday = the safe pick's logged Friday bench (0.7744) + (pooled voting-day change of each changed kind) / 4,
from cache/r19/bench_files.pkl; harness_saturday = the safe pick's (rows identical); overall = their mean (as the
safe pick's 0.7185 = (0.7744 + 0.6623) / 2).
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

B = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r19", "bench_files.pkl"))
FRI0, SAT0 = 0.7744, 0.6623
dh, dhf = B["hidden_pool"][1], B["hf_pool"][1]


def nums(d):
    f = FRI0 + d / 4
    return dict(harness_friday=f, harness_saturday=SAT0, harness_overall=(f + SAT0) / 2)


ROWS = [
    ("sub_r19_fri_cum.csv", nums(dh + dhf),
     f"ROUND 19 CUMULATIVE, FRIDAY-ONLY (public rank only, never a final pick): sub_r14_fri_jumua (0.734) + Friday B/G "
     f"hidden H10 (geo-mean of LV-CL and same-weekday LV-WD block levels) + H5b (9-minute smoothing inside blocks), both "
     f"window sums (Jumu'ah / rest) kept, then the same B / Jumu'ah factors + Friday B/G hidden-future 0.8 AFR + 0.2 "
     f"reference at now (causal, no Saturday). Saturday rows byte-identical. Bench (voting days Sep 11 / Sep 19 pooled): "
     f"hidden {dh:+.3f}, hidden-future {dhf:+.3f}. Expected public about 0.719 (range 0.710-0.731). Logged BEFORE upload"),
    ("sub_r19_fri_hid.csv", nums(dh),
     f"ROUND 19 HIDDEN-ONLY (reading file, never a final pick): sub_r14_fri_jumua + the round 19 Friday B/G hidden rows "
     f"only; (score - 0.734) x 4 = the hidden change; (cum - this) x 4 = the hidden-future change. Bench hidden {dh:+.3f}. "
     f"Expected public about 0.728 (range 0.726-0.734). Logged BEFORE upload"),
    ("probe_r19_fri_g.csv", nums(dh + dhf),
     "ROUND 19 PROBE P1 (never a final pick): sub_r19_fri_cum with Friday cam_G hidden x 1.0740 (G's own Saturday growth, "
     "round 5's B recipe, level-matched on the cumulative file). No bench can score G's test-week level, so the bench "
     "numbers are the cumulative file's. (score - cum) x 4 = the hidden change from G's level. Expected cum -0.003 .. "
     "+0.002. Logged BEFORE upload"),
]

if __name__ == "__main__":
    before = open(os.path.join(ev.CACHE_DIR, "r19", "log_before.bak"), "rb").read()
    for f, n, note in ROWS:
        print(ev.log_prediction(f, n, note=note, date="2026-11-10"))
    after = open(ev.LOG_PATH, "rb").read()
    print("earlier content kept as an exact prefix:", after.startswith(before), "added bytes", len(after) - len(before))
