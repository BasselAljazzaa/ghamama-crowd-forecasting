"""
Round 22: append the round 22 rows to submissions/prediction_log.csv (append-only; exact-prefix check against the
copy in cache/r22/log_before.bak). Run once, BEFORE any upload:  python methods/r22_log.py
Bench numbers: the safe pick's bench of record (Friday 0.7744, Saturday 0.6623) plus the round 22 test-week changes
(TX for missing: Friday layout -0.049, Saturday layout -0.060; P3 replay -0.075; S0 as logged in round 21).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r22", "log_before.bak")
FRI0, SAT0, S0_SAT = 0.7744, 0.6623, 0.6616
ROWS = [
    ("sub_r22_fri_miss.csv", FRI0 - 0.049 / 4, SAT0,
     "ROUND 22 F1 (Friday, accepted offline by rule TW; also the exact Friday mirror of the Saturday missing mix): "
     "sub_r14_fri_jumua (0.734) + Friday missing A-H (174 rows) = (1 - w) CDH + w fresh, w 0.5 on cam_A / cam_E (twin views), "
     "0.2 on the other cameras. Saturday rows byte-identical. (score - 0.734) x 4 = the Friday missing change. Bench, change of "
     "the missing ratio: TX -0.049 (Friday layout; the bench that reproduced the board's four missing verdicts), TC -0.030, "
     "T -0.077. Expected public 0.722 (0.715-0.727). Rule: <= 0.729 the Saturday missing mix enters both final picks; "
     "0.730-0.733 the second pick only; >= 0.734 not used. Logged BEFORE upload"),
    ("sub_r22_sat_m.csv", FRI0, SAT0 - 0.060 / 4,
     "ROUND 22 S1 (Saturday candidate, first pick if F1 <= 0.729): safe pick + Saturday missing A-H (201 rows) = (1 - w) CDH + "
     "w fresh, w 0.5 on cam_A / cam_E, 0.2 elsewhere. Bench: TX -0.060 (Saturday layout), TC -0.035, T -0.040. Friday rows "
     "byte-identical to sub_r14_fri_jumua: public must be exactly 0.734 (any other score: stop). Logged BEFORE upload"),
    ("sub_r22_sat_mh_hedge.csv", FRI0, S0_SAT - 0.060 / 4,
     "ROUND 22 S2 (Saturday candidate, second pick if F1 <= 0.733): sub_r21_sat_h_hedge (Saturday D at the hedge level, hidden "
     "rows 0.65 ours + 0.35 fresh shape-only; D hidden-future with the causal growth factor as sub_r13_nocomb_hedge) + the round "
     "22 Saturday missing mix. D shape mix on the D benches (level kept): Sep 18 -0.053, Sep 12 -0.098, Sep 5 -0.026. Friday "
     "rows byte-identical to sub_r14_fri_jumua: public must be exactly 0.734. Logged BEFORE upload"),
    ("sub_r22_fri_miss_hf092.csv", FRI0 - 0.049 / 4 - 0.075 / 4, SAT0,
     "ROUND 22 F3 (Friday display only; upload only if sub_r22_fri_miss <= 0.729 and probe_r21_fri_hf092 <= 0.730): "
     "sub_r22_fri_miss + Friday B/G hidden-future x 0.92 (the rows of probe_r21_fri_hf092). Saturday rows byte-identical to the "
     "safe pick. Expected public = score(F1) + score(P3) - 0.734 (kinds add exactly). Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 22 backup"
    for f, fri, sat, note in ROWS:
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          date="2026-11-11")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before, "| new size", len(after))


if __name__ == "__main__":
    main()
