"""Round 30: append the two board results of Nov 14 and the two round 30 files to submissions/prediction_log.csv
(append-only; exact-prefix check against cache/r30/prediction_log_before.bak).  python methods/r30_log.py"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r30", "prediction_log_before.bak")
F22, S22 = 0.7621, 0.6623
ROWS = [
    ("probe_r29_fri_ref1307.csv", F22, S22, 0.769,
     "BOARD RESULT (Nov 14): 0.769 vs base 0.724 -> replacing v2 by the last value in the Friday 13:07 cycle costs "
     "+0.180 on the Friday forecast ratio; this is 89-98% of the largest possible loss, so the truth there lay at or below "
     "v2 almost everywhere (the crowd fell at least as fast as v2 predicted). Never a pick"),
    ("sub_r29_fri_jum.csv", F22, S22, 0.728,
     "BOARD RESULT (Nov 14): 0.728 vs base 0.724 -> F1's Jumu'ah clock shift (+6.19) in the 13:07 cycle: Friday "
     "forecast ratio +0.016. By rule (>= 0.725) F1 is dropped and with it the Saturday imam files (same lever); F1b and F3 "
     "not uploaded. The pair stays sub_r22_sat_m + sub_r22_sat_mh_hedge"),
    ("sub_r30_fri_fmhf.csv", F22 - 0.014 / 4, S22, None,
     "ROUND 30 3c (Friday only): sub_r22_fri_miss + Friday B/G hidden-future (322 rows) = 50/50 log blend of AFR and round "
     "11's fine-tuned Chronos-2 FT-HF5 (Apache-2.0; forward audit 0.0 in round 11). Bench with the level kept per now "
     "(FT-HF5 is at ours' level on the real Friday): J Fri 4 -0.001, J Fri 11 -0.017, T Sat 19 B/G -0.014, T Fri 18 D -0.001. "
     "Expected public 0.722 (0.720-0.725). Rule (reports/round_30_designs.md): <= 0.720 -> Saturday blend becomes a pick-2 "
     "candidate for my decision (needs re-fine-tuning for final_package); 0.721-0.723 display; >= 0.724 dropped. "
     "Logged BEFORE upload"),
    ("sub_r30_fri_fmfc.csv", F22 + 0.031 / 4, S22, None,
     "ROUND 30 3c (Friday only): sub_r22_fri_miss + Friday forecast A-H (975 rows) = 50/50 log blend of v2 and round 11's "
     "fine-tuned Chronos-2 FT-F5. Bench: T Fri 18 +0.031, J Fri 4 -0.023, J Fri 11 +0.032 (FBR+ Fri 4 -0.149 is level-driven: "
     "FT-F5 x1.16 of v2 there, x0.99 on the real Friday). Expected public 0.731 (0.718-0.738). Same rule as "
     "sub_r30_fri_fmhf. Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 30 backup"
    for f, fri, sat, pub, note in ROWS:
        assert os.path.exists(os.path.join(ev.ROOT, "submissions", f)), f
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          public_score=pub, date="2026-11-14")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
