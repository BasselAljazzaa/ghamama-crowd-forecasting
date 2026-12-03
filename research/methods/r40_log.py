"""Round 40: log the measurement files BEFORE upload (append-only; prefix check vs the log after the board-result row)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r40", "prediction_log_after_board.bak")
ROWS = [
    ("sub_r40_fri_flow_noisha.csv", 0.7626 - 0.0046, 0.6623,
     "ROUND 40 MEASUREMENT 1 (upload first): sub_r39_fri_flow (board 0.714) with the 20:25 Isha cycle back at v2 (44 rows, "
     "-1,174 people); nothing refitted. Expected public 0.7094, 80% [0.700, 0.722] (round-39 efficiency method, TW Isha "
     "efficiency of F1 +0.326 on Friday; the same method expected 0.7245 for the r39 mirror, which scored 0.714). Bands: "
     "P(<= 0.712) 0.57, P(0.713-0.715) 0.04, P(>= 0.716) 0.39. Rule (addendum): <= 0.712 -> both picks to the noIsha "
     "Saturday files (`python tmp/r40_pkg_switch.py final_package noisha`); 0.713-0.715 or >= 0.716 -> keep full F1. "
     "Logged BEFORE upload"),
    ("sub_r40_fri_flow_jum.csv", 0.7626 - 0.0094, 0.6623,
     "ROUND 40 MEASUREMENT 2: sub_r39_fri_flow + F1 on the 13:07 Jumu'ah cycle (45 rows, -802 people; F1 lowers it; rounds "
     "30/33 put the truth at or below v2 there). Expected 0.7046 from a 3-cycle TW pool (efficiency -0.96); the rule "
     "(<= 0.711 -> public best; Saturday unchanged) needs efficiency <= -0.31. Logged BEFORE upload"),
    ("sub_r40_sat_m_flow_noisha.csv", 0.7744, 0.6427 - 0.0005,
     "ROUND 40, conditional pick 1 (only if the noIsha mirror <= 0.712): sub_r22_sat_m + Saturday F1 without the 20:29 Isha "
     "cycle (129 rows changed vs sub_r22_sat_m; 43 rows vs sub_r39_sat_m_flow). Friday rows identical: public must be "
     "exactly 0.734. Logged BEFORE upload"),
    ("sub_r40_sat_mh_flow_noisha_hedge.csv", 0.7744, 0.6420 - 0.0005,
     "ROUND 40, conditional pick 2 (only if the noIsha mirror <= 0.712): sub_r22_sat_mh_hedge + Saturday F1 without the "
     "Isha cycle. Friday rows identical: public must be exactly 0.734. Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the backup"
    for f, fri, sat, note in ROWS:
        assert os.path.exists(os.path.join(ev.ROOT, "submissions", f)), f
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          date="2026-11-19")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
