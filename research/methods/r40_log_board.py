"""Round 40: log the board result of sub_r39_fri_flow.csv (Nov 19: 0.714). Append-only, prefix check."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r40", "prediction_log_before.bak")
NOTE = ("BOARD RESULT (Nov 19): 0.714 vs base sub_r22_fri_miss 0.724 -> -0.010 score, about -0.04 on the Friday "
        "forecast ratio. Expected 0.7245, 80% [0.711, 0.736] (round 39): inside the range, far better than the centre. The "
        "round-39 rule fired (<= 0.719): both picks switch to sub_r39_sat_m_flow + sub_r39_sat_mh_flow_hedge. The earlier "
        "argument that the 20:25 Isha raise repeats a board-refuted move (round 36) is NOT supported by this "
        "result: the r36 loss does not mean the truth sat at or below v2 on every raised row")


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 40 backup"
    ev.log_prediction("sub_r39_fri_flow.csv", dict(harness_friday=0.7626, harness_saturday=0.6623, harness_overall=0.7125),
                      note=NOTE, public_score=0.714, date="2026-11-19")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
