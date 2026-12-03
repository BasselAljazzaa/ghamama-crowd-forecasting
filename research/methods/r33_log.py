"""Round 33: append the board result of sub_r32_fri_crowd.csv (append-only; prefix check vs cache/r33/prediction_log_before.bak)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r33", "prediction_log_before.bak")
ROWS = [("sub_r32_fri_crowd.csv", 0.7621 - 0.009 / 4, 0.6623, 0.726,
         "BOARD RESULT (Nov 14): 0.726 vs base 0.724 (expected 0.722) -> one-crowd B2 on Friday A/E/F forecast: forecast "
         "ratio +0.008. By the fixed rule (>= 0.724) dropped; sub_r32_sat_mh_crowd_hedge not uploaded; final_package unchanged")]


def main(rows=ROWS):
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read().startswith(before)
    cur = open(ev.LOG_PATH, "rb").read()
    for f, fri, sat, pub, note in rows:
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          public_score=pub, date="2026-11-15")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(cur) and len(after) > len(cur)
    print("appended", len(rows), "rows; old bytes unchanged:", after[:len(cur)] == cur)


if __name__ == "__main__":
    main()
