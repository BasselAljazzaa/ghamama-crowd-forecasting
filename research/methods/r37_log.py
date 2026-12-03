"""Round 37: append the board result of sub_r36_fri_a.csv (append-only; prefix check vs cache/r37/prediction_log_before.bak)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r37", "prediction_log_before.bak")


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before
    ev.log_prediction("sub_r36_fri_a.csv", dict(harness_friday=0.7621 - 0.028 / 4, harness_saturday=0.6623,
                                                harness_overall=(0.7621 - 0.028 / 4 + 0.6623) / 2),
                      note="BOARD RESULT (Nov 19): 0.746 vs base 0.724 (expected 0.717) -> FAILED PREDICTION. The (a) "
                           "forecast (v2 + per-recording shaped bridge) costs about +0.09 on the Friday forecast ratio. Not used; "
                           "tmp/r36_pkg_switch.py not run; the Saturday (a) files are not uploaded; pair unchanged",
                      public_score=0.746, date="2026-11-19")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended 1 row; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
