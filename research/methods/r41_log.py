"""Round 41: log the two Friday mirrors BEFORE upload (append-only; prefix check vs the log after the board-result row).
Harness columns = the noIsha mirror's row (no J rerun; the J / test-week benches do not reproduce the board, see
reports/figures/round41_calib.txt); the expectations come from the board-calibrated truth model (methods/r41_bct.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r41", "prediction_log_after_board.bak")
ROWS = [
    ("sub_r41_fri_flow_g15.csv", 0.758, 0.6623,
     "ROUND 41 MIRROR 1 (upload first; pick-2 candidate): sub_r40_fri_flow_noisha (board 0.711) with every F1 gain x 1.5 "
     "(0.45 / 0.6 / 0.9 / 0.45; 13:07 and Isha kept at v2): 108 rows, 12:16 +14, 15:55 -205, 18:33 -444 people. Strict (b). "
     "No bench reproduces the board (round41_calib.txt); judge = the board-calibrated truth model fitted on the 0.711 / 0.714 / "
     "0.769 results (methods/r41_bct.py): expected 0.7058, 80% [0.7047, 0.7072]; P(<= 0.708) 0.98. Expected Saturday effect "
     "-0.0014, 80% [-0.0039, +0.0015], P(worse) 0.24. Rule (fixed now): <= 0.709 -> pick 2 gets x 1.5 (ledger: pick 2 only); "
     "0.710-0.711 -> no evidence, drop; >= 0.712 -> drop (F1's size is right). Logged BEFORE upload"),
    ("sub_r41_fri_flow_noisha_jum.csv", 0.758, 0.6623,
     "ROUND 41 MIRROR 2 (public only, last in the list): sub_r40_fri_flow_noisha + F1 on the 13:07 Jumu'ah cycle (45 rows, "
     "-802 people); replaces sub_r40_fri_flow_jum (built on the r39 mirror; not to be uploaded). Board-calibrated truth model "
     "(13:07 level fitted on probe_r29_fri_ref1307 0.769; only 32 accepted draws): expected 0.7109, 80% [0.7078, 0.7152]; "
     "P(<= 0.708) 0.25. Rule: <= 0.708 -> new public best; Saturday picks unchanged. Logged BEFORE upload"),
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
