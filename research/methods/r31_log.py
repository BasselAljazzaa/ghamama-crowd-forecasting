"""Round 31: append the board result of sub_r30_fri_fmhf.csv (append-only; prefix check vs cache/r31/prediction_log_before.bak)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r31", "prediction_log_before.bak")


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 31 backup"
    ev.log_prediction("sub_r30_fri_fmhf.csv", dict(harness_friday=0.7621 - 0.014 / 4, harness_saturday=0.6623,
                                                   harness_overall=(0.7621 - 0.014 / 4 + 0.6623) / 2),
                      note="BOARD RESULT: 0.728 vs base 0.724 (expected 0.722) -> the 50/50 blend of AFR and fine-tuned "
                           "Chronos-2 on Friday B/G hidden-future costs +0.016 on the HF ratio. FM HF blend closed. "
                           "sub_r30_fri_fmfc.csv not uploaded. Pair unchanged", public_score=0.728, date="2026-11-14")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended 1 row; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
