"""Round 32: log the two one-crowd files BEFORE upload (append-only; prefix check vs cache/r32/prediction_log_before.bak)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r32", "prediction_log_before.bak")
ROWS = [
    ("sub_r32_fri_crowd.csv", 0.7621 - 0.009 / 4, 0.6623,
     "ROUND 32 FRIDAY MIRROR (one crowd, round 31 B2): sub_r22_fri_miss + Friday A/E/F forecast (484 rows) = last x exp(0.5 m + "
     "0.5 m_bar), m = log(v2/last), m_bar = mean m of A/E/F at the same now and horizon. Bench (forecast kind): T Fri 18 -0.009, "
     "TL Fri 18 -0.008, J Fri 4 +0.002, J Fri 11 -0.022 (Saturday: T +0.002, TL -0.025). Causality audit 0.0. Expected public "
     "0.722 (0.720-0.725). Rule (Nov 14): <= 0.723 -> sub_r32_sat_mh_crowd_hedge replaces pick 2; >= 0.724 -> dropped. "
     "Logged BEFORE upload"),
    ("sub_r32_sat_mh_crowd_hedge.csv", 0.7744, 0.6466 - 0.002 / 4,
     "ROUND 32 SATURDAY VERSION (pick 2 only if sub_r32_fri_crowd <= 0.723): sub_r22_sat_mh_hedge + Saturday A/E/F forecast "
     "(492 rows) = one crowd B2. Friday rows byte-identical to sub_r14_fri_jumua: public must be exactly 0.734 (any other "
     "score: stop). Upload only after the mirror passes; final_package/ updated and clean-copy checked before selection. "
     "Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 32 backup"
    for f, fri, sat, note in ROWS:
        assert os.path.exists(os.path.join(ev.ROOT, "submissions", f)), f
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          date="2026-11-14")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
