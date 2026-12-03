"""Round 36: log the (a) files BEFORE upload (append-only; prefix check vs cache/r36/prediction_log_before.bak)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r36", "prediction_log_before.bak")
COMMON = ("forecast = exp((1 - w_h) log v2 + w_h log S), S = per-recording curve (profile from other days + the recording's residual "
          "interpolated between its released rows, incl. the block after the blank), w_h learned on J; host interpretation (a): "
          "inputs <= now, rows after now only through the fitted curve (audit with the curve fixed: 0.0). J forecast ratio v2 -> (a): "
          "Fri 4 0.576 -> 0.546, Sat 5 0.791 -> 0.786, Fri 11 0.829 -> 0.783, Sat 12 1.021 -> 0.965")
ROWS = [
    ("sub_r36_fri_a.csv", 0.7621 - 0.028 / 4, 0.6623,
     "ROUND 36 FRIDAY MIRROR (a): sub_r22_fri_miss + 648 Friday forecast rows (13:07 cycle unchanged); " + COMMON +
     ". Expected public 0.717 (0.712-0.724). Rule (round_36_designs.md): <= 0.714 -> sub_r36_sat_mh_a_hedge replaces pick 2; "
     "<= 0.704 -> sub_r36_sat_m_a replaces pick 1 too (I decide on a strict (b) insurance pick); 0.715-0.723 I decide; "
     ">= 0.724 drop. Logged BEFORE upload"),
    ("sub_r36_sat_mh_a_hedge.csv", 0.7744, 0.6466 - 0.03 / 4,
     "ROUND 36 SATURDAY (a), pick-2 candidate: sub_r22_sat_mh_hedge + 826 Saturday forecast rows; " + COMMON +
     ". Friday rows byte-identical to sub_r14_fri_jumua: public must be exactly 0.734. Logged BEFORE upload"),
    ("sub_r36_sat_m_a.csv", 0.7744, 0.6473 - 0.03 / 4,
     "ROUND 36 SATURDAY (a), pick-1 candidate: sub_r22_sat_m + the same 826 Saturday forecast rows. Friday rows byte-identical "
     "to sub_r14_fri_jumua: public must be exactly 0.734. Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 36 backup"
    for f, fri, sat, note in ROWS:
        assert os.path.exists(os.path.join(ev.ROOT, "submissions", f)), f
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          date="2026-11-19")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
