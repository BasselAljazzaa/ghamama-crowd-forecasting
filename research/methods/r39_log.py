"""Round 39: log the flow files BEFORE upload (append-only; prefix check vs cache/r39/prediction_log_before.bak)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.CACHE_DIR, "r39", "prediction_log_before.bak")
COMMON = ("strict (b): forecast = v2 x exp(g_hb x S3) on rows whose target minute is in the after phase (adhan+10..+60, "
          "Jumu'ah +75), cams A/E/F only; S3 = A/E/F crowd move over the last 3 min (causal 3-min log means, rows <= now; audit "
          "0.0); g (J) 1-3 0.3, 4-6 0.4, 7-10 0.6, 11-15 0.3. Gates (round_39_designs.md) all pass: TW Fri -0.020, Sat -0.008; "
          "J LOWO W1 -0.038, W2 -0.0004; worst phase +0.013. Caveats: d=2 (tied on J) fails TW Sat; TL Sat +0.032")
ROWS = [
    ("sub_r39_fri_flow.csv", 0.7621 + 0.0021 / 4, 0.6623,
     "ROUND 39 FRIDAY MIRROR: sub_r22_fri_miss + 152 Friday A/E/F forecast rows (13:07 cycle unchanged; 12:16 +28, 15:55 -427, "
     "18:33 -966, 20:25 +1174 people); " + COMMON + ". Expected public 0.7245, 80% [0.711, 0.736] (class-matched TW efficiency "
     "resampling). Rule (brief s.6): <= 0.719 -> both Saturday files; 0.720-0.728 -> only sub_r39_sat_mh_flow_hedge; > 0.728 "
     "-> nothing. Logged BEFORE upload"),
    ("sub_r39_sat_m_flow.csv", 0.7744, 0.6473 - 0.0046,
     "ROUND 39 SATURDAY, conditional pick 1 (only if the mirror <= 0.719): sub_r22_sat_m + 172 Saturday A/E/F forecast rows "
     "(12:23 -186, 15:54 -299, 18:39 -176, 20:29 +822 people); " + COMMON + ". Expected Saturday score change -0.0046, 80% "
     "[-0.0122, +0.0016]. Friday rows identical: public must be exactly 0.734. Logged BEFORE upload"),
    ("sub_r39_sat_mh_flow_hedge.csv", 0.7744, 0.6466 - 0.0046,
     "ROUND 39 SATURDAY, conditional pick 2 (if the mirror <= 0.728): sub_r22_sat_mh_hedge + the same 172 Saturday forecast "
     "rows. Friday rows identical: public must be exactly 0.734. Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 39 backup"
    for f, fri, sat, note in ROWS:
        assert os.path.exists(os.path.join(ev.ROOT, "submissions", f)), f
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note,
                          date="2026-11-19")
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
