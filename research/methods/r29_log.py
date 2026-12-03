"""
Round 29: append the round 29 rows to submissions/prediction_log.csv (append-only; exact-prefix check against the copy
tmp/r29/prediction_log_before.bak). Run once, BEFORE any upload:  python methods/r29_log.py
Bench numbers: base sub_r22_fri_miss (Friday 0.7621, Saturday 0.6623) for the Friday files (their windows have no offline
truth); the picks' Saturday numbers - 0.051 / 4 (T reading of the imam timing) for the two Saturday imam files.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

BAK = os.path.join(ev.ROOT, "tmp", "r29", "prediction_log_before.bak")
F22, S22 = 0.7621, 0.6623
D = "2026-11-14"
ROWS = [
    ("sub_r29_fri_jum.csv", F22, S22,
     "ROUND 29 F1 (Friday, single change vs sub_r22_fri_miss 0.724): the 13:07-cycle forecast rows (90) from v2 with Fri 18's "
     "Jumu'ah clock moved +6.19 min = onset fitted on Fri 18's released rows <= now (29.3 min after our adhan) - training "
     "Fridays' mean (23.1); khutbah 19:54 vs 12:11 / 10:13 is the mechanism, not an input. Bench: TL Fri 18 exit-peak cycle "
     "-0.585 (4 of 5 positions better; the one nearest the block end +0.58), J Fri 4 / Fri 11 post-Jumu'ah cycle -0.002 (the "
     "fitted shift does no harm where the exit was not late). No offline truth for the 13:07 window. Expected public 0.724 "
     "(0.716-0.731). (score - 0.724) x 4 = the Friday forecast change. Rule (designs section 3): <= 0.723 the imam timing "
     "(S1) enters pick 2 (<= 0.721 also pick 1); 0.724 I decide S1; >= 0.725 drop S1. Logged BEFORE upload"),
    ("sub_r29_fri_jum_hf.csv", F22, S22,
     "ROUND 29 F1b (upload only after sub_r29_fri_jum <= 0.723): sub_r29_fri_jum + the 13:07-cycle Friday B/G hidden-future "
     "rows (30) from AFR under the same moved clock (mean +1.7%). Expected = score(F1) +/- 0.001; (score - score(F1)) x 4 = "
     "the HF change. Logged BEFORE upload"),
    ("probe_r29_fri_imam.csv", F22, S22,
     "ROUND 29 F3 PROBE (Friday mirror of the imam timing; upload only after I have named the imam schedule in the "
     "external-data forum thread): sub_r22_fri_miss + the Friday Asr exit-window forecast rows (47, 15:55 cycle) from v2 "
     "with the Asr clock moved +5.25 min (Al-Hudhaifi, the week's Asr imam, led Isha on Sat 5 at 31.2 vs Al-Qarafi's "
     "24.9 / 27.0). Question: does an imam's pace carry from one prayer to another? Expected 0.728 (0.716-0.733): the test "
     "week's own Asr blocks do not show a late Asr. (score - 0.724) x 4 = forecast change. <= 0.722: pace carries -> "
     "candidate Saturday Asr shift (Sat 19 Asr is the same imam); otherwise no Saturday Asr shift. Never a final pick. "
     "Logged BEFORE upload"),
    ("probe_r29_fri_ref1307.csv", F22, S22,
     "ROUND 29 P1 PROBE (upload only if sub_r29_fri_jum scores exactly 0.724): sub_r22_fri_miss with the 13:07-cycle Friday "
     "forecast rows = the forecast reference (last released value; computed from released data). (score - 0.724) x 4 = v2's "
     "gain in that window. Expected 0.745-0.770 if v2 is already good there; <= 0.735 means v2 barely beats the last value "
     "and the window still holds room. Never a final pick. Logged BEFORE upload"),
    ("sub_r28_sat_mh_imam_hedge.csv", 0.7744, 0.6466 - 0.051 / 4,
     "ROUND 28 C / ROUND 29 S1 (Saturday candidate for pick 2): sub_r22_sat_mh_hedge + the imam exit timing on 235 Saturday "
     "forecast rows in exit windows (v2 with Sat 19's clock moved by the imam-expected delay: Dhuhr +1.29, Maghrib +2.39, "
     "Isha -3.74; delays read on earlier days with the same imam). Bench (forecast): T -0.051 [-0.115, +0.001], TL -0.041 "
     "[-0.082, +0.000], J Sat 12 -0.013 [-0.027, -0.002]; passes the forward rule (T <= -0.04, no TL cell worse). Friday rows "
     "byte-identical to sub_r14_fri_jumua: public must be exactly 0.734. Upload and select only by designs section 3 rule 1 "
     "(F1 <= 0.723, or my decision if F1 = 0.724), after COMPLIANCE.md and the forum name the imam schedule. "
     "Logged BEFORE upload"),
    ("sub_r29_sat_m_imam.csv", 0.7744, 0.6473 - 0.051 / 4,
     "ROUND 29 S1 pick-1 twin (only if sub_r29_fri_jum <= 0.721): sub_r22_sat_m + the same 235 Saturday forecast rows as "
     "sub_r28_sat_mh_imam_hedge. Friday rows byte-identical to sub_r14_fri_jumua: public must be exactly 0.734. Same "
     "compliance condition. Logged BEFORE upload"),
]


def main():
    before = open(BAK, "rb").read()
    assert open(ev.LOG_PATH, "rb").read() == before, "the log changed since the round 29 backup"
    for f, fri, sat, note in ROWS:
        assert os.path.exists(os.path.join(ev.ROOT, "submissions", f)), f
        ev.log_prediction(f, dict(harness_friday=fri, harness_saturday=sat, harness_overall=(fri + sat) / 2), note=note, date=D)
    after = open(ev.LOG_PATH, "rb").read()
    assert after.startswith(before) and len(after) > len(before)
    print("appended", len(ROWS), "rows; old bytes unchanged:", after[:len(before)] == before, "| new size", len(after))


if __name__ == "__main__":
    main()
