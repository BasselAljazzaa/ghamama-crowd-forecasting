"""Round 44: log the five board-test files BEFORE upload (append-only; prefix-checked against the round-start backup)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r44" / "prediction_log_start.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the round-start backup"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r42_fri_flow_gopt.csv"][0]
BASE = ("Single change on top of sub_r42_fri_flow_gopt (board 0.702); Saturday rows identical; the same rule applies to Saturday rows. ")
REST = ("REST class = every Friday forecast row outside A/E/F-after-phase and outside the 13:07 cycle: 988 rows (733 A-H = BCT's REST "
        "class, + 255 I-M); F1 rows, Isha-cycle A/E/F rows and 13:07 unchanged. ")
notes = {
 "sub_r44_fri_rest095.csv": "ROUND 44 BOARD TEST 1 (upload first): " + BASE + REST + "REST x 0.95 (net -4,027 people). Expected: BCT M2 (theta_REST "
    "-0.08 [-0.34, +0.20]) A-H -0.0041 + I-M about +0.001 (I-M test-week check x0.95: Fri 18 +0.136, Sat 19 -0.050 on the I-M ratio) -> 0.699, "
    "80% [0.677, 0.725], P(<= 0.699) ~0.55; BCT M1 (theta_REST = 0) -> 0.706; test-week benches (T/TL/TW/TWX, I-M check) put the REST level at x1.00 "
    "-> lean worse. Rule (fixed now): <= 0.699 -> pick 2 gets REST x0.95; <= 0.697 -> both picks; 0.700-0.703 -> no change; >= 0.704 -> it "
    "hurts: upload sub_r44_fri_rest105.csv next. Logged BEFORE upload",
 "sub_r44_fri_rest090.csv": "ROUND 44 BOARD TEST 2a (CONDITIONAL: upload only if sub_r44_fri_rest095 <= 0.699): " + BASE + REST + "REST x 0.90 "
    "(net -8,054). Expected: M2 A-H -0.0041 + I-M about +0.004 -> 0.702 [0.654, 0.750]; M1 -> 0.717. Rule: at least 0.002 better than "
    "test 1 -> x0.90 replaces x0.95 in the same picks; otherwise x0.95 stays. Logged BEFORE upload",
 "sub_r44_fri_rest105.csv": "ROUND 44 BOARD TEST 2b (CONDITIONAL: upload only if sub_r44_fri_rest095 >= 0.704): " + BASE + REST + "REST x 1.05 "
    "(net +4,027). Expected: M2 A-H +0.0079 + I-M about +0.001 -> 0.711 [0.684, 0.730]; M1 -> 0.7055. Rule (set by analogy with test 1): <= 0.699 "
    "-> pick 2 gets REST x1.05; <= 0.697 -> both picks; otherwise REST stays x1.00. Logged BEFORE upload",
 "sub_r44_fri_missnet_aef.csv": "ROUND 44 BOARD TEST 3: " + BASE + "Friday A/E/F missing rows (91; A 37, E 31, F 23) = 50/50 of today's mix "
    "(miss:X22F) and the camera-network fill NET = line x exp(0.75 x mean log departure of the other A/E/F cameras from their own lines) "
    "(methods/r43_missnet.py dep_NEAR, b fitted on J); every other missing row unchanged; net +250, |change| 312 people (missing den ~2,900: "
    "large leverage). The 50/50 blend is the better of the two on the test-week benches (NET alone worse), but both are worse than today's mix "
    "there: change of the Friday-layout missing ratio TX +0.007 [-0.025, +0.035], T +0.035, J -0.059 -> expected 0.7036 (TX) [0.696, 0.711], "
    "0.710 (T), 0.689 (J). TX reproduced the board's four earlier missing verdicts. Rule: <= 0.700 -> both picks; 0.701 -> pick 2; "
    "else drop. Logged BEFORE upload",
 "sub_r44_fri_hfg.csv": "ROUND 44 BOARD TEST 4 (only if the spare upload remains after tests 1-3): " + BASE + "Friday B/G hidden-future rows "
    "x exp(0.75 x 1.5 x m1), m1 = F1's log move at gain x1 (A/E/F S3 read at now; Isha and 13:07 skipped): 69 rows, net -47, |change| 50. "
    "No valid judge (HF BCT ESS 1, LOFO 2/5); its point estimate -0.001 -> expected 0.701-0.702; largest possible effect about +-0.003. "
    "Rule: <= 0.701 -> both picks. Logged BEFORE upload",
}
s = io.StringIO()
w = csv.writer(s, lineterminator=nl.decode())
for f, note in notes.items():
    assert not any(len(r) > 1 and r[1] == f for r in rows), f
    w.writerow(["2026-11-19", f, prev[2], prev[3], prev[4], "", "", note])
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
(ROOT / "cache" / "r44" / "prediction_log_after_tests.bak").write_bytes(LOG.read_bytes())
print("logged", list(notes))
