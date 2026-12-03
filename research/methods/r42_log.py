"""Round 42: log the g-opt mirror BEFORE upload (append-only; prefix-checked against the after-board backup)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r42" / "prediction_log_after_probe.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the after-probe backup (I appended probe_r42_fri_im_x5)"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r41_fri_flow_g15.csv"][0]
assert not any(len(r) > 1 and r[1] == "sub_r42_fri_flow_gopt.csv" for r in rows)
note = ("ROUND 42 MIRROR (g-opt; upload first): sub_r40_fri_flow_noisha (board 0.711) with every F1 gain x 3.0 (the brief's cap; "
        "0.9 / 1.2 / 1.8 / 0.9; 13:07 and Isha kept at v2): 108 rows, 12:16 +57, 15:55 -786, 18:33 -1634 people (net -2364). Strict (b). "
        "Judge = BCT refitted on all 8 Friday forecast-kind board files (methods/r42_bct.py; LOFO 10/11 inside 80%, r32 / r36 / r12b "
        "predicted out of sample within 0.001). Dose-response minimum at the cap under every prior (theta_NI +4.67 [+1.79, +7.88]): "
        "expected 0.6965, 80% [0.6922, 0.7024]; P(<= 0.703) 0.93, P(0.704-0.706) 0.05, P(>= 0.707) 0.02. Expected Saturday effect vs g15 "
        "-0.0040 [-0.0114, +0.0048], P(worse) 0.25. Rule (brief, fixed now): <= 0.703 -> pick 2 gets x 3.0 (pick 1 keeps g15); "
        "0.704-0.706 -> no change; >= 0.707 -> g15 is the peak. Logged BEFORE upload")
row = ["2026-11-19", "sub_r42_fri_flow_gopt.csv", prev[2], prev[3], prev[4], "", "", note]
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(row)
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
(ROOT / "cache" / "r42" / "prediction_log_after_gopt.bak").write_bytes(LOG.read_bytes())
print(row[:5])
