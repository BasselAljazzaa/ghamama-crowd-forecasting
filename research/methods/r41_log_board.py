"""Round 41: log the board result of sub_r40_fri_flow_noisha.csv (append-only; prefix-checked against the round-start backup)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r41" / "prediction_log_start.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the round-start backup"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r40_fri_flow_noisha.csv"][0]
note = ("BOARD RESULT (Nov 19): 0.711 vs the r39 mirror 0.714 -> -0.003: the 20:25 Isha raise of F1 hurt on the public board "
        "(test-week benches TW/TL were right on Isha, J was wrong). Expected 0.7094, 80% [0.700, 0.722]. The round-40 rule fired (<= 0.712): "
        "both picks switch to sub_r40_sat_m_flow_noisha + sub_r40_sat_mh_flow_noisha_hedge (`python tmp/r40_pkg_switch.py final_package noisha`). "
        "Every later Friday mirror builds on this file, every Saturday file on the noIsha pair")
row = ["2026-11-19", prev[1], prev[2], prev[3], prev[4], "0.711", f"{0.711 - float(prev[4]):.4f}", note]
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(row)
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
print(row[:7])
