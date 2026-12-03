"""Round 43: log the board result of sub_r42_fri_flow_gopt.csv (append-only; prefix-checked against the round-start backup)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r43" / "prediction_log_start.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the round-start backup"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r42_fri_flow_gopt.csv"][0]
assert not any(len(r) > 5 and r[1] == prev[1] and r[5] for r in rows), "already logged"
note = ("BOARD RESULT (Nov 19): 0.702 vs g15 0.706 -> -0.004. BCT (methods/r42_bct.py, I-M-inclusive denominators) expected "
        "0.6945, 80% [0.6904, 0.7002] (0.6965 [0.6922, 0.7024] under the old scope, as logged): outside the 80% range on the worse side; "
        "BCT over-extrapolated the gain. Rule fired (<= 0.703): pick 2 gets F1 x 3.0, pick 1 keeps g15 (both on noIsha). Gain curve "
        "flattening (x1 0.711, x1.5 0.706, x3 0.702): no further gain uploads. Public best so far")
row = ["2026-11-19", prev[1], prev[2], prev[3], prev[4], "0.702", f"{0.702 - float(prev[4]):.4f}", note]
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(row)
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
Path(ROOT / "cache" / "r43" / "prediction_log_after_board.bak").write_bytes(LOG.read_bytes())
print(row[:7])
