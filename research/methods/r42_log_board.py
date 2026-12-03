"""Round 42: log the board result of sub_r41_fri_flow_g15.csv (append-only; prefix-checked against the round-start backup)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r42" / "prediction_log_start.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the round-start backup"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r41_fri_flow_g15.csv"][0]
assert not any(len(r) > 5 and r[1] == prev[1] and r[5] for r in rows), "already logged"
note = ("BOARD RESULT (Nov 19): 0.706 vs the noIsha mirror 0.711 -> -0.005. The board-calibrated truth model (methods/r41_bct.py) "
        "expected 0.7058, 80% [0.7047, 0.7072]: its first out-of-sample hit. The round-41 rule fired (<= 0.709): F1 x 1.5 enters the ledger "
        "for pick 2 (second-opinion recommendation: both picks; I decide). Public best so far")
row = ["2026-11-19", prev[1], prev[2], prev[3], prev[4], "0.706", f"{0.706 - float(prev[4]):.4f}", note]
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(row)
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
Path(ROOT / "cache" / "r42" / "prediction_log_after_board.bak").write_bytes(LOG.read_bytes())
print(row[:7])
