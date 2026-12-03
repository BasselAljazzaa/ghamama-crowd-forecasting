"""Round 46 final: log the board result of sub_r46_fri_hidog.csv (append-only; prefix-checked)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r46" / "prediction_log_after_final.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the final-pair rows"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r46_fri_hidog.csv"][0]
assert not any(len(r) > 5 and r[1] == prev[1] and r[5] for r in rows), "already logged"
note = ("BOARD RESULT (Nov 21 03:05 Madinah, Saturday quota upload 1): 0.701 vs base gopt 0.702 -> -0.001 (expected 0.701-0.702). "
        "Rule fired (<= 0.701): the own-growth level holds for hidden levels -> Saturday D hidden pair moves to the best-of-two optimum, "
        "pick 1 x1.08, pick 2 x1.20 (of pick 1's H6LVALL level). Final build ('final'): methods/r44_final.py final_package --hfog shrunk "
        "--d1 1.08 --d2 1.20 --damp p2. Friday-only mirror; not a final pick")
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(["2026-11-21", prev[1], prev[2], prev[3], prev[4], "0.701", f"{0.701 - float(prev[4]):.4f}", note])
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
(ROOT / "cache" / "r46" / "prediction_log_after_hidog_board.bak").write_bytes(LOG.read_bytes())
print("logged board result 0.701")
