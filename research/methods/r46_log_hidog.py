"""Round 46: log the Friday hidden-G own-growth mirror BEFORE upload (append-only; prefix-checked against the round-start backup)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r46" / "prediction_log_start.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the round-start backup"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r42_fri_flow_gopt.csv"][0]
assert not any(len(r) > 1 and r[1] == "sub_r46_fri_hidog.csv" for r in rows)
note = ("ROUND 46 BOARD TEST (Saturday quota; logged BEFORE upload): sub_r42_fri_flow_gopt (0.702) with the 204 Friday cam_G HIDDEN rows "
        "outside the Jumu'ah window x 1.0399 (own-growth level: Saturday 19's G growth vs Sat 12 x exp(-gap), gap = median Sat-Fri growth of "
        "A, C, E, F, H; file level / own-history 1.167 vs expected 1.214), net +74.9 people; built by compose (methods/hfog.py HidOG). The "
        "same rule gives x1.002 on Friday B, i.e. it reproduces the board-confirmed B factor 0.9274. Not the board-tested HF-OG: hidden rows "
        "only, no shrinkage (hidden holes may use the whole table). Expected 0.701-0.702 (|change| 75 people; at the B factor's efficiency "
        "at most about -0.001). Purpose: does the own-growth level hold for HIDDEN levels (it sets Saturday D hidden, x1.21 of pick 1)? "
        "Rule (fixed now): <= 0.701 -> Saturday D hidden pair moves to the best-of-two optimum (pick 1 x1.08, pick 2 x1.20); 0.702 -> keep "
        "the recommended pair (x1.06 / x1.16); >= 0.703 -> own-growth not supported for hidden: pair back to x1.00 / x1.106. Logged BEFORE upload")
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(["2026-11-21", "sub_r46_fri_hidog.csv", prev[2], prev[3], prev[4], "", "", note])
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
(ROOT / "cache" / "r46" / "prediction_log_after_hidog.bak").write_bytes(LOG.read_bytes())
print("logged sub_r46_fri_hidog.csv")
