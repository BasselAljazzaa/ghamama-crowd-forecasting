"""Round 42 addendum 2: log sub_r42_fri_im.csv (append-only; prefix-checked against the backup taken after the g-opt row)."""
from pathlib import Path
import csv, io
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
raw = LOG.read_bytes()
assert raw == (ROOT / "cache" / "r42" / "prediction_log_after_gopt.bak").read_bytes(), "log changed since the g-opt row"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r41_fri_flow_g15.csv"][0]
assert not any(len(r) > 1 and r[1] == "sub_r42_fri_im.csv" for r in rows)
note = ("ROUND 42 ADDENDUM 2 MIRROR (NOT proposed for upload: below board resolution): sub_r41_fri_flow_g15 (0.706) with the 44 Friday "
        "cam_I..M missing rows = the straight line (|change| 71 people). I-M test-week check (methods/r42_im.py, r42_im_eval.py; "
        "fitted on one test day, scored on the other): I-M missing ratio line 1.000 vs our CDH mix 1.009 (Fri 18) / 1.023 (Sat 19), "
        "v2 1.040 / 1.054; I-M forecast: nothing beat v2 (v2 1.001 / 0.917; last-3 mean, blends, F1 / own momentum, A-H path "
        "transfer, ridge / GBM all worse on at least one day) -> I-M forecast stays v2. I-M share of the Friday reference-error "
        "mass: forecast ~11% (2,539 of ~23,100), missing ~10% (~283 of ~2,900, from the x5 equation). Expected change -0.0002 to "
        "-0.0006 -> expected public 0.706 (rule <= 0.703 cannot fire). Ledger: passed offline, too small; both picks if I want it. "
        "Logged BEFORE any upload")
row = ["2026-11-19", "sub_r42_fri_im.csv", prev[2], prev[3], prev[4], "", "", note]
s = io.StringIO()
csv.writer(s, lineterminator=nl.decode()).writerow(row)
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
(ROOT / "cache" / "r42" / "prediction_log_after_im.bak").write_bytes(LOG.read_bytes())
print(row[:2])
