"""Round 46: log the recommended final pair BEFORE upload (append-only; prefix-checked against the after-hidog backup)."""
from pathlib import Path
import csv, io, hashlib
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r46" / "prediction_log_after_hidog.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the hidog row was appended"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
sha = lambda f: hashlib.sha256((ROOT / "submissions" / f).read_bytes()).hexdigest()[:16]
common = ("Built by `python methods/r44_final.py <pkg> --hfog shrunk --d1 1.06 --d2 1.16 --damp p2` (compose; final_package rebuilds it byte "
          "for byte: trial PASS, all audits 0 incl. HF-OG). Friday rows identical to the package files (the board must show 0.734). "
          "CONDITIONAL on sub_r46_fri_hidog: <= 0.701 -> rebuilt with --d1 1.08 --d2 1.20; >= 0.703 -> without --d1/--d2 (a new row is "
          "logged for any rebuild). I upload the final pair before Asr and select both. ")
notes = {
 "sub_r46_pick1_final.csv": "FINAL PICK 1 CANDIDATE (round 46 recommendation; logged BEFORE upload): Saturday F1 x1.5 (noIsha) + I-M missing line + "
    "D hidden H6LVALL x1.06 (6,824 -> 7,234) + D HF v2 then HF-OG shrunk (3,855 -> 4,400); Maghrib rise NOT damped. Expected (D parts, round 46 "
    "s.3): pick alone -0.0080 vs today's pick 1. " + common + f"sha256 {sha('sub_r46_pick1_final.csv')}",
 "sub_r46_pick2_final.csv": "FINAL PICK 2 CANDIDATE (round 46 recommendation; logged BEFORE upload): Saturday F1 x3 (noIsha) + I-M missing line + "
    "D hidden H21SD shape at x1.16 of pick 1's H6LVALL level (7,916) + D HF causal growth hedge then HF-OG shrunk (4,132 -> 4,505) + Saturday "
    "Maghrib-cycle (now 1119) A/E/F rises damped to 1/3 (7,896 -> 5,835). Expected best-of-two with pick 1 vs today's pair: -0.0052 [-0.0214, "
    "+0.0056] (round 46 s.4). " + common + f"sha256 {sha('sub_r46_pick2_final.csv')}",
}
s = io.StringIO()
w = csv.writer(s, lineterminator=nl.decode())
prev = [r for r in rows if len(r) > 1 and r[1] == "sub_r42_fri_flow_gopt.csv"][0]
for f, note in notes.items():
    w.writerow(["2026-11-21", f, prev[2], prev[3], prev[4], "", "", note])
add = s.getvalue().encode("utf-8")
if not raw.endswith(nl):
    add = nl + add
LOG.write_bytes(raw + add)
assert LOG.read_bytes().startswith(raw)
(ROOT / "cache" / "r46" / "prediction_log_after_final.bak").write_bytes(LOG.read_bytes())
print("logged", list(notes))
