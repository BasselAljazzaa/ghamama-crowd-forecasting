"""Round 46 final: log the FINAL pair as built (append-only; prefix-checked)."""
from pathlib import Path
import csv, io, hashlib, sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pandas as pd
import evaluation as ev
LOG = ROOT / "submissions" / "prediction_log.csv"
BAK = ROOT / "cache" / "r46" / "prediction_log_after_hidog_board.bak"
raw = LOG.read_bytes()
assert raw == BAK.read_bytes(), "log changed since the hidog board row"
nl = b"\r\n" if b"\r\n" in raw else b"\n"
rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
h = ev.load_data()[2]
sat = h[h.recording == "20260919_1100"]
fri = h.id[h.recording == "20260918_1100"].values
def info(f):
    p = pd.read_csv(ROOT / "submissions" / f).set_index("id").people
    hid = p.reindex(sat.id[(sat.unit == "cam_D") & (sat.kind == "hidden")]).sum()
    hf = p.reindex(sat.id[(sat.unit == "cam_D") & (sat.kind == "hidden-future")]).sum()
    mg = p.reindex(sat.id[(sat.kind == "forecast") & (sat.now_minute_of_day == 1119) & sat.unit.isin(["cam_A", "cam_E", "cam_F"])]).sum()
    return p, hid, hf, mg, hashlib.sha256((ROOT / "submissions" / f).read_bytes()).hexdigest()
p1, h1, f1, m1, s1 = info("sub_r46_pick1_final.csv")
p2, h2, f2, m2, s2 = info("sub_r46_pick2_final.csv")
o1 = pd.read_csv(ROOT / "submissions" / "sub_r40_sat_m_flow_noisha.csv").set_index("id").people
o2 = pd.read_csv(ROOT / "submissions" / "sub_r40_sat_mh_flow_noisha_hedge.csv").set_index("id").people
assert (p1.reindex(fri) - o1.reindex(fri)).abs().max() == 0 and (p2.reindex(fri) - o2.reindex(fri)).abs().max() == 0
common = ("FINAL (I said 'final', Nov 21 03:10 Madinah; logged BEFORE upload; supersedes the earlier candidate row of this name): built by "
          "`python methods/r44_final.py final_package --hfog shrunk --d1 1.08 --d2 1.20 --damp p2` (D pair moved to x1.08 / x1.20 by the "
          "sub_r46_fri_hidog rule, board 0.701); final_package switched; r40_package_check PASS (clean rebuild byte-identical, every audit "
          "0 incl. F1 x1.5 / x3 and HF-OG); compose --check 73/73. Friday rows identical to the package's previous files (the board must "
          "show 0.734). Not the 03:00 provisional pair. ")
notes = {"sub_r46_pick1_final.csv": "FINAL PICK 1. Saturday F1 x1.5 (noIsha) + I-M missing line + D hidden H6LVALL x1.08 "
         f"({h1:.0f} people) + D HF v2 then HF-OG shrunk ({f1:.0f}); Maghrib not damped ({m1:.0f}). " + common + f"sha256 {s1}",
         "sub_r46_pick2_final.csv": "FINAL PICK 2. Saturday F1 x3 (noIsha) + I-M missing line + D hidden H21SD shape at x1.20 of pick 1's "
         f"H6LVALL level ({h2:.0f}) + D HF causal growth hedge then HF-OG shrunk ({f2:.0f}) + Saturday Maghrib (now 1119) A/E/F rises damped "
         f"to 1/3 ({m2:.0f}). " + common + f"sha256 {s2}"}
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
(ROOT / "cache" / "r46" / "prediction_log_after_final_build.bak").write_bytes(LOG.read_bytes())
print(f"pick 1: D hidden {h1:.0f}, D HF {f1:.0f}, Maghrib {m1:.0f}, sha {s1[:16]}")
print(f"pick 2: D hidden {h2:.0f}, D HF {f2:.0f}, Maghrib {m2:.0f}, sha {s2[:16]}")
