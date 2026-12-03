"""Round 25: append the round 25 rows to reports/transfer_ledger.md and insert the "Round 25 update" section into
submissions/final_candidates.md (byte-level; exact-prefix / exact-rest checks against cache/r25/). Run once."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "reports", "transfer_ledger.md")
CAND = os.path.join(ROOT, "submissions", "final_candidates.md")
BAK = os.path.join(ROOT, "cache", "r25")

LEDGER_TEXT = """
## Round 25 rows

Appended in round 25 (`reports/round_25_report.md`), 2026-11-12. Earlier rows are not edited. No file was built or
uploaded. Numbers: `reports/figures/round25_{ratios,bench,midday}.txt`.

| # | file (base → file) | what changed | kind | transferable? | Friday change (board) | factor | expected Saturday change (score) | in the final pair? |
|---|---|---|---|---|---|---|---|---|
| 72 | (no file) | data incident: `data/train.csv` re-saved on Nov 12 (dates `9/4/2026`, counts identical); restored byte for byte from the competition copy in `madinah_0760_package.zip`; re-saved copy in `cache/r25/`; `compose.py --check` 39 / 39 | — | — | — | — | 0 | unchanged |
| 73 | (no file) | my small-camera observations, measured: same-weekday day pairs depart from a constant ratio by 10–12% per 20-minute prayer-aligned window (median), other-weekday pairs by 20–26%; proportional and additive offsets equal within a weekday, proportional better across; elasticity to A+F+H with weekdays separated B 0.60, D 0.48, G 0.45; prayer-aligned windows remove most of the Dhuhr-surge miss in my D example (13:00 window 0.731 → 0.792 against 0.76–0.78 before) | hidden | — | — | — | evidence | — |
| 74 | (no file) | weekday-specific block levels for B/G (and D): LVWD half T@19 −0.008, T@18 +0.012; own same-weekday profile half +0.004 / −0.007; share of A+F+H full +0.048 / +0.069, additive the same; elasticity-0.5 mix half +0.002 / −0.001; LV-CL same-weekday rule to Dhuhr + 150: −0.016 / +0.004. None reaches −0.040 | hidden | the D versions: T@18 −0.001 … +0.069, J@12 −0.003 … +0.032 | not uploaded | — | 0 | no |
| 75 | (no file) | what weekday pooling does in the current file (real days, no truth): evening blocks of LV-CL sit +2.7% (Friday B), +1.7% (G), +0.7% (Saturday D) above their same-weekday versions; the two blocks after Jumu'ah on Friday B −15% and −12% (LV-CL's same-weekday rule ends at Dhuhr + 80); a raw pooled profile would be +18% for Friday evening B | hidden | — | — | — | evidence | — |
"""

CAND_TEXT = """# Round 25 update (2026-11-12): my small-camera observations; nothing to upload

- **Final pair unchanged:** `sub_r22_sat_m.csv` + `sub_r22_sat_mh_hedge.csv`. No file was built in round 25, so there is
  no upload and no new decision rule.
- Weekday-specific, prayer-aligned block levels for B, G (Friday) and D (Saturday), with proportional or additive
  offsets, were tested on the test-week benches: the best reading is −0.016 on the Friday-type B/G cell against the bar
  of −0.040. Details: `reports/round_25_report.md`.
- **Data note:** `data/train.csv` had been re-saved on Nov 12 with a different date format (counts identical). It was
  restored from the competition copy in `madinah_0760_package.zip`; the re-saved file is in `cache/r25/`. Please keep
  `data/` unchanged; open copies in Excel, not the originals.

---

"""


def main():
    before = open(os.path.join(BAK, "ledger_before.bak"), "rb").read()
    cur = open(LEDGER, "rb").read()
    assert cur == before and b"\r\n" not in cur, "the ledger changed since the round 25 backup"
    with open(LEDGER, "ab") as f:
        f.write(LEDGER_TEXT.encode("utf-8"))
    after = open(LEDGER, "rb").read()
    assert after.startswith(before) and len(after) > len(before) and b"\r\n" not in after
    print("ledger: appended", len(after) - len(before), "bytes; old bytes unchanged")
    before = open(os.path.join(BAK, "final_candidates_before.bak"), "rb").read()
    cur = open(CAND, "rb").read()
    assert cur == before, "final_candidates.md changed since the round 25 backup"
    mark = b"# Round 24 update"
    assert cur.count(mark) == 1
    k = cur.index(mark)
    assert cur[k - 9:k] == b"\r\n---\r\n\r\n"
    new = CAND_TEXT.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    with open(CAND, "wb") as f:
        f.write(cur[:k] + new + cur[k:])
    chk = open(CAND, "rb").read()
    assert chk[:k] == before[:k] and chk[k + len(new):] == before[k:] and chk.count(b"\r\n") == chk.count(b"\n")
    print("final_candidates.md: inserted", len(new), "bytes; old bytes unchanged before and after; CRLF kept")


if __name__ == "__main__":
    main()
