"""Round 26: append the round 26 rows to reports/transfer_ledger.md and insert the "Round 26 update" section into
submissions/final_candidates.md (byte-level; exact-prefix / exact-rest checks against cache/r26/). Run once."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "reports", "transfer_ledger.md")
CAND = os.path.join(ROOT, "submissions", "final_candidates.md")
BAK = os.path.join(ROOT, "cache", "r26")

LEDGER_TEXT = """
## Round 26 rows

Appended in round 26 (`reports/round_26_report.md`), 2026-11-12. Earlier rows are not edited. No file was built or
uploaded. Numbers: `reports/figures/round26_map.txt`, `reports/figures/round26_hidden.txt`.

| # | file (base → file) | what changed | kind | transferable? | Friday change (board) | factor | expected Saturday change (score) | in the final pair? |
|---|---|---|---|---|---|---|---|---|
| 76 | (no file) | co-movement map of the deviations from weekday-specific, prayer-aligned, median patterns: A, E, F move together (0.6–0.8 on every day); B with A and F 0.3–0.4 on all five days (B about 4 minutes behind A); D with A unstable (0.6–0.7 on three days, 0.00 on Sep 18; only at exits 0.65–0.73); G, C, H share almost nothing. Out of day the partners explain B 17%, D 10%, G 4%, C and H about 0% of the minute deviation | all kinds | — | — | — | evidence | — |
| 77 | (no file) | hidden estimators from the map (pattern × partners' deviations; half mixed with ours; exit-only): best B/G test-week −0.006 against a bar of −0.040. On the test week the true 10-minute deviation would be worth 0.17–0.21 on the hidden ratio; the partners recover −3% to +3% of it | hidden | D version: Sep 18 −0.044 (half mix, exit-only), mostly the pattern's shape (partners alone −0.015); the second pick already has a shape mix for D | not uploaded | — | 0 | no |
| 78 | (no file) | one-off jumps: 82 stretches more than 40% off the pattern, 38 not shared by any partner, spread over all phases (D around 21:00 on both Fridays; G before Asr on both Saturdays) | all kinds | — | — | — | evidence | — |
"""

CAND_TEXT = """# Round 26 update (2026-11-12): the co-movement map; nothing to upload

- **Final pair unchanged:** `sub_r22_sat_m.csv` + `sub_r22_sat_mh_hedge.csv`. No file was built in round 26.
- The small cameras' deviations from their pattern are mostly their own: the visible cameras recover at most 3% of
  what knowing the true deviation would be worth. Best hidden B/G reading −0.006 against the bar of −0.040.
  Details: `reports/round_26_report.md`.

---

"""


def main():
    before = open(os.path.join(BAK, "ledger_before.bak"), "rb").read()
    cur = open(LEDGER, "rb").read()
    assert cur == before and b"\r\n" not in cur, "the ledger changed since the round 26 backup"
    with open(LEDGER, "ab") as f:
        f.write(LEDGER_TEXT.encode("utf-8"))
    after = open(LEDGER, "rb").read()
    assert after.startswith(before) and len(after) > len(before) and b"\r\n" not in after
    print("ledger: appended", len(after) - len(before), "bytes; old bytes unchanged")
    before = open(os.path.join(BAK, "final_candidates_before.bak"), "rb").read()
    cur = open(CAND, "rb").read()
    assert cur == before, "final_candidates.md changed since the round 26 backup"
    mark = b"# Round 25 update"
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
