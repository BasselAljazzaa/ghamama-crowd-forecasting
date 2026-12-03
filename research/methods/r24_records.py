"""Round 24: append the round 24 rows to reports/transfer_ledger.md and insert the "Round 24 update" section into
submissions/final_candidates.md (byte-level; exact-prefix / exact-rest checks against cache/r24/). Run once."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "reports", "transfer_ledger.md")
CAND = os.path.join(ROOT, "submissions", "final_candidates.md")
BAK = os.path.join(ROOT, "cache", "r24")

LEDGER_TEXT = """
## Round 24 rows

Appended in round 24 (`reports/round_24_report.md`), 2026-11-12. Earlier rows are not edited. No file was built or
uploaded in this round. Numbers: `reports/figures/round24_predict.txt`.

| # | file (base → file) | what changed | kind | transferable? | Friday change (board) | factor | expected Saturday change (score) | in the final pair? |
|---|---|---|---|---|---|---|---|---|
| 68 | (no file) | calibration of the test-week benches against the board over the 27 uploaded files (21 experiments): bench changes of at least 0.04 on a ratio: slope 1.08, same sign as the board in 11 of 13, error spread 0.039 on the score; smaller changes: the board moved by 0.005 on the score around zero; each experiment left out and predicted from the others: 19 of 21 public scores inside the 90% interval, 20 of 21 inside the 95% interval | all kinds | — | — | — | evidence for row 69 | — |
| 69 | (no file) | levels: every model file scored above its bench on Friday (v2 family +0.052 on average, v1 +0.08 / +0.14, foundation models +0.058); blind bench spread used for Saturday 0.054 on the score. **Saturday prediction of record:** `sub_r22_sat_m.csv` 0.637, 90% [0.537, 0.748], 95% [0.518, 0.771]; `sub_r22_sat_mh_hedge.csv` 0.612, [0.519, 0.710], [0.501, 0.729]; better of the two 0.610, [0.517, 0.706], [0.500, 0.725]; P(< 0.65) 75%, P(< 0.62) 57%, P(< 0.60) 43% | all kinds | Saturday | — | — | the prediction, not a change | both picks |
| 70 | (no file) | D-level grid for the pair, first pick {0.967, 1.00, 1.03} × second pick {1.07, 1.10, 1.13} of v2's D level: best alternative (1.00, 1.13) is 0.0029 better on the expected better-of-two score under the central belief and worse under two other beliefs; the rule fixed beforehand (at least 0.010, never worse) is not met | hidden, hidden-future | Saturday only | not uploaded | — | 0 | **pair unchanged** |
| 71 | (no file) | `final_package/` now rebuilds both selected files byte for byte from `train.csv` and `test.csv` (clean copy, 109 s with audits, 53 s without; `reports/figures/round24_package.txt`); `COMPLIANCE.md` rewritten for the two selected files | — | — | — | — | 0 | the code of both picks |
"""

CAND_TEXT = """# Round 24 update (2026-11-12): the pair is final

- **Final pair, selected on Kaggle, unchanged:** `sub_r22_sat_m.csv` + `sub_r22_sat_mh_hedge.csv` (0.734 each on the
  public board). **Nothing is left to upload.**
- **Saturday prediction** (`reports/round_24_report.md`, `reports/figures/round24_predict.txt`):

  | | median | 90% interval | 95% interval |
  |---|---|---|---|
  | `sub_r22_sat_m.csv` | 0.637 | 0.537 to 0.748 | 0.518 to 0.771 |
  | `sub_r22_sat_mh_hedge.csv` | 0.612 | 0.519 to 0.710 | 0.501 to 0.729 |
  | the better of the two | 0.610 | 0.517 to 0.706 | 0.500 to 0.725 |

  Probability that the better of the two is below 0.65: 75%; below 0.62: 57%; below 0.60: 43%.
- **D levels of the pair (Task B):** nine pairs of levels were compared on paper. The best alternative would gain
  0.003 on the expected better-of-two score, against a bar of 0.010 fixed beforehand, and it is worse if D grew less
  than we think. No file was built.
- **Code package:** `final_package/` rebuilds both selected files byte for byte from `train.csv` and `test.csv`
  (`python build.py --check --audit`; checked in a clean copy on Nov 12).
- **On Nov 19:** open the Kaggle submissions page and confirm that exactly these two files are ticked. Nothing else.

---

"""


def main():
    # ledger: append
    before = open(os.path.join(BAK, "ledger_before.bak"), "rb").read()
    cur = open(LEDGER, "rb").read()
    assert cur == before and b"\r\n" not in cur, "the ledger changed since the round 24 backup"
    with open(LEDGER, "ab") as f:
        f.write(LEDGER_TEXT.encode("utf-8"))
    after = open(LEDGER, "rb").read()
    assert after.startswith(before) and len(after) > len(before) and b"\r\n" not in after
    print("ledger: appended", len(after) - len(before), "bytes; old bytes unchanged")
    # final_candidates: insert above the round 23 section, CRLF kept
    before = open(os.path.join(BAK, "final_candidates_before.bak"), "rb").read()
    cur = open(CAND, "rb").read()
    assert cur == before, "final_candidates.md changed since the round 24 backup"
    mark = b"# Round 23 update"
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
