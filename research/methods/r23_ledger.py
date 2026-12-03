"""Round 23: append the round 23 rows to reports/transfer_ledger.md (append-only; exact-prefix check against
cache/r23/ledger_before.bak). Run once:  python methods/r23_ledger.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "reports", "transfer_ledger.md")
BAK = os.path.join(ROOT, "cache", "r23", "ledger_before.bak")

TEXT = """
## Round 23 rows

Appended in round 23 (`reports/round_23_report.md`), 2026-11-12. Earlier rows are not edited. Benches: T = test-week
bench of the kind (for B/G hidden and hidden-future: Sep 19 with B and G hidden); J = Sep 4 / Sep 11.

| # | file (base → file) | what changed | kind | transferable? | Friday change (board) | factor | expected Saturday change (score) | in the final pair? |
|---|---|---|---|---|---|---|---|---|
| 63 | `sub_r14_fri_jumua` (0.734) → `sub_r19_fri_cum.csv` (**0.748**, uploaded on Nov 11) | round 19: Friday B/G hidden H10 (LV-CL and the same-weekday level averaged) + 9-minute smoothing inside blocks, and Friday B/G hidden-future 0.8 AFR + 0.2 reference at `now` | hidden + hidden-future | Friday-only; round 21 (row 54) had already found that neither part transfers to camera D | **+0.056** on the two ratios together (split unknown: the hidden-future part alone can cost at most +0.058). Benches had said: T −0.024 and −0.021, Sep 11 −0.039 and −0.106, Sep 4 −0.019 and −0.025 (`reports/figures/round23_bench.txt`, part G) | 0 | 0 | no; rejected by the board, not to be reused (`sub_r19_fri_hid`, `probe_r19_fri_g`, `sub_r20_fri_on19` are built on it: do not upload) |
| 64 | (no file) | round 23, hidden B/G ideas judged offline: per-block Saturday/Friday ratio and its difference-in-differences version (pseudo-hidden bench on A, C, E, F, H: block error 0.197 / 0.175 against 0.085 for the anchor climatology; averaging with it is worse in 8 / 7 of 10 camera-days); ratios from the other day of the same week (0.106; better in 3 of 10); fresh mix with window sums kept (T −0.015 at 0.35, −0.017 at 0.5; Sep 11 +0.033 / +0.064) | hidden | — | not uploaded | — | 0 | no |
| 65 | `sub_r22_fri_miss` → `sub_r23_fri_hid15.csv` (built Nov 11, **withdrawn Nov 12, never logged or uploaded**; copy in `cache/r23/`) | H10 + 15-minute smoothing on Friday B/G hidden: T −0.037 [−0.068, −0.008] (bar −0.040), Sep 11 −0.045, Sep 4 −0.024. Same family as row 63, so withdrawn when row 63's score became known | hidden | Friday-only | not uploaded | — | 0 | no |
| 66 | (no file) | round 23, other kinds: forecast 50/50 with the fresh model from Asr on, T@Sep 18 −0.006 (whole day +0.037), smoothing over the horizon −0.002; the rise of the Jumu'ah exit is not a scored window on the real layout, the decline after it (`now` 787) carries 37% of v2's move and no bench holds its truth; hidden-future fresh shape at our cycle level T −0.013; missing weights per camera group within ±0.005 on TX | forecast, hidden-future, missing | — | not uploaded | — | 0 | no |
| 67 | (no file) | reading for future bench use: for Friday B/G the benches cannot judge a shape change in either direction (bench: smoothing better on all three days; board: B1 +0.028, row 63 +0.056). On T@Sep 19 camera D is hidden too, so that bench has neither D as an input nor the D-based reference the board uses for B on Friday | hidden, hidden-future | — | — | — | evidence for bench design | — |
"""


def main():
    before = open(BAK, "rb").read()
    cur = open(P, "rb").read()
    assert cur == before, "the ledger changed since the round 23 backup"
    assert b"\r\n" not in cur
    with open(P, "ab") as f:
        f.write(TEXT.encode("utf-8"))
    after = open(P, "rb").read()
    assert after.startswith(before) and len(after) > len(before) and b"\r\n" not in after
    print("appended", len(after) - len(before), "bytes; old bytes unchanged:", after[:len(before)] == before)


if __name__ == "__main__":
    main()
