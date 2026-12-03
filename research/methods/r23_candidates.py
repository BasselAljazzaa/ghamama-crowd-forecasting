"""Round 23: insert the "Round 23 update" section into submissions/final_candidates.md above the round 22 section.
Byte-level insert: the file's CRLF line ends are kept and every old byte stays (checked against cache/r23/)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "submissions", "final_candidates.md")
BAK = os.path.join(ROOT, "cache", "r23", "final_candidates_before.bak")

TEXT = """# Round 23 update (2026-11-12)

- **Board since round 22:** `sub_r22_fri_miss.csv` = **0.724** (best public file). `sub_r22_sat_m.csv` and
  `sub_r22_sat_mh_hedge.csv` = 0.734 each, as required. `probe_r21_fri_hf092.csv` = 0.739 (the hidden-future level
  × 0.92 lost 0.020). **`sub_r19_fri_cum.csv` = 0.748**: round 19's Friday hidden design (two block levels averaged +
  9-minute smoothing) and its hidden-future 20% reference mix lost 0.056 together on the two ratios.
- **Final pair: unchanged.** `sub_r22_sat_m.csv` + `sub_r22_sat_mh_hedge.csv`. Round 23 touched no Saturday row.
- **Round 23 proposes no upload.** No change reached the bar of the offline rule (at least −0.04 on the kind's
  test-week bench). Details: `reports/round_23_report.md`.
- **Do not upload** (all are built on what the board rejected in `sub_r19_fri_cum.csv`): `sub_r19_fri_hid.csv`,
  `probe_r19_fri_g.csv`, `sub_r20_fri_on19.csv`. Also not to be uploaded: `sub_r22_fri_miss_hf092.csv` (its
  hidden-future part is the probe that scored 0.739).
- **Withdrawn in round 23:** `sub_r23_fri_hid15.csv` (round 19's hidden design with a 15-minute smoothing; test-week
  bench −0.037, bar −0.040). It was built on Nov 11 before the 0.748 result was known, never logged and never
  uploaded. It is no longer in `submissions/`; a copy is in `cache/r23/`. `compose.py --check`: 39 / 39.
- **Best public file stays `sub_r22_fri_miss.csv` (0.724).** It is a Friday display file, never a final pick.

---

"""


def main():
    before = open(BAK, "rb").read()
    cur = open(P, "rb").read()
    assert cur == before, "final_candidates.md changed since the round 23 backup"
    mark = b"# Round 22 update"
    assert cur.count(mark) == 1
    k = cur.index(mark)
    assert cur[k - 9:k] == b"\r\n---\r\n\r\n", cur[k - 9:k]
    new = TEXT.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    out = cur[:k] + new + cur[k:]
    with open(P, "wb") as f:
        f.write(out)
    chk = open(P, "rb").read()
    assert chk[:k] == before[:k] and chk[k + len(new):] == before[k:] and chk.count(b"\r\n") == chk.count(b"\n")
    print("inserted", len(new), "bytes at", k, "; old bytes unchanged before and after; CRLF kept")


if __name__ == "__main__":
    main()
