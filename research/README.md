# Research archive

This folder is the working archive of the competition, kept as it was. It is **not** meant to run as is.

The scripts expect the original project layout:
- `data/`, holding the competition CSV files;
- `cache/` and `tmp/` folders;
- earlier submission files in `submissions/`.

None of these are included. The clean, runnable solution is in `../solution/`.

| path | content |
|---|---|
| `methods/` | The experiment scripts, named by round (`r27_*.py` belongs to round 27). |
| `evaluation.py`, `baselines.py` | The local test harness: it applies the real test layouts to the training days, and holds the reference and starter methods. |
| `fresh/` | The second, independent model used for Saturday camera D's minute pattern. |
| `fresh_reanalysis/` | A re-analysis started from a clean copy, deliberately ignoring the earlier rounds. It found HF-OG (0.702 → 0.696). |
| `prediction_log.csv` | Every file built. Each row was logged before upload, with its expected score and decision rule, and later the board result. |

