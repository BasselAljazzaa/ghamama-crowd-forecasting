# v2 reference code (not uploaded yet)

v1 plus prayer-time alignment. Rerunning it reproduces submission_v2.csv byte for byte.
Differences from v1:
- prayer.py computes Madinah prayer times from solar formulas; lib.py shifts each day's
  time-of-day profiles so prayers line up across days (ALIGN=1, default) and adds
  minutes-to-each-prayer features (d_dhuhr, d_asr, d_maghrib, d_isha).
- Blend with the reference: forecast 0.8, hidden 0.6, hidden-future 0.8, missing 0.8.
- Model sizes (rounds): forecast 500, hidden-future 150, hidden 150, missing 400.
- lib.py also contains reference-camera features (l_ref ...); with HBASE=pa (default) the hidden
  models still use the time-of-day profile as their base, as in v1.

Run (Python 3.10+, pip install lightgbm pandas numpy):
    set MADINAH_DATA=path\to\data
    python build.py            # training examples -> cache_*.pkl
    python make_submission.py  # trains, leakage audit, writes submission_v2.csv
