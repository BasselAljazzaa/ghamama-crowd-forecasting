"""
Round 19: rebuild the round 19 files with sample_submission.csv made unreadable (any open() of it raises), and compare
byte for byte with the files on disk. The data file itself is not touched.
"""
from __future__ import annotations

import builtins
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_real_open = builtins.open
_real_io_open = io.open


def _guard(file, *a, **k):
    if "sample_submission" in str(file):
        raise PermissionError("sample_submission.csv is blocked in this check")
    return _real_open(file, *a, **k)


builtins.open = _guard
io.open = _guard
import pandas as pd  # noqa: E402

_real_read_csv = pd.read_csv


def _guard_csv(path, *a, **k):
    if "sample_submission" in str(path):
        raise PermissionError("sample_submission.csv is blocked in this check")
    return _real_read_csv(path, *a, **k)


pd.read_csv = _guard_csv
from methods import compose as CP  # noqa: E402

for n in ("sub_r19_fri_cum.csv", "sub_r19_fri_hid.csv", "probe_r19_fri_g.csv"):
    new = CP.to_csv_bytes(CP.compose(CP.SPECS[n]))
    old = _real_open(os.path.join(CP.SUB_DIR, n), "rb").read()
    print(n, "byte-identical with the sample blocked:", new == old)
