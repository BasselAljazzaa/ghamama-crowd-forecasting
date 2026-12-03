"""Round 9: scramble audit of the new forecast / hidden-future columns on the real test, and the check
that the refitted v2 column equals submission_v2.csv. Output: reports/figures/round9_audit.txt"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r9_models as M9  # noqa: E402

COLS = ["v2", "F-LL", "F-SAT", "HF-LL", "v2_raw", "F-LL_raw", "F-SAT_raw", "HF-LL_raw", "b"] + ["x_" + c for c in M9.LL]


def main():
    base = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_fh__real.pkl"))).set_index("id")
    lines = [f"# Round 9 scramble audit, real test: {len(base)} forecast + hidden-future holes "
             f"(forecast {int((base.kind == 'forecast').sum())}, hidden-future {int((base.kind == 'hidden-future').sum())})"]
    for mode in ("scrambled", "full"):
        p = os.path.join(ev.CACHE_DIR, f"r9_fh__real__{mode}.pkl")
        if not os.path.exists(p):
            lines.append(f"{mode}: not run")
            continue
        X = M9.finish(pd.read_pickle(p)).set_index("id").reindex(base.index)
        for c in COLS:
            a, b = base[c].to_numpy(float), X[c].to_numpy(float)
            same_nan = np.array_equal(np.isnan(a), np.isnan(b))
            d = np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0.0
            lines.append(f"{mode:9s} {c:10s} max |change| = {d:.1e}; NaN pattern unchanged: {same_nan}")
    v2f = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    d = np.abs(base.v2.round(3) - v2f.reindex(base.index))
    lines.append(f"refitted v2 (rounded to 3 decimals) vs submission_v2.csv on these holes: max |diff| = {d.max():.1e}")
    out = "\n".join(lines)
    print(out)
    with open(os.path.join(ev.ROOT, "reports", "figures", "round9_audit.txt"), "w", encoding="utf-8") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    main()
