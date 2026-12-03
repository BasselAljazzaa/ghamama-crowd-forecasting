"""
WITHDRAWN (reports/round_23_designs.md, amendment 1): the file this script built was withdrawn after the board rejected
round 19's hidden design (sub_r19_fri_cum.csv = 0.748). The compose.py patch it needs (tmp/r23/patch_compose.py) was
rolled back, so this script no longer runs; it is kept as the record of how reports/figures/round23_files.txt was made.

Round 23: build and verify the round 23 file (reports/round_23_designs.md, section 5).

  python methods/r23_files.py build    write sub_r23_fri_hid15.csv with methods/compose.py, then verify
  python methods/r23_files.py verify   verify only
Verification: byte-for-byte rebuild with sample_submission.csv blocked; Saturday lines byte-identical to
sub_r22_sat_m.csv; Friday lines of every kind but hidden byte-identical to sub_r22_fri_miss.csv (so no forecast or
hidden-future row changes: nothing to audit for causality); sums of the Friday B/G hidden rows inside / outside the
Jumu'ah window kept; size of the change; sha1. Output: reports/figures/round23_files.txt
"""
from __future__ import annotations

import builtins
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
from methods import compose as K  # noqa: E402

ev = C.ev
OUT = os.path.join(ev.ROOT, "reports", "figures", "round23_files.txt")
NEW = "sub_r23_fri_hid15.csv"
BASE_FRI, BASE_SAT, R19 = "sub_r22_fri_miss.csv", "sub_r22_sat_m.csv", "sub_r19_fri_hid.csv"


def sub(n):
    return pd.read_csv(os.path.join(K.SUB_DIR, n)).set_index("id").people


def lines_by_id(n):
    with open(os.path.join(K.SUB_DIR, n), "rb") as f:
        raw = f.read().split(b"\n")
    return {ln.split(b",")[0].decode(): ln for ln in raw[1:] if ln}


def blocked_rebuild(names):
    """Rebuild with every attempt to open sample_submission.csv turned into an error."""
    real_open, real_read = builtins.open, pd.read_csv

    def guard(f, *a, **k):
        if "sample_submission" in str(f):
            raise RuntimeError("sample_submission.csv was opened")
        return real_open(f, *a, **k)

    def guard_read(f, *a, **k):
        if "sample_submission" in str(f):
            raise RuntimeError("sample_submission.csv was read")
        return real_read(f, *a, **k)
    builtins.open, pd.read_csv = guard, guard_read
    try:
        K._cache.clear()
        return {n: K.to_csv_bytes(K.compose(K.SPECS[n])) == real_open(os.path.join(K.SUB_DIR, n), "rb").read() for n in names}
    finally:
        builtins.open, pd.read_csv = real_open, real_read


def main(build: bool):
    lines = []
    say = C.say_to(lines)
    path = os.path.join(K.SUB_DIR, NEW)
    if build:
        assert not os.path.exists(path), f"{NEW} already exists: an upload file is never overwritten"
        K.write(NEW)
        say("wrote", NEW)
    h = K.holes().set_index("id")
    fri, sat = h.index[h.recording == K.FRI], h.index[h.recording == K.SAT]
    say("# Round 23 file: " + NEW)
    say("## 1. Byte-for-byte rebuild with sample_submission.csv blocked")
    for n, ok in blocked_rebuild([NEW, BASE_FRI, BASE_SAT, R19]).items():
        say(f"  {n:28s} {'identical' if ok else 'DIFFERENT'}")
    say("\n## 2. Row identities (raw lines of the files)")
    L, LF, LS = lines_by_id(NEW), lines_by_id(BASE_FRI), lines_by_id(BASE_SAT)
    hid_fri = [i for i in fri if h.loc[i, "kind"] == "hidden"]
    other_fri = [i for i in fri if h.loc[i, "kind"] != "hidden"]
    diff_fri = [i for i in fri if L[i] != LF[i]]
    checks = [(f"all {len(sat)} Saturday lines byte-identical to {BASE_SAT}", all(L[i] == LS[i] for i in sat)),
              (f"all {len(other_fri)} Friday forecast / hidden-future / missing lines byte-identical to {BASE_FRI}", all(L[i] == LF[i] for i in other_fri)),
              ("every changed Friday line is a hidden row of cam_B or cam_G", set(h.loc[diff_fri, "kind"]) == {"hidden"} and set(h.loc[diff_fri, "unit"]) <= {"cam_B", "cam_G"}),
              ("4,457 ids in test.csv order, finite, non-negative", list(L) == list(h.index) and len(L) == 4457)]
    for lab, ok in checks:
        say(f"  {'PASS' if ok else 'FAIL'}  {lab}")
    assert all(ok for _, ok in checks)
    say(f"  changed lines: {len(diff_fri)} of {len(hid_fri)} Friday hidden rows")
    new, base, r19 = sub(NEW), sub(BASE_FRI), sub(R19)
    assert np.isfinite(new.values).all() and (new.values >= 0).all()
    say("\n## 3. The change (Friday hidden rows; base = " + BASE_FRI + ")")
    dh = ev.prayer_times("2026-09-18")["dhuhr"]
    for u in ("cam_B", "cam_G"):
        g = h.loc[hid_fri]
        g = g[g.unit == u]
        i = g.index
        inw = ((g.minute_of_day >= dh - 90) & (g.minute_of_day < dh + 90)).values
        d = (new.reindex(i) - base.reindex(i)).abs()
        say(f"  {u}: {len(i)} rows, mean |change| {d.mean():.2f} people ({d.sum() / base.reindex(i).sum():.1%} of the level), largest {d.max():.2f}; "
            f"sum new / sum base inside the Jumu'ah window {new.reindex(i[inw]).sum() / base.reindex(i[inw]).sum():.4f}, outside "
            f"{new.reindex(i[~inw]).sum() / base.reindex(i[~inw]).sum():.4f}; mean |new - round 19's 9-minute version| "
            f"{(new.reindex(i) - r19.reindex(i)).abs().mean():.2f}")
        # roughness: mean absolute minute-to-minute step inside runs of consecutive minutes
        m = g.minute_of_day.values.astype(int)
        o = np.argsort(m)
        step = np.diff(m[o]) == 1
        rough = lambda s: float(np.abs(np.diff(s.reindex(i).values[o]))[step].mean())  # noqa: E731
        say(f"       mean minute-to-minute step: base {rough(base):.2f}, round 19 (9 min) {rough(r19):.2f}, new (15 min) {rough(new):.2f} people")
    say("\n## 4. Forward rows")
    fwd = h.index[h.kind.isin(["forecast", "hidden-future"])]
    say(f"  forecast and hidden-future lines identical to {BASE_FRI} (Friday) / {BASE_SAT} (Saturday): "
        f"{all(L[i] == (LF[i] if h.loc[i, 'recording'] == K.FRI else LS[i]) for i in fwd)} ({len(fwd)} rows) -> no causality question arises")
    say("\n## 5. Values and hashes")
    for n in (NEW, BASE_FRI, BASE_SAT):
        x = sub(n)
        say(f"  {n:28s} rows {len(x)}  min {x.min():.3f}  max {x.max():.3f}  non-finite {int((~np.isfinite(x)).sum())}  "
            f"sha1 {hashlib.sha1(open(os.path.join(K.SUB_DIR, n), 'rb').read()).hexdigest()}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "build")
