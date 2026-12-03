"""
Round 22: build and verify the round 22 files (reports/round_22_designs.md, section 5).

  python methods/r22_files.py build    write the four files with methods/compose.py, then verify
  python methods/r22_files.py verify   verify only
Verification: byte-for-byte rebuild with sample_submission.csv blocked, row identities against the safe pick and the
hedge, changed rows per (day, kind, camera), size of the changes, sha1. Output: reports/figures/round22_files.txt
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
OUT = os.path.join(ev.ROOT, "reports", "figures", "round22_files.txt")
NEW = ["sub_r22_fri_miss.csv", "sub_r22_sat_m.csv", "sub_r22_sat_mh_hedge.csv", "sub_r22_fri_miss_hf092.csv"]
SAFE, HEDGE, S0, P3 = "sub_r14_fri_jumua.csv", "sub_r13_nocomb_hedge.csv", "sub_r21_sat_h_hedge.csv", "probe_r21_fri_hf092.csv"


def sub(n):
    return pd.read_csv(os.path.join(K.SUB_DIR, n)).set_index("id").people


def blocked_rebuild(names):
    """Rebuild with every attempt to open sample_submission.csv turned into an error."""
    real_open = builtins.open

    def guard(f, *a, **k):
        if "sample_submission" in str(f):
            raise RuntimeError("sample_submission.csv was opened")
        return real_open(f, *a, **k)
    real_read = pd.read_csv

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
    if build:
        for n in NEW:
            path = os.path.join(K.SUB_DIR, n)
            assert not os.path.exists(path), f"{n} already exists: an upload file is never overwritten"
            K.write(n)
            say("wrote", n)
    h = K.holes().set_index("id")
    fri, sat = h.index[h.recording == K.FRI], h.index[h.recording == K.SAT]
    safe, hedge, s0, p3 = sub(SAFE), sub(HEDGE), sub(S0), sub(P3)
    F = {n: sub(n) for n in NEW}
    say("# Round 22 files")
    say("## 1. Byte-for-byte rebuild with sample_submission.csv blocked")
    for n, ok in blocked_rebuild(NEW + [SAFE, HEDGE, S0, P3]).items():
        say(f"  {n:30s} {'identical' if ok else 'DIFFERENT'}")
    say("\n## 2. Row identities")
    same = lambda a, b, idx: bool((a.reindex(idx).values == b.reindex(idx).values).all())  # noqa: E731
    f1, s1, s2, f3 = (F[n] for n in NEW)
    checks = [("F1 Saturday rows = safe pick", same(f1, safe, sat)),
              ("S1 Friday rows = safe pick", same(s1, safe, fri)),
              ("S2 Friday rows = safe pick", same(s2, safe, fri)),
              ("S2 Saturday non-missing rows = S0 (sub_r21_sat_h_hedge)", same(s2, s0, sat[(h.loc[sat, "kind"] != "missing").values])),
              ("S2 Saturday missing rows = S1", same(s2, s1, sat[(h.loc[sat, "kind"] == "missing").values])),
              ("S0 Saturday D hidden-future rows = current hedge", same(s0, hedge, sat[((h.loc[sat, "kind"] == "hidden-future") & (h.loc[sat, "unit"] == "cam_D")).values])),
              ("F3 Saturday rows = safe pick", same(f3, safe, sat)),
              ("F3 Friday missing rows = F1", same(f3, f1, fri[(h.loc[fri, "kind"] == "missing").values])),
              ("F3 Friday hidden-future rows = P3 (probe_r21_fri_hf092)", same(f3, p3, fri[(h.loc[fri, "kind"] == "hidden-future").values])),
              ("F3 Friday forecast + hidden rows = safe pick", same(f3, safe, fri[h.loc[fri, "kind"].isin(["forecast", "hidden"]).values])),
              ("forecast rows of every new file = safe pick", all(same(x, safe, h.index[h.kind == "forecast"]) for x in F.values()))]
    for lab, ok in checks:
        say(f"  {'PASS' if ok else 'FAIL'}  {lab}")
    assert all(ok for _, ok in checks)
    say("\n## 3. Rows changed vs the safe pick (more than rounding), and the size of the change")
    for n, x in F.items():
        d = (x - safe).abs()
        ch = d[d > 5e-4]
        g = h.loc[ch.index].assign(d=ch.values, lvl=safe.reindex(ch.index).values).groupby(["recording", "kind", "unit"])
        say(f"  {n}: {len(ch)} rows")
        for (r, k, u), z in g:
            say(f"      {r[4:8]} {k:14s} {u}: {len(z):3d} rows, mean |change| {z.d.mean():6.2f} people ({z.d.sum() / z.lvl.sum():.1%} of the level), "
                f"sum new / sum safe {x.reindex(z.index).sum() / safe.reindex(z.index).sum():.4f}")
    say("\n## 4. Values and hashes")
    for n in NEW + [SAFE, HEDGE, S0, P3]:
        x = sub(n)
        say(f"  {n:30s} rows {len(x)}  min {x.min():.3f}  max {x.max():.3f}  non-finite {int((~np.isfinite(x)).sum())}  "
            f"sha1 {hashlib.sha1(open(os.path.join(K.SUB_DIR, n), 'rb').read()).hexdigest()}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "build")
