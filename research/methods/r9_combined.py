"""
Round 9: each candidate part's own bench contribution (per kind, Friday and Saturday layouts), the
combined effect of the ACCEPTED parts, and the upload decision (reports/round_09_designs.md, section 2:
prepare the combined file only if the accepted parts' Saturday gain is >= 0.005 on the score and the
Friday bench is not worse). Also two post-hoc diagnostics used in the report (labelled as such).
Input: cache/r9_parts.pkl (methods/r9_bench.py). Output: reports/figures/round9_combined.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as St  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round9_combined.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def main():
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    J, D, T, FJ, MS = P["J"], P["D"], P["T"], P["FJ"], P["MS"]
    rows = []

    def add(part, kind, bench, df, new, base, w=None, accepted=False):
        for lay in ("Sat", "Fri"):
            g = df[df.layout == lay]
            ww = None if w is None else g[w].values
            r0, r1 = St.ratio(g, base, ww), St.ratio(g, new, ww)
            rows.append(dict(part=part, kind=kind, bench=bench, layout=lay, current=r0, new=r1, d_ratio=r1 - r0,
                             d_score=(r1 - r0) / 4, accepted=accepted))

    fc = lambda X: X[X.kind == "forecast"]  # noqa: E731
    hf = lambda X: X[X.kind == "hidden-future"]  # noqa: E731
    for c in ("F-LL", "F-SAT", "F-BL", "F-BLP"):
        acc = P["fc"][c]["accepted"] if c in P["fc"] else P["bl"][c]["accepted"]
        add(c, "forecast", "FBR+ (bench of record)", fc(D), c, "v2", "w", acc)
        add(c, "forecast", "T", fc(T), c, "v2", None, acc)
    for c in ("HF-LL", "HF-BL"):
        acc = P["hf"]["accepted"] if c == "HF-LL" else P["bl"][c]["accepted"]
        add(c, "hidden-future", "J (bench of record)", hf(J), c, "v2", None, acc)
        add(c, "hidden-future", "T", hf(T), c, "v2", None, acc)
    for c in ("NMF", "NMF+H6"):
        add("HD-" + c, "hidden", "J (bench of record)", FJ, c, "H6", None, P["hd"][c])
    add("M-CDH", "missing", "T (bench of record)", MS["T"], "M-CDH", "M4", None, P["m_acc"])
    add("M-CDH", "missing", "J", MS["J"], "M-CDH", "M4", None, P["m_acc"])
    R = pd.DataFrame(rows)
    say("# Round 9: each part's own bench contribution (ratio current -> new; score change = ratio change / 4)")
    for (part, kind, bench), g in R.groupby(["part", "kind", "bench"], sort=False):
        s, f = g[g.layout == "Sat"].iloc[0], g[g.layout == "Fri"].iloc[0]
        say(f"{part:8s} {kind:13s} {bench:24s} Sat {s.current:.3f}->{s.new:.3f} (score {s.d_score:+.4f})   "
            f"Fri {f.current:.3f}->{f.new:.3f} (score {f.d_score:+.4f})   {'ACCEPTED' if s.accepted else 'rejected'}")
    rec = R[R.bench.str.contains("record") & R.accepted]
    sat = rec[rec.layout == "Sat"].d_score.sum()
    fri = rec[rec.layout == "Fri"].d_score.sum()
    say(f"\nAccepted parts: {sorted(rec.part.unique())}. Combined bench change of the score: Saturday {sat:+.4f}, Friday {fri:+.4f}")
    say(f"Upload bar (Saturday gain >= 0.005 and Friday not worse): {'MET' if (-sat >= 0.005 and fri <= 0) else 'NOT met'}")
    # post-hoc diagnostic: where F-SAT gains (FBR+) and loses (T-Sat), by phase
    say("\n# Post-hoc diagnostic (not used for any decision): F-SAT vs v2 by phase on T-Sat and FBR+-Sat")
    from methods import r9_errormap as EM
    for name, X, w in (("T-Sat", fc(T)[fc(T).layout == "Sat"], None), ("FBR+-Sat", fc(D)[fc(D).layout == "Sat"], "w")):
        X = X.copy()
        tot = (np.abs(X.y - X.ref_score) * (1 if w is None else X[w])).sum()
        for ph, q in X.groupby("phase"):
            ww = None if w is None else q[w].values
            if ww is not None and ww.sum() == 0:
                continue
            e0 = (np.abs(q.y - q.v2) * (1 if w is None else q[w])).sum() / tot
            e1 = (np.abs(q.y - q["F-SAT"]) * (1 if w is None else q[w])).sum() / tot
            say(f"  {name:9s} {ph:20s} n={len(q):5d} contribution {e0:.3f} -> {e1:.3f} ({e1 - e0:+.3f})")
    R.to_csv(os.path.join(ev.ROOT, "reports", "figures", "round9_parts.csv"), index=False)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
