"""
Round 8, diagnosis AFTER scoring (nothing here selects a method): where do the forecast differences
come from? Splits the J bench by training richness (targets Sep 11/12 learn from the partial Sep 4/5
days; targets Sep 4/5 learn from the full Sep 11/12 days, as the real test does) and by phase bin.
Output: reports/figures/round8_diagnose.txt
"""
import io, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as St  # noqa: E402

_buf = io.StringIO()
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _buf.write(s + "\n")

J = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r8_fc__both_weeks_jit.pkl"))
T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r8_fc__testweek.pkl"))
J["w"] = St.fb_weights(J)
J["HY-L+v2"] = 0.5 * J["HY-L"] + 0.5 * J.v2
T["HY-L+v2"] = 0.5 * T["HY-L"] + 0.5 * T.v2
J["train"] = np.where(J.day.isin(["2026-09-11", "2026-09-12"]), "sparse (Sep 4/5 partial)", "rich (Sep 11/12 full)")
say("=== Forecast differences vs v2 by training richness (J raw ratio; paired diff ± std, P(better)) ===")
for (lay, tr), g in J.groupby(["layout", "train"]):
    say(f"{lay} {tr:26s} n={len(g):5d} v2 {St.ratio(g, 'v2'):.3f}  " + "  ".join(
        f"{c} {St.fmt(St.paired(g, c, 'v2'))}" for c in ("v2+FX", "HY-L+v2")))
for lay, g in T.groupby("layout"):
    say(f"{lay} T (test week, rich)            n={len(g):5d} v2 {St.ratio(g, 'v2'):.3f}  " + "  ".join(
        f"{c} {St.fmt(St.paired(g, c, 'v2'))}" for c in ("v2+FX", "HY-L+v2")))
say("\n=== v2 by phase bin and training richness, Saturday layout (ratio; share of the reference error) ===")
g = J[J.layout == "Sat"].copy(); g["bin"] = St.phase_bin(g)
for (tr, b), q in g.groupby(["train", "bin"]):
    say(f"  {tr:26s} {b:10s} n={len(q):5d} share {np.abs(q.y - q.ref_score).sum() / np.abs(g.y - g.ref_score)[g.train == tr].sum():.2f}  v2 {St.ratio(q, 'v2'):.3f}  v2+FX {St.ratio(q, 'v2+FX'):.3f}")
gT = T[T.layout == "Sat"].copy(); gT["bin"] = St.phase_bin(gT)
for b, q in gT.groupby("bin"):
    say(f"  T-Sat {b:10s} n={len(q):5d} v2 {St.ratio(q, 'v2'):.3f}  v2+FX {St.ratio(q, 'v2+FX'):.3f}")
say("\n=== Saturday v2 forecast estimates by bench ===")
for name, q, w in (("FB (J post-stratified)", J[J.layout == "Sat"], J.w[J.layout == "Sat"]),
                   ("J, rich-training targets only (Sep 5)", J[(J.layout == "Sat") & (J.train.str.startswith("rich"))], None),
                   ("J, sparse-training target (Sep 12)", J[(J.layout == "Sat") & (J.train.str.startswith("sparse"))], None),
                   ("T (test week, mid-block)", T[T.layout == "Sat"], None)):
    say(f"  {name:42s} v2 {St.ratio(q, 'v2', w):.3f}")
with open(os.path.join(ev.ROOT, "reports", "figures", "round8_diagnose.txt"), "w", encoding="utf-8") as f:
    f.write(_buf.getvalue())
