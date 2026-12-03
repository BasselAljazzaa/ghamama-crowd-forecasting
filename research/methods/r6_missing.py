"""Round 6, task C: score the pre-registered missing candidates (reports/round_06_designs.md).

Run from the project root:  python methods/r6_missing.py
Writes reports/figures/round6_missing.txt; caches cache/miss6_<method>__<design>__fold_full__s0.pkl.
Every candidate is spliced into v2 (v2's predictions for the other kinds), so only missing moves.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import missing as M  # noqa: E402
from methods import r4_evidence as R4  # noqa: E402
from methods.missing_r6 import MissingR6  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round6_missing.txt")
DESIGNS = ("testweek", "both_weeks_jit")
TAG = {("testweek", "Sat"): "T-Sat", ("testweek", "Fri"): "T-Fri",
       ("both_weeks_jit", "Sat"): "J-Sat", ("both_weeks_jit", "Fri"): "J-Fri"}
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def cached(name):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, name))


def blend(res_a, res_b, w=0.5):
    h = res_a.holes.copy()
    b = res_b.holes.set_index("id").pred.reindex(h.id).values
    m = (h.kind == "missing").values
    h.loc[m, "pred"] = w * h.pred[m].values + (1 - w) * b[m]
    return ev.Result(ev.score_table(h), h, res_a.design, 0, res_a.ref_mode)


def results(design):
    v2 = cached(f"v2__{design}__fold_full__s0.pkl")
    R = {"M0 v2": v2, "M1 group": M.splice(v2, cached(f"miss_group__{design}__fold_full__s0.pkl")),
         "interp": M.splice(v2, cached(f"miss_interp__{design}__fold_full__s0.pkl"))}
    for tag, meth in (("M2 crowd", "crowd"), ("M3 prayer", "prayer"), ("M3b prayer_loo (post-hoc fix)", "prayer_loo")):
        t0 = time.time()
        r = ev.evaluate(lambda s, m=meth: MissingR6(m, seed=s), design=design, cache_key=f"miss6_{meth}")
        R[tag] = M.splice(v2, r)
        say(f"  ({design}: {tag} in {time.time() - t0:.0f} s)")
    R["M4 v2+group"] = blend(R["M0 v2"], R["M1 group"])
    return R


def per_camera(res, base, lay):
    h = res.holes
    h = h[(h.kind == "missing") & (h.layout == lay)]
    b = base.holes.set_index("id").pred.reindex(h.id).values
    tot = np.abs(h.y - h.ref_score).sum()
    cells = []
    for u, g in h.assign(b=b).groupby("unit"):
        re = np.abs(g.y - g.ref_score).sum()
        cells.append(f"{u[-1]} {np.abs(g.y - g.pred).sum() / re:.2f}({np.abs(g.y - g.b).sum() / re:.2f}, share {re / tot:.2f})")
    return " ".join(cells)


def main():
    R = {d: results(d) for d in DESIGNS}
    # M5: 50/50 v2 + the better of M2 / M3 on T-Sat (decided by the pre-registered rule)
    sat = {k: R4.ratio_stats(R["testweek"][k], "missing", "Sat")[0] for k in ("M2 crowd", "M3 prayer")}
    best = min(sat, key=sat.get)
    for d in DESIGNS:
        R[d]["M5 v2+" + best.split()[1]] = blend(R[d]["M0 v2"], R[d][best])
    say(f"M5 uses {best} (T-Sat: M2 {sat['M2 crowd']:.3f}, M3 {sat['M3 prayer']:.3f})")

    say("\n# Missing ratio and paired difference vs v2 (diff ± std, P(better)); veto = P < 0.20 or diff > 2 std")
    say("candidate | " + " | ".join(f"{TAG[(d, l)]}" for d in DESIGNS for l in ("Sat", "Fri")) + " | cond.2 | veto")
    names = list(R["testweek"])
    rows = []
    for n in names:
        cells, veto = [], False
        for d in DESIGNS:
            for lay in ("Sat", "Fri"):
                r = R4.ratio_stats(R[d][n], "missing", lay)[0]
                if n == "M0 v2":
                    cells.append(f"{r:.3f}")
                    continue
                dd = R4.paired(R[d][n], R[d]["M0 v2"], "missing", lay)
                veto |= (dd[2] < 0.20) or (dd[0] > 2 * dd[1])
                cells.append(f"{r:.3f} ({dd[0]:+.3f} ± {dd[1]:.3f}, P={dd[2]:.2f})")
        c2 = n != "M0 v2" and R4.ratio_stats(R["testweek"][n], "missing", "Sat")[0] < R4.ratio_stats(R["testweek"]["M0 v2"], "missing", "Sat")[0]
        rows.append((n, c2, veto))
        say(f"{n} | " + " | ".join(cells) + f" | {'yes' if c2 else 'no'} | {'VETO' if veto else '-'}")

    say("\n# Per camera: candidate ratio (v2's ratio, share of the reference error)")
    for d in DESIGNS:
        for lay in ("Sat", "Fri"):
            for n in names:
                if n == "M0 v2":
                    continue
                say(f"{TAG[(d, lay)]} {n}: {per_camera(R[d][n], R[d]['M0 v2'], lay)}")

    say("\n# Fitted strengths on the real test (all allowed data)")
    real = ev.real_fold()
    for meth in ("crowd", "prayer"):
        a = MissingR6(meth).fit(real.train)
        b = a.beta_crowd if meth == "crowd" else a.beta_prayer
        say(f"{meth}: " + ", ".join(f"{u[-1]} {v:.2f}" for u, v in sorted(b.items()) if u in ev.SCORED_UNITS))
        if meth == "crowd":
            say("group betas: " + ", ".join(f"{u[-1]}<-{c[-1]} {v:.2f}" for (u, c), v in sorted(a.beta.items())
                                           if u in ev.SCORED_UNITS))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")
    pd.to_pickle(R, os.path.join(ev.CACHE_DIR, "r6_missing.pkl"))


if __name__ == "__main__":
    main()
