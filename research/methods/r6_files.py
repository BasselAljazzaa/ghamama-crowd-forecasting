"""Round 6: build, check and log the round 6 upload files (BEFORE upload).

Run from the project root:  python methods/r6_files.py [--log]
Writes the files with methods/compose.py, validates them, audits the causal Saturday D
hidden-future factor, computes bench predictions (design "recommended"), and writes
reports/figures/round6_files.txt. With --log, appends the rows to submissions/prediction_log.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402
from methods import r6_bench_files as BF  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round6_files.txt")
NEW = ("sub_r6_safe_m4.csv", "sub_r6_hedge_m4.csv", "sub_r6_hedge.csv")
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def audit_causal(rng_seed=0):
    """The hidden-future factor of each `now` must not change when Saturday's rows after `now`
    are scrambled (x U(0.2, 5), 10% removed) or left in place."""
    rng = np.random.default_rng(rng_seed)
    adj = C.ADJ_SAT_D_CAUSAL[1]

    def scrambled(Vs, now):
        V = Vs.copy()
        tail = V[now + 1:]
        tail *= rng.uniform(0.2, 5, tail.shape)
        tail[rng.random(tail.shape) < 0.1] = np.nan
        V[now + 1:] = tail
        return V

    def untruncated(Vs, now):
        return Vs.copy()

    base = adj.factors()
    a = adj.factors(view_fn=scrambled)
    b = adj.factors(view_fn=untruncated)
    return (max(abs(base[k] - a[k]) for k in base), max(abs(base[k] - b[k]) for k in base))


def bench():
    Rb, logs, v2tw = BF.load()
    R6 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r6_missing.pkl"))
    m4tw = R6["testweek"]["M4 v2+group"]
    safe_bw, _ = BF.build(Rb, logs, "recipe")
    hedge_bw, _ = BF.build(Rb, logs, "recipe", "recipe")

    def rec(res_bw, miss):
        return ev.combine_kinds({"forecast": v2tw, "missing": miss, "hidden": res_bw, "hidden-future": res_bw},
                                "recommended")
    return {"sub_r5_h6_friB.csv": rec(safe_bw, v2tw), "sub_r6_safe_m4.csv": rec(safe_bw, m4tw),
            "sub_r6_hedge_m4.csv": rec(hedge_bw, m4tw), "sub_r6_hedge.csv": rec(hedge_bw, v2tw)}


def main(log=False):
    v2 = C.source("v2")
    safe = C.compose(C.SPECS["sub_r5_h6_friB.csv"])
    for n in NEW:
        path = C.write(n)
        s = pd.read_csv(path).set_index("id").people
        C.validate(s)
        say(f"wrote {n}: {C.SPECS[n].purpose}")
        say("  rows changed vs v2: " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in C.changed_rows(s, v2).items()))
        say("  rows changed vs safe (sub_r5_h6_friB): " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}"
                                                                  for k, v in C.changed_rows(s, safe).items()))
    say("\nbyte-for-byte rebuild check:\n" + C.check().to_string(index=False))
    f = C.ADJ_SAT_D_CAUSAL[1].factors()
    say("\nSaturday D hidden-future factors per now (causal): " + ", ".join(f"{k}: {v:.3f}" for k, v in f.items()))
    a, b = audit_causal()
    say(f"audit of those factors: max change with Saturday scrambled after now {a:.2e}; with the untruncated view {b:.2e}")

    R = bench()
    say("\n# Bench predictions (design recommended): score Fri / Sat / All | missing Fri / Sat")
    for n, r in R.items():
        t = r.table
        say(f"{n:24s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            f"missing {t.loc['Fri', 'missing']:.3f} / {t.loc['Sat', 'missing']:.3f} | hidden Sat {t.loc['Sat', 'hidden']:.3f} "
            f"| h-future Sat {t.loc['Sat', 'hidden-future']:.3f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "sub_r6_safe_m4.csv": "ROUND 6: sub_r5_h6_friB + missing M4 (50/50 v2 + group) on both days; logged BEFORE upload; "
                                  "(score - score of sub_r5_h6_friB) x 4 = change in Friday missing ratio vs v2's missing; "
                                  "design recommended (missing from test week)",
            "sub_r6_hedge_m4.csv": "ROUND 6: sub_r6_safe_m4 + Saturday D hedge (hidden: mean = v2 x 1.07 with H6 shape; hidden-future: "
                                   "causal per-cycle growth factor 1.03-1.09, rows up to now only); Saturday-only change, public "
                                   "should equal sub_r6_safe_m4; logged BEFORE upload; bench uses the recipe replay",
            "sub_r6_hedge.csv": "ROUND 6: sub_r5_h6_friB + the same Saturday D hedge (no M4): fallback hedge if the board "
                                "contradicts M4; public should equal sub_r5_h6_friB; logged BEFORE upload",
        }
        for n in NEW:
            ev.log_prediction(n, R[n], note=notes[n])
        print("logged", len(NEW), "rows")


if __name__ == "__main__":
    main("--log" in sys.argv)
