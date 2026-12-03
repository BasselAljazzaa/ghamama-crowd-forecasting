"""Round 11, section 2.1: the corrected hidden / hidden-future references.

Run from the project root:  python methods/r11_refs.py

1. Reverse-check of the board's fallback recipe (evaluation.board_references) against
   sample_submission.csv on the real test (the sample is read ONLY here, as a check).
2. How many bench holes get a new denominator, and by how much the reference MAE moves.
3. How the earlier bench numbers move: every round 10 file and part, scored with the round 2-10
   reference ("truth": the source camera's unreleased true value) and with the corrected one
   ("fallback": the next-best released camera, as the host describes).
Output: reports/figures/round11_refs.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round11_refs.txt")
_out = []
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def table_line(name, t):
    return (f"{name:28s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:6]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))


def main():
    say("# 1. Board fallback reference vs sample_submission.csv (real test, cameras A-H)")
    say(ev.check_fallback_references().to_string())

    # --- old numbers: everything built with the round 2-10 recipe ---
    ev.HIDDEN_REF_SCORE = "truth"
    from methods import r10_files as F10
    R_old = F10.bench()
    P10 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    P9 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    # --- switch to the board recipe ---
    ev.build_folds.cache_clear()
    ev.build_testweek_folds.cache_clear()
    ev.HIDDEN_REF_SCORE = "fallback"

    say("\n# 2. Bench holes whose denominator changes (hidden + hidden-future, cameras A-H)")
    say("   old = rounds 2-10 recipe (J: source camera's truth; T: source interpolated); new = board fallback")
    old_maps = {}
    for d, dfs in (("both_weeks_jit", (P10["HJ"], P9["J"])), ("testweek", (P10["HT"], P9["T"]))):
        df = pd.concat([x[["id", "layout", "kind", "y", "ref_score"]] for x in dfs])
        old_maps[d] = df[df.kind.isin(["hidden", "hidden-future"])].drop_duplicates("id").set_index("id")
    for d, O in old_maps.items():
        O = O.copy()
        O["new"] = ev._board_ref_map().reindex(O.index).values
        for (lay, kind), g in O.groupby(["layout", "kind"]):
            ch = np.abs(g.new - g.ref_score) > 0.01
            mae_o, mae_n = np.abs(g.y - g.ref_score).mean(), np.abs(g.y - g.new).mean()
            say(f"  {d:15s} {lay} {kind:13s} holes {len(g):5d}, changed {int(ch.sum()):4d} ({ch.mean():.0%}); "
                f"reference MAE {mae_o:.2f} -> {mae_n:.2f} ({mae_n / mae_o - 1:+.1%})")

    say("\n# 3. Earlier bench numbers: round 2-10 reference -> corrected reference")
    say("file / part                  | score Fri / Sat / All | per kind Fri / Sat")
    for n, r in R_old.items():
        h_new = ev.rescore(r.holes)
        t_old, t_new = r.table, ev.score_table(h_new)
        say(table_line(n + " (old)", t_old))
        say(table_line(n + " (new)", t_new))
        d = t_new - t_old
        say(f"{'   change':28s} | {d.loc['Fri', 'score']:+.4f} / {d.loc['Sat', 'score']:+.4f} / {d.loc['All', 'score']:+.4f} | "
            + " ".join(f"{k[:6]} {d.loc['Fri', k]:+.3f}/{d.loc['Sat', k]:+.3f}" for k in ev.KINDS)
            + f"   (rescored {h_new.attrs['n_rescored']}, not found {h_new.attrs['n_missing']})")

    say("\n# 4. Hidden parts (round 10 cache), ratio old -> new; J = both_weeks_jit, T = test-week bench")
    for code, key, cols in (("J", "HJ", ["H6", "NMF", "LV-CL"]), ("T", "HT", ["H6", "NMF", "LV-CL"])):
        df = P10[key]
        df = df[df.kind == "hidden"]
        dn = ev.rescore(df)
        for c in cols + ["reference"]:
            line = []
            for lay in ("Fri", "Sat"):
                g, gn = df[df.layout == lay], dn[dn.layout == lay]
                if not len(g):
                    continue
                o = np.abs(g.y - g[c]).mean() / np.abs(g.y - g.ref_score).mean()
                nw = np.abs(gn.y - gn[c]).mean() / np.abs(gn.y - gn.ref_score).mean()
                ch = (np.abs(gn.ref_score.values - g.ref_score.values) > 0.01).mean()
                line.append(f"{lay} {o:.3f} -> {nw:.3f} ({ch:.0%} of holes changed)")
            say(f"  {code} hidden {c:10s}: " + " | ".join(line))
    for code in ("J", "T"):
        df = P9[code]
        df = df[df.kind == "hidden-future"]
        dn = ev.rescore(df)
        line = []
        for lay in ("Fri", "Sat"):
            g, gn = df[df.layout == lay], dn[dn.layout == lay]
            o = np.abs(g.y - g.v2).mean() / np.abs(g.y - g.ref_score).mean()
            nw = np.abs(gn.y - gn.v2).mean() / np.abs(gn.y - gn.ref_score).mean()
            ch = (np.abs(gn.ref_score.values - g.ref_score.values) > 0.01).mean()
            line.append(f"{lay} {o:.3f} -> {nw:.3f} ({ch:.0%} changed)")
        say(f"  {code} hidden-future v2   : " + " | ".join(line))

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")


if __name__ == "__main__":
    main()
