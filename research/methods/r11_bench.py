"""Round 11: score every foundation-model design against the current parts, apply the pre-registered
conditions and vetoes, and fit / confirm the per-kind stacks (reports/round_11_designs.md, section 3).

Run from the project root (plain project Python is enough; it reads cached predictions only):
    python methods/r11_bench.py
Inputs : cache/r11_fm__{J,T,D}.pkl (methods/r11_fm.py), cache/r9_parts.pkl (v2 forecast / hidden-future,
         missing M-CDH), cache/r10_parts.pkl (hidden H6 and LV-CL).
Output : reports/figures/round11_numbers.txt, cache/r11_bench.pkl (merged tables + stack weights).
All ratios use the corrected (round 11) board references: the FM tables are built with them, and every
merged table takes its ref_score from the FM table.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round11_numbers.txt")
PARTS = os.path.join(ev.CACHE_DIR, "r11_bench.pkl")
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def load_fm(b, extra=()):
    p = os.path.join(ev.CACHE_DIR, f"r11_fm__{b}.pkl")
    df = pd.read_pickle(p) if os.path.exists(p) else None
    for e in extra:                      # later design files (same holes, more columns)
        q = os.path.join(ev.CACHE_DIR, f"r11_fm{e}__{b}.pkl")
        if df is not None and os.path.exists(q):
            d2 = pd.read_pickle(q).set_index("id")
            for c in d2.columns:
                if c.startswith(("FM", "FT")) and c not in df:
                    df[c] = d2[c].reindex(df.id).values
    return df


def attach(df, src, col, name):
    """df[name] = src[col] by id (src from an older cache, with the round 2-10 references)."""
    s = src.drop_duplicates("id").set_index("id")[col]
    df[name] = s.reindex(df.id).values
    return df


def merged():
    P9 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    P10 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    M = {}
    for b in ("J", "T", "D"):
        df = load_fm(b, extra=(2, 3))
        if df is None:
            continue
        old = {"J": P9["J"], "T": P9["T"], "D": P9["D"]}[b]
        df = attach(df, old, "v2", "v2")
        if b in ("J", "T"):
            df = attach(df, P9["MS"][b], "M-CDH", "M-CDH")
            hp = P10["HJ" if b == "J" else "HT"]
            df = attach(df, hp, "H6", "H6")
            df = attach(df, hp, "LV-CL", "LV-CL")
            hid = df.kind == "hidden"
            # current hidden part: LV-CL for cam_D (as the file's Saturday D), H6 for B and G
            df["cur_h"] = np.where(df.unit == "cam_D", df["LV-CL"], df["H6"])
            df.loc[~hid, "cur_h"] = np.nan
        df["cur"] = np.nan
        df.loc[df.kind == "forecast", "cur"] = df.v2
        df.loc[df.kind == "hidden-future", "cur"] = df.v2
        if "M-CDH" in df:
            df.loc[df.kind == "missing", "cur"] = df["M-CDH"]
            df.loc[df.kind == "hidden", "cur"] = df.cur_h
        M[b] = df
    return M


def sel(M, b, kind, lay):
    df = M.get(b)
    if df is None:
        return None
    g = df[(df.kind == kind) & (df.layout == lay)]
    return g if len(g) else None


def fill(g, col):
    """A design's prediction, with the reference where it has none (counted)."""
    v = g[col].astype(float)
    return v.where(np.isfinite(v), g.reference), float((~np.isfinite(g[col].astype(float))).mean())


def ratio_line(M, kind, cols, benches):
    say(f"\n## {kind}: ratio per bench (share filled with the reference in brackets when > 0)")
    say(f"{'design':10s} " + " ".join(f"{b + '-' + l:>14s}" for b, l in benches))
    for c in cols:
        cells = []
        for b, lay in benches:
            g = sel(M, b, kind, lay)
            if g is None or c not in g or g[c].isna().all():
                cells.append(f"{'—':>14s}")
                continue
            v, miss = fill(g, c)
            r = np.abs(g.y - v).sum() / np.abs(g.y - g.ref_score).sum()
            cells.append(f"{r:8.3f}" + (f" ({miss:.0%})" if miss > 0.005 else "      "))
        say(f"{c:10s} " + " ".join(cells))


def paired(g, a, b):
    g = g.copy()
    g["_a"], _ = fill(g, a)
    g["_b"], _ = fill(g, b)
    return S.paired(g, "_a", "_b")


def verdict(M, kind, cand, base, cond, veto):
    """cond / veto: lists of (bench, layout)."""
    res = {}
    for b, lay in cond + veto:
        g = sel(M, b, kind, lay)
        if g is None or cand not in g or g[cand].isna().all():
            res[(b, lay)] = None
            continue
        res[(b, lay)] = paired(g, cand, base)
    ok_c = all(res[x] is not None and res[x][1] < 0 for x in cond)
    harm = [x for x in veto if res[x] is not None and S.harm(res[x])]
    acc = ok_c and not harm
    cells = " | ".join(f"{b}-{l} " + (S.fmt(res[(b, l)]) if res[(b, l)] else "—") for b, l in cond + veto)
    say(f"  {cand:10s} vs {base:6s}: {cells}  -> {'ACCEPTED' if acc else 'rejected'}"
        + (f" (harm: {', '.join(b + '-' + l for b, l in harm)})" if harm else ""))
    return acc, res


# ---------------------------------------------------------------------------------------------
# Stacking (least squares on the simplex, round 8 rule)
# ---------------------------------------------------------------------------------------------
def simplex_grid(k, step=0.05):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)]) / n


def fit_stack(g, cols, loss="ls"):
    X = np.column_stack([fill(g, c)[0].values for c in cols])
    y = g.y.values
    best = None
    for w in simplex_grid(len(cols)):
        e = y - X @ w
        L = (e ** 2).sum() if loss == "ls" else np.abs(e).sum()
        if best is None or L < best[0]:
            best = (L, w)
    return best[1]


def apply_stack(g, cols, w):
    X = np.column_stack([fill(g, c)[0].values for c in cols])
    return X @ w


def stack_block(M, kind, cols, fit_on, confirm, veto, base="cur"):
    """fit_on: list of (bench, layout) pooled; confirm / veto: lists of (bench, layout)."""
    G = [sel(M, b, kind, l) for b, l in fit_on]
    G = pd.concat([g for g in G if g is not None])
    w = fit_stack(G, cols)
    w1 = fit_stack(G, cols, loss="l1")
    name = {"forecast": "STK-F", "missing": "STK-M", "hidden": "STK-H", "hidden-future": "STK-HF"}[kind]
    for df in M.values():
        m = (df.kind == kind).values
        if all(c in df for c in cols):
            sub = df[m]
            df.loc[m, name] = apply_stack(sub, cols, w)
    say(f"\n  stack {name} = " + " + ".join(f"{x:.2f} x {c}" for x, c in zip(w, cols))
        + f"   (fitted on {', '.join(b + '-' + l for b, l in fit_on)}; L1 fit: "
        + " + ".join(f"{x:.2f}" for x in w1) + ")")
    for b, l in confirm:
        g = sel(M, b, kind, l)
        if g is not None:
            wc = fit_stack(g, cols)
            say(f"    weights refitted on the confirmation {b}-{l}: " + " + ".join(f"{x:.2f}" for x in wc))
    acc, res = verdict(M, kind, name, base, confirm, veto)
    return name, w, acc, res


def main():
    M = merged()
    for b, df in M.items():
        say(f"bench {b}: {len(df)} holes; columns " + ", ".join(c for c in df.columns if c.startswith(("FM", "FT", "v2", "M-", "H6", "LV"))))
    fc_cols = ["v2"] + [c for c in M["J"].columns if c.startswith(("FM0-F", "FM-F", "FT-F"))]
    ms_cols = ["M-CDH"] + [c for c in M["J"].columns if c.startswith(("FM0-M", "FM-M", "FT-M"))]
    hd_cols = ["H6", "LV-CL", "cur_h"] + [c for c in M["J"].columns if c.startswith(("FM0-H", "FM-H", "FT-H")) and not c.startswith(("FM-HF", "FT-HF"))]
    hf_cols = ["v2"] + [c for c in M["J"].columns if c.startswith(("FM-HF", "FT-HF"))]
    B_F = [("D", "Sat"), ("T", "Sat"), ("J", "Sat"), ("D", "Fri"), ("T", "Fri"), ("J", "Fri")]
    B_S = [("T", "Sat"), ("J", "Sat"), ("T", "Fri"), ("J", "Fri")]
    ratio_line(M, "forecast", fc_cols, B_F)
    ratio_line(M, "missing", ms_cols, B_S)
    ratio_line(M, "hidden", hd_cols, B_S)
    ratio_line(M, "hidden-future", hf_cols, B_F)

    say("\n# Pre-registered verdicts (designs section 3), each candidate against the current part")
    say("format: ratio (diff ± std, P(better))")
    acc = {}
    say("forecast: condition FBR+-Sat and T-Sat; veto J-Fri, T-Fri, FBR+-Fri")
    for c in fc_cols[1:]:
        acc[c] = verdict(M, "forecast", c, "v2", [("D", "Sat"), ("T", "Sat")], [("J", "Fri"), ("T", "Fri"), ("D", "Fri")])[0]
    say("missing: condition T-Sat; veto T-Fri, J-Sat, J-Fri")
    for c in ms_cols[1:]:
        acc[c] = verdict(M, "missing", c, "M-CDH", [("T", "Sat")], [("T", "Fri"), ("J", "Sat"), ("J", "Fri")])[0]
    say("hidden: condition J-Sat; veto J-Fri, T-Fri, T-Sat")
    for c in hd_cols[3:]:
        acc[c] = verdict(M, "hidden", c, "cur_h", [("J", "Sat")], [("J", "Fri"), ("T", "Fri"), ("T", "Sat")])[0]
    say("hidden-future: condition J-Sat and FBR+-Sat; veto J-Fri, FBR+-Fri, T-Fri, T-Sat")
    for c in hf_cols[1:]:
        acc[c] = verdict(M, "hidden-future", c, "v2", [("J", "Sat"), ("D", "Sat")],
                         [("J", "Fri"), ("D", "Fri"), ("T", "Fri"), ("T", "Sat")])[0]

    say("\n# Stacks (least squares on the simplex; fit on one source, confirm on another)")
    stacks = {}
    stacks["forecast"] = stack_block(M, "forecast", ["v2", "FM-F1"], [("J", "Fri"), ("J", "Sat")],
                                     [("D", "Sat"), ("T", "Sat")], [("J", "Fri"), ("T", "Fri"), ("D", "Fri")])
    stacks["missing"] = stack_block(M, "missing", ["M-CDH", "FM-M1"], [("J", "Fri"), ("J", "Sat")],
                                    [("T", "Sat")], [("T", "Fri"), ("J", "Sat"), ("J", "Fri")])
    stacks["hidden"] = stack_block(M, "hidden", ["cur_h", "FM-H1", "FM-H2"], [("T", "Fri"), ("T", "Sat")],
                                   [("J", "Sat")], [("J", "Fri"), ("T", "Fri"), ("T", "Sat")])
    stacks["hidden-future"] = stack_block(M, "hidden-future", ["v2", "FM-HF1"], [("T", "Fri"), ("T", "Sat")],
                                          [("J", "Sat"), ("D", "Sat")], [("J", "Fri"), ("D", "Fri"), ("T", "Fri"), ("T", "Sat")])
    say("\n# Wave-2 stacks (designs section 6)")
    if "FT-F" in M["J"]:
        stacks["forecast2"] = stack_block(M, "forecast", ["v2", "FM-F1", "FT-F"], [("J", "Fri"), ("J", "Sat")],
                                          [("D", "Sat"), ("T", "Sat")], [("J", "Fri"), ("T", "Fri"), ("D", "Fri")])
        stacks["missing2"] = stack_block(M, "missing", ["M-CDH", "FM-M1", "FM-M2"], [("J", "Fri"), ("J", "Sat")],
                                         [("T", "Sat")], [("T", "Fri"), ("J", "Sat"), ("J", "Fri")])
        stacks["hidden-future2"] = stack_block(M, "hidden-future", ["v2", "FM-HF1", "FT-HF"], [("T", "Fri"), ("T", "Sat")],
                                               [("J", "Sat"), ("D", "Sat")], [("J", "Fri"), ("D", "Fri"), ("T", "Fri"), ("T", "Sat")])
    say("\n# Wave-3 stacks (designs section 8)")
    if "FT-F5" in M["J"]:
        stacks["forecast3"] = stack_block(M, "forecast", ["v2", "FT-F", "FT-F5"], [("J", "Fri"), ("J", "Sat")],
                                          [("D", "Sat"), ("T", "Sat")], [("J", "Fri"), ("T", "Fri"), ("D", "Fri")])
        stacks["missing3"] = stack_block(M, "missing", ["M-CDH", "FM-M2", "FT-M"], [("J", "Fri"), ("J", "Sat")],
                                         [("T", "Sat")], [("T", "Fri"), ("J", "Sat"), ("J", "Fri")])
        stacks["hidden3"] = stack_block(M, "hidden", ["cur_h", "FM-H2", "FT-H"], [("T", "Fri"), ("T", "Sat")],
                                        [("J", "Sat")], [("J", "Fri"), ("T", "Fri"), ("T", "Sat")])
        stacks["hidden-future3"] = stack_block(M, "hidden-future", ["v2", "FT-HF", "FT-HF5"], [("T", "Fri"), ("T", "Sat")],
                                               [("J", "Sat"), ("D", "Sat")], [("J", "Fri"), ("D", "Fri"), ("T", "Fri"), ("T", "Sat")])
    pd.to_pickle({"M": M, "acc": acc, "stacks": {k: (v[0], list(v[1]), v[2]) for k, v in stacks.items()}}, PARTS)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")


if __name__ == "__main__":
    main()
