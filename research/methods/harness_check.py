"""Round 3, task A: judge harness designs against the known public-board rows.

Run from the project root after the harness results are cached (01/02 notebooks or
methods/r3 runs):  python methods/harness_check.py
Writes reports/figures/harness_check.txt.

Designs are defined in reports/round_03_designs.md (written before scoring). Every row
prediction is built from per-kind Friday ratios:
    starter            (starter forecast + 3) / 4
    v1                 mean of v1's four ratios
    probe forecast     (v1 forecast + 3) / 4   (same for hidden, hidden-future)
    v2                 mean of v2's four ratios
    v1 + group missing mean of v1 forecast, hidden, hidden-future and the group missing ratio
    v2 + group missing the same with v2
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

KINDS = list(ev.KINDS)
OUT = open(os.path.join(ev.ROOT, "reports", "figures", "harness_check.txt"), "w", encoding="utf-8")


def say(*a):
    print(*a)
    print(*a, file=OUT)


BOARD = pd.Series({"starter": 1.012, "v1": 0.900, "probe forecast": 1.000, "probe hidden": 1.022,
                   "probe hidden-future": 0.938, "v2": 0.776, "v1 + group missing": 0.895,
                   "v2 + group missing": 0.797})
LOGGED_BEFORE = ["v2", "v1 + group missing", "v2 + group missing"]
# per-kind values derived from the board (Friday)
DERIVED = {("v1", "forecast"): 1.000, ("v1", "hidden"): 1.088, ("v1", "hidden-future"): 0.752,
           ("v1", "missing"): 0.760, ("starter", "forecast"): 1.048, ("group", "missing"): 0.740,
           ("v2", "missing"): 0.656}
V2_SUM3 = 2.448


def load(key, design):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, f"{key}__{design}__fold_full__s0.pkl"))


def fri_ratios(res, subset=None, layout="Fri"):
    h = res.holes
    if subset is not None:
        h = h[h.recording.str.split("@").str[0].isin(subset)]
    return ev.score(h[h.layout == layout])[KINDS]


ALG = {"starter": "starter_r3", "v1": "v1r2", "v2": "v2", "group": "miss_group"}


def design_ratios(design):
    """dict alg -> per-kind Friday ratios (Series), for one design id."""
    if design in ("D0", "D1", "D2"):
        sub = {"D0": None, "D1": ["20260911_1100", "20260912_1100"],
               "D2": ["20260904_1105", "20260905_1124", "20260905_1900"]}[design]
        return {a: fri_ratios(load(k, "both_weeks_jit"), sub) for a, k in ALG.items()}
    if design == "D3":
        return {a: fri_ratios(load(k, "next_day_jit")) for a, k in ALG.items()}
    if design == "D4":
        return {a: fri_ratios(load(k, "testweek")) for a, k in ALG.items()}
    if design == "D4m":
        out = {}
        for a, k in ALG.items():
            r = load(k, "testweek")
            f, s = fri_ratios(r), fri_ratios(r, layout="Sat")
            out[a] = pd.Series({"forecast": f["forecast"], "missing": f["missing"],
                                "hidden": s["hidden"], "hidden-future": s["hidden-future"]})[KINDS]
        return out
    if design == "D5":
        a0, a4 = design_ratios("D0"), design_ratios("D4")
        return {a: (a0[a] + a4[a]) / 2 for a in ALG}
    if design == "D6":
        a0, a4 = design_ratios("D0"), design_ratios("D4")
        return {a: pd.Series({"forecast": a4[a]["forecast"], "missing": a4[a]["missing"],
                              "hidden": a0[a]["hidden"], "hidden-future": a0[a]["hidden-future"]})[KINDS] for a in ALG}
    raise ValueError(design)


def row_predictions(R):
    st, v1, v2, g = R["starter"], R["v1"], R["v2"], R["group"]
    m = lambda f, h, hf, mi: (f + h + hf + mi) / 4
    return pd.Series({"starter": (st["forecast"] + 3) / 4, "v1": v1.mean(),
                      "probe forecast": (v1["forecast"] + 3) / 4, "probe hidden": (v1["hidden"] + 3) / 4,
                      "probe hidden-future": (v1["hidden-future"] + 3) / 4, "v2": v2.mean(),
                      "v1 + group missing": m(v1["forecast"], v1["hidden"], v1["hidden-future"], g["missing"]),
                      "v2 + group missing": m(v2["forecast"], v2["hidden"], v2["hidden-future"], g["missing"])})


DESIGNS = ["D0", "D1", "D2", "D3", "D4", "D4m", "D5", "D6"]


def main():
    avail = []
    P, KV = {}, {}
    for d in DESIGNS:
        try:
            R = design_ratios(d)
        except FileNotFoundError as e:
            say(f"{d}: not available ({os.path.basename(str(e))})")
            continue
        avail.append(d)
        P[d] = row_predictions(R)
        kv = {f"{a} {k}": R[{"group": "group"}.get(a, a)][k] for (a, k) in DERIVED}
        kv["v2 F+H+HF"] = R["v2"][["forecast", "hidden", "hidden-future"]].sum()
        KV[d] = pd.Series(kv)
    P = pd.DataFrame(P)
    E = P.sub(BOARD, axis=0)
    say("== Predicted Friday score per board row (board in the first column) ==")
    say(pd.concat([BOARD.rename("board"), P], axis=1).round(3).to_string())
    say("\n== Error (harness - board) ==")
    say(E.round(3).to_string())
    summ = pd.DataFrame({"MAE all 8": E.abs().mean(), "MAE 3 logged-before": E.loc[LOGGED_BEFORE].abs().mean(),
                         "max |err|": E.abs().max(),
                         "rank corr (Spearman)": [P[d].rank().corr(BOARD.rank()) for d in P]})
    say(summ.round(3).to_string())

    say("\n== Per-kind derived board values vs each design ==")
    truth = pd.Series({f"{a} {k}": v for (a, k), v in DERIVED.items()} | {"v2 F+H+HF": V2_SUM3})
    K = pd.concat([truth.rename("board"), pd.DataFrame(KV)], axis=1)
    say(K.round(3).to_string())
    KE = pd.DataFrame(KV).sub(truth, axis=0).drop(index="v2 F+H+HF")
    say("MAE over the 7 derived per-kind values:"); say(KE.abs().mean().round(3).to_string())
    say("missing-kind ranking (board: v2 0.656 < group 0.740 < v1 0.760):")
    for d in avail:
        say(f"  {d}: v2 {KV[d]['v2 missing']:.3f}  group {KV[d]['group missing']:.3f}  v1 {KV[d]['v1 missing']:.3f}")

    say("\n== Leave-one-out over the 8 rows: choose the design with the lowest MAE on 7, predict the 8th ==")
    rows = []
    for held in BOARD.index:
        rest = E.drop(index=held).abs().mean()
        best = rest.idxmin()
        rows.append(dict(held_out=held, chosen=best, predicted=P.loc[held, best], board=BOARD[held],
                         error=P.loc[held, best] - BOARD[held]))
    L = pd.DataFrame(rows)
    say(L.round(3).to_string(index=False))
    say(f"LOO mean |error|: {L.error.abs().mean():.3f};  on the 3 logged-before rows: "
        f"{L[L.held_out.isin(LOGGED_BEFORE)].error.abs().mean():.3f}")
    OUT.close()
    return P, E, K, L


if __name__ == "__main__":
    main()
