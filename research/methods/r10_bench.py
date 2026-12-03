"""
Round 10: every bench number and verdict of the level mission, by the rules in
reports/round_10_designs.md (section 2).

Inputs: cache/r9_parts.pkl (H6 hidden on J / T; v2 hidden-future on J / FBR+ / T; missing parts).
Output: reports/figures/round10_numbers.txt, cache/r10_parts.pkl.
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
from methods import r10_level as LV  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round10_numbers.txt")
PARTS = os.path.join(ev.CACHE_DIR, "r10_parts.pkl")
AFTERNOON = (3, 4, 5, 6, 7)          # Saturday-layout blocks 13:48-16:47 (designs F4)
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def verdict(name, cond, veto, predicted):
    ok = all(p[1] < 0 for p in cond.values())
    harms = [k for k, p in veto.items() if St.harm(p)]
    acc = ok and not harms
    say(f"  VERDICT {name}: predicted {predicted}; condition {'met' if ok else 'NOT met'} "
        f"({', '.join(f'{k} {p[1]:+.4f}' for k, p in cond.items())}); harm: {', '.join(harms) or 'none'} -> "
        f"{'ACCEPTED' if acc else 'rejected'}")
    return acc


def line(label, checks):
    say(f"  {label:9s} " + "  ".join(f"{k} {St.fmt(p)}" for k, p in checks.items()))


def sat_block_index(df):
    """Saturday-layout block index of each hidden hole (by prayer-warped minute)."""
    full, rel, _ = ev.load_data()
    st = np.array([b[0] for b in ev.released_blocks(rel[ev.LAYOUTS["Sat"]])])
    m = np.array([ev.prayer_warp(d, "2026-09-19", t) for d, t in zip(df.day, df.minute_of_day)], float)
    return np.clip(np.searchsorted(st, m + 3, "right") - 1, 0, len(st) - 1)


def main():
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    out = {}

    # ---------------- hidden ----------------
    say("== Hidden: block-level corrections of H6 ==")
    HJ = LV.run_hidden_bench(P["FJ"], "both_weeks_jit")
    HT = LV.run_hidden_bench(P["FT"], "testweek")
    HJ["sblk"] = sat_block_index(HJ)
    out["HJ"], out["HT"] = HJ, HT
    benches = {"J-Sat": HJ[HJ.layout == "Sat"], "J-Fri": HJ[HJ.layout == "Fri"],
               "T-D18": HT[HT.layout == "Fri"], "T-BG19": HT[HT.layout == "Sat"]}
    say("  coverage (share of holes whose block got a level):",
        {k: round(float(np.isfinite(v.L).mean()), 3) for k, v in benches.items()})
    say("  H6 ratios:", {k: round(St.ratio(v, "H6"), 4) for k, v in benches.items()})
    hid_cands = ["LV-CL", "LV-SW", "LV-PW"]
    sens = ["LV-CL0.25", "LV-CL0.75", "LV-CL1", "LV-CLu", "LV-CLeq"]
    acc_h = {}
    for c in hid_cands + sens:
        ch = {k: St.paired(v, c, "H6") for k, v in benches.items()}
        line(c, ch)
        js = benches["J-Sat"]
        no_aft = js[~js.sblk.isin(AFTERNOON)]
        aft = js[js.sblk.isin(AFTERNOON)]
        say(f"            J-Sat without the afternoon blocks: {St.fmt(St.paired(no_aft, c, 'H6'))};"
            f" afternoon only: {St.fmt(St.paired(aft, c, 'H6'))}")
        if c in hid_cands:
            acc_h[c] = verdict(c, {"J-Sat": ch["J-Sat"]}, {k: ch[k] for k in ("J-Fri", "T-D18", "T-BG19")},
                               {"LV-CL": "better, -0.005..-0.02", "LV-SW": "about equal or worse",
                                "LV-PW": "like LV-CL"}[c])
    # block-level precision of the anchor level L against the truth (descriptive)
    say("\n  block-level log error RMS (level-weighted) of H6 and of the anchor level L, per bench:")
    for k, v in benches.items():
        kb = v.recording + "|" + v.unit + "|" + v.blk.astype(str)
        g = v.groupby(kb).agg(y=("y", "sum"), h=("H6", "sum"), n=("y", "size"), L=("L", "first"))
        g["ly"] = np.log(g.y / g.n)
        g["lh"] = np.log(g.h / g.n)
        ok = np.isfinite(g.L)
        w = g.y[ok]
        rms = lambda e: float(np.sqrt(np.sum(w * e[ok] ** 2) / w.sum()))  # noqa: E731
        mid = 0.5 * g.L + 0.5 * g.lh
        say(f"    {k:7s} H6 {rms(g.lh - g.ly):.3f}  anchors {rms(g.L - g.ly):.3f}  half-half {rms(mid - g.ly):.3f}"
            f"  corr(errors) {np.corrcoef((g.lh - g.ly)[ok], (g.L - g.ly)[ok])[0, 1]:+.2f}  blocks {int(ok.sum())}")
    out["acc_h"] = acc_h

    # ---------------- hidden-future ----------------
    say("\n== Hidden-future: level at now ==")
    FJ = LV.run_hf_bench(P["J"], "both_weeks_jit")
    FD = LV.run_hf_bench(P["D"], "dense")
    FT = LV.run_hf_bench(P["T"], "testweek")
    for X in (FJ, FD, FT):
        X["HF-SM"] = LV.smooth_hf(X, "v2")
    out["FJ"], out["FD"], out["FT"] = FJ, FD, FT
    wD = lambda X: X["w"].values  # noqa: E731
    hb = {"J-Sat": (FJ[FJ.layout == "Sat"], None), "FBR+-Sat": (FD[FD.layout == "Sat"], "w"),
          "J-Fri": (FJ[FJ.layout == "Fri"], None), "FBR+-Fri": (FD[FD.layout == "Fri"], "w"),
          "T-18": (FT[FT.layout == "Fri"], None), "T-19": (FT[FT.layout == "Sat"], None)}
    say("  v2 ratios:", {k: round(St.ratio(v, "v2", None if w is None else v[w].values), 4) for k, (v, w) in hb.items()})
    say("  FBR+ weights: the dense bench rows' hidden-future weight column 'w' (round 9) if non-zero, else 1")
    for k, (v, w) in hb.items():
        if w is not None and not (v[w] > 0).any():
            hb[k] = (v, None)
    acc_hf = {}
    for c in ("HF-LV", "HF-LVc", "HF-SM"):
        ch = {k: St.paired(v, c, "v2", None if w is None else v[w].values) for k, (v, w) in hb.items()}
        line(c, ch)
        acc_hf[c] = verdict(c, {k: ch[k] for k in ("J-Sat", "FBR+-Sat")},
                            {k: ch[k] for k in ("J-Fri", "FBR+-Fri", "T-18", "T-19")},
                            {"HF-LV": "better, -0.005..-0.02", "HF-LVc": "like HF-LV, smaller",
                             "HF-SM": "-0.003..-0.017 (seen in round 9 D2)"}[c])
    out["acc_hf"] = acc_hf
    pd.to_pickle(out, PARTS)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
