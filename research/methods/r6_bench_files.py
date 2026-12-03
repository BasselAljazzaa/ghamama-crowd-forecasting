"""Round 6, task A3: bench (harness) predictions of the composed files.

Run from the project root:  python methods/r6_bench_files.py [--log]
Writes reports/figures/round6_bench_files.txt (and with --log, rows in submissions/prediction_log.csv).

Design "recommended" (as rounds 3-5): forecast + missing from the test-week component (v2's
predictions), hidden + hidden-future from both_weeks_jit. Each level adjustment is replayed on the
bench as the RECIPE that produced it (its fixed real-test number would be meaningless on other
weeks), and also as the fixed number (sensitivity only):
  Friday B  recipe: H6 x L1, L1 = round 5's level factor (own history x own growth, vs v2) of the
            bench target; fixed: H6 x 0.9274.
  Saturday D recipe: H6 rescaled to v2's level x m, m = exp(w (g_rule - g_B)), w = 0.40 (hidden),
            g_rule = D's own other-weekday growth + gap (L1's log), g_B = B's growth on the target
            day; hidden-future: v2 x m with w = 0.5 (whole-day m: an approximation of the causal
            per-cycle factor used in the file). Fixed: x 1.07.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import growth as G  # noqa: E402
from methods import r4_evidence as R4  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round6_bench_files.txt")
W_HID, W_HF = 0.40, 0.50
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def load():
    Rb, logs, _, _ = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r5_bench.pkl"))
    v2tw = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl"))
    return Rb, logs, v2tw


def l1_factors(logs):
    """(bench recording, unit) -> (L1 factor vs v2, expected log growth g)."""
    return {(x["rec"], x["unit"]): (float(x["L"]), float(x["g"])) for x in logs["L1"] if x["kind"] == "hidden"}


def b_growth(day, hist_day):
    full, _, _ = ev.load_data()
    hist = G.day_grid(full.values())
    return G.log_growth(hist[day][1], day, hist[hist_day][1], hist_day, "cam_B")[0]


def build(Rb, logs, fri_b="recipe", sat_d=None):
    """Bench holes (both_weeks_jit) of a file: hidden = H6, hidden-future = v2, + adjustments."""
    v2 = Rb["v2"].holes.set_index("id").pred
    h = Rb["r4:blend prayer + v2"].holes.copy()          # H6 on hidden, v2 elsewhere
    hf = (h.kind == "hidden-future").values
    h.loc[hf, "pred"] = v2.reindex(h.id[hf]).values
    L = l1_factors(logs)
    if fri_b:
        for rec in h.recording[h.layout == "Fri"].unique():
            m = ((h.recording == rec) & (h.kind == "hidden") & (h.unit == "cam_B")).values
            f = L[(rec, "cam_B")][0] if fri_b == "recipe" else 0.9274
            h.loc[m, "pred"] *= f
    info = []
    if sat_d:
        gB = {"2026-09-12": b_growth("2026-09-12", "2026-09-05"), "2026-09-05": b_growth("2026-09-05", "2026-09-12")}
        for rec in h.recording[h.layout == "Sat"].unique():
            mh = ((h.recording == rec) & (h.kind == "hidden") & (h.unit == "cam_D")).values
            mf = ((h.recording == rec) & (h.kind == "hidden-future") & (h.unit == "cam_D")).values
            day = h.day[mh].iloc[0]
            if sat_d == "recipe":
                g_rule = L[(rec, "cam_D")][1]
                d = g_rule - gB[day]
                fh, ff = np.exp(W_HID * d), np.exp(W_HF * d)
            else:
                fh = ff = 1.07
            k = v2.reindex(h.id[mh]).sum() / h.pred[mh].sum()
            h.loc[mh, "pred"] *= k * fh
            h.loc[mf, "pred"] *= ff
            info.append((rec, day, fh, ff))
    return ev.Result(ev.score_table(h), h, "both_weeks_jit", 0, "fold_full"), info


def recommended(res_bw, v2tw):
    return ev.combine_kinds({"forecast": v2tw, "missing": v2tw, "hidden": res_bw, "hidden-future": res_bw},
                            "recommended")


def main():
    Rb, logs, v2tw = load()
    files = {
        "v2": (Rb["v2"], []),
        "sub_r5_full (H6 + C2)": (None, []),
        "SAFE  sub_r5_h6_friB (recipe)": build(Rb, logs, "recipe"),
        "SAFE  (fixed 0.9274)": build(Rb, logs, "fixed"),
        "HEDGE (recipe B, recipe D)": build(Rb, logs, "recipe", "recipe"),
        "HEDGE (fixed 0.9274, fixed 1.07)": build(Rb, logs, "fixed", "fixed"),
    }
    from methods import hidden as H
    files["sub_r5_full (H6 + C2)"] = (H.splice(Rb["r4:blend prayer + v2"], Rb["C2"], kinds=("hidden-future",)), [])
    say("# Bench predictions (design recommended). Score Fri / Sat / All, then hidden and hidden-future ratios")
    out = {}
    for name, (r, info) in files.items():
        rr = recommended(r, v2tw)
        out[name] = rr
        t = rr.table
        say(f"{name:34s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            f"hidden Fri {t.loc['Fri', 'hidden']:.3f} Sat {t.loc['Sat', 'hidden']:.3f} | "
            f"h-future Fri {t.loc['Fri', 'hidden-future']:.3f} Sat {t.loc['Sat', 'hidden-future']:.3f}")
        for rec, day, fh, ff in info:
            if rec.endswith(("Sat",)):
                say(f"      D factor on {rec}: hidden x{fh:.3f}, hidden-future x{ff:.3f}")
    say("\n# Paired differences on the Saturday bench (E1), file - v2 and hedge - safe")
    for a, b, k in (("SAFE  sub_r5_h6_friB (recipe)", "v2", "hidden"),
                    ("HEDGE (recipe B, recipe D)", "SAFE  sub_r5_h6_friB (recipe)", "hidden"),
                    ("HEDGE (recipe B, recipe D)", "SAFE  sub_r5_h6_friB (recipe)", "hidden-future"),
                    ("HEDGE (fixed 0.9274, fixed 1.07)", "SAFE  (fixed 0.9274)", "hidden"),
                    ("HEDGE (fixed 0.9274, fixed 1.07)", "SAFE  (fixed 0.9274)", "hidden-future")):
        ra = files[a][0]
        rb = files[b][0]
        d = R4.paired(ra, rb, k, "Sat")
        say(f"{a} - {b}, {k}, Sat: {d[0]:+.3f} +- {d[1]:.3f}, P(better) {d[2]:.2f}")
    say("\nReading: the Saturday bench targets are Sep 12 (D grew +20% vs Sep 5 while its own rule said -4%) and Sep 5 "
        "(the reverse). The D recipe is tested on the one week where it is known to have failed; this is not a test of "
        "the test-week situation (round 5, section 7).")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")
    return out


if __name__ == "__main__":
    out = main()
    if "--log" in sys.argv:
        ev.log_prediction("sub_r5_h6_friB.csv", out["SAFE  sub_r5_h6_friB (recipe)"],
                          note="ROUND 6: bench run AFTER the file existed (hand-built in round 5 review, rebuilt byte for byte "
                               "by methods/compose.py); v2 + hidden H6 + Friday B x 0.9274 (bench: L1 recipe); design recommended")
        ev.log_prediction("sub_r5_h6_friB_satD.csv", out["HEDGE (recipe B, recipe D)"],
                          note="ROUND 6: bench run AFTER the file existed (hand-built, rebuilt byte for byte by methods/compose.py); "
                               "safe file + Saturday D x 1.07 (bench: recipe replay; fixed x1.07 gives Sat 0.7269, see round6_bench_files.txt); "
                               "Saturday-only change, public = sub_r5_h6_friB; design recommended")
        print("logged 2 rows")
