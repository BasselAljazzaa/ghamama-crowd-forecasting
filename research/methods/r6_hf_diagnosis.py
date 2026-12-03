"""Round 6, task B: why did the bench promise a large Friday hidden-future gain for C2 when the
board showed a loss?

Run from the project root:  python methods/r6_hf_diagnosis.py
Writes reports/figures/round6_hf.txt. Needs the round 4/5 caches.

Checks:
 1. Where the bench gain sits: per target day, camera, cycle, horizon.
 2. Level: mean prediction / hidden-future reference, on the bench and on the real test, for v2's
    hidden-future model, v2's own hidden model read at `now` (F1), C2, and the truth (bench).
 3. Level vs shape: C2 rescaled per cycle to v2's level ("shape only") and v2 rescaled per cycle
    to C2's level ("level only"), on the bench and the test-week component.
 4. Per-cycle level difference C2 vs v2 (sd of log ratio, each camera's mean removed), bench vs real.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402
from methods import r4_evidence as R4  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round6_hf.txt")
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def rescale(res_scaled, res_level):
    """res_scaled's hidden-future predictions rescaled, per (target, camera, now), to res_level's sum."""
    h = res_scaled.holes.copy()
    lv = res_level.holes.set_index("id").pred.reindex(h.id).values
    m = (h.kind == "hidden-future").values
    key = (h.recording + "|" + h.unit + "|" + h.now_minute_of_day.astype(str))[m]
    num = pd.Series(lv[m], index=key.index).groupby(key).transform("sum")
    den = h.pred[m].groupby(key).transform("sum")
    h.loc[m, "pred"] = h.pred[m] * num / den
    return ev.Result(ev.score_table(h), h, res_scaled.design, 0, "fold_full")


def ratio(g, c):
    return np.abs(g.y - g[c]).sum() / np.abs(g.y - g.ref_score).sum()


def cycle_sd(df, pc, bc, keys):
    k = df.groupby(keys)[[pc, bc]].sum()
    k = np.log(k[pc] / k[bc])
    return float((k - k.groupby(level=[0, 1]).transform("mean")).std()), len(k)


def main():
    Rb, _, Rtw, _ = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r5_bench.pkl"))
    _, st4 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r4_hidden__both_weeks_jit.pkl"))
    h = Rb["v2"].holes
    h = h[h.kind == "hidden-future"].copy()
    h["c2"] = Rb["C2"].holes.set_index("id").pred.reindex(h.id).values
    h["flat"] = [st4[i]["hf:v2hid:now_flat"] for i in h.id]
    h["base"] = h.recording.str.replace(r"[+-]\d+$", "", regex=True)

    say("# 1. Bench hidden-future by target and camera: ratio v2 / C2; bias (sum pred / sum truth - 1)")
    for k, g in h.groupby(["layout", "base", "unit"]):
        say(f"{k}: n={len(g)} ratio v2 {ratio(g, 'pred'):.3f} C2 {ratio(g, 'c2'):.3f} | bias v2 "
            f"{100 * (g.pred.sum() / g.y.sum() - 1):+.0f}% C2 {100 * (g.c2.sum() / g.y.sum() - 1):+.0f}% | "
            f"error sum ref {np.abs(g.y - g.ref_score).sum():.0f} v2 {np.abs(g.y - g.pred).sum():.0f} "
            f"C2 {np.abs(g.y - g.c2).sum():.0f}")
    F = h[h.layout == "Fri"]
    gain = np.abs(F.y - F.pred) - np.abs(F.y - F.c2)
    say(f"Friday gain (people, summed |error| v2 - C2): total {gain.sum():.0f} of the reference's "
        f"{np.abs(F.y - F.ref_score).sum():.0f}; by target and camera:")
    say(gain.groupby([F.base, F.unit]).sum().round(0).to_string())
    gc = gain.groupby([F.base, F.now_minute_of_day]).sum().sort_values(ascending=False)
    say("largest cycles (target, now): " + ", ".join(f"{b[:8]} {int(n)}: {v:.0f}" for (b, n), v in gc.head(5).items()))
    for a, b in ((1, 5), (6, 10), (11, 15)):
        g = F[(F.horizon >= a) & (F.horizon <= b)]
        say(f"Friday h{a}-{b}: ratio v2 {ratio(g, 'pred'):.3f} C2 {ratio(g, 'c2'):.3f}")

    say("\n# 2. Level: sum(prediction) / sum(hidden-future reference)")
    for (lay, u), g in h.groupby(["layout", "unit"]):
        say(f"BENCH {lay} {u}: truth {g.y.sum() / g.reference.sum():.3f} | v2 hidden-future model "
            f"{g.pred.sum() / g.reference.sum():.3f} | v2 hidden model at now {g.flat.sum() / g.reference.sum():.3f} | "
            f"C2 {g.c2.sum() / g.reference.sum():.3f}")
    st = pd.read_pickle(C.REAL_STORE)
    holes = C.holes()
    v2 = C.source("v2")
    c2 = C.source("C2")
    r = holes[holes.kind == "hidden-future"].copy()
    r["v2"], r["c2"] = v2.reindex(r.id).values, c2.reindex(r.id).values
    r["flat"] = [st[i]["hf:v2hid:now_flat"] for i in r.id]
    r = r[r.unit.isin(["cam_B", "cam_G", "cam_D"])]
    for (rec, u), g in r.groupby(["recording", "unit"]):
        say(f"REAL {rec[:8]} {u}: v2 hidden-future model {g.v2.sum() / g.reference.sum():.3f} | v2 hidden model at now "
            f"{g.flat.sum() / g.reference.sum():.3f} | C2 {g.c2.sum() / g.reference.sum():.3f}")

    say("\n# 3. Level vs shape (paired, candidate - v2; bench = ratio, test week = MAE in people)")
    for name in ("C2", "F2"):
        so, lo = rescale(Rb[name], Rb["v2"]), rescale(Rb["v2"], Rb[name])
        for lay in ("Fri", "Sat"):
            cells = []
            for res, lab in ((Rb[name], "full"), (so, "shape only"), (lo, "level only")):
                d = R4.paired(res, Rb["v2"], "hidden-future", lay)
                cells.append(f"{lab} {d[0]:+.3f} ± {d[1]:.3f} P={d[2]:.2f}")
            say(f"bench {lay} {name}: " + " | ".join(cells))
        so, lo = rescale(Rtw[name], Rtw["v2"]), rescale(Rtw["v2"], Rtw[name])
        for lay in ("Fri", "Sat"):
            cells = []
            for res, lab in ((Rtw[name], "full"), (so, "shape only"), (lo, "level only")):
                t = R4.tw_stats(res, "hidden-future", lay, res_b=Rtw["v2"])
                cells.append(f"{lab} {t['diff']:+.2f} P={t['p_better']:.2f}")
            say(f"test week {lay} {name} (does not occur in the test): " + " | ".join(cells))

    say("\n# 4. Per-cycle level difference C2 vs v2 (sd of log(sum C2 / sum v2), camera means removed)")
    for lay in ("Fri", "Sat"):
        say(f"bench {lay}: sd {cycle_sd(h[h.layout == lay], 'c2', 'pred', ['recording', 'unit', 'now_minute_of_day'])}")
    for rec in (ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]):
        say(f"real {rec[:8]}: sd {cycle_sd(r[r.recording == rec], 'c2', 'v2', ['recording', 'unit', 'now_minute_of_day'])}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")


if __name__ == "__main__":
    main()
