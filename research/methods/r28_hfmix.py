"""
Round 28, task D: Friday B/G hidden-future = AFR mixed with round 27's clean model, re-measured on TL (real `now`
geometry) and on J (earlier-week Fridays, transplanted real layout). Friday-only (public board).

Variants (base = AFR, the board-confirmed Friday B/G HF part):
  clean         the clean model alone
  mix           geometric 50/50 of AFR and the clean model
  mix_now       mix rescaled so its sum over the 1..H horizons of each (unit, `now`) equals AFR's (CAUSAL: one `now`'s
                level comes only from that `now`'s two predictions)
  mix_day       mix rescaled to AFR's total per unit over the whole day (round 27's "ours' totals kept"); NOT CAUSAL for a
                hidden-future hole (an early `now` is rescaled with predictions made after later `now`s): shown only
  clean2_*      the same with clean2 (prayer-aligned fingerprints)
Intervals: resampling released blocks (TL) or `now` cycles (J).
Output: reports/figures/round28_hfmix.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r28_tl as TL  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round28_hfmix.txt")


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def add_variants(d, base, key_day):
    for nm in ("clean", "clean2"):
        if nm not in d:
            continue
        pre = "" if nm == "clean" else "clean2_"
        d[pre + "alone"] = d[nm]
        m = np.sqrt(np.clip(d[base], 0, None) * np.clip(d[nm], 0, None))
        d[pre + "mix"] = m
        kn = key_day + ["unit", "now_minute_of_day"]
        d[pre + "mix_now"] = m * d.groupby(kn)[base].transform("sum") / m.groupby([d[k] for k in kn]).transform("sum")
        kd = key_day + ["unit"]
        d[pre + "mix_day"] = m * d.groupby(kd)[base].transform("sum") / m.groupby([d[k] for k in kd]).transform("sum")
    return d


def boot(q, col, base, ev_col, n=2000, seed=28):
    rng = np.random.default_rng(seed)
    E = q[ev_col].unique()
    idx = {e: np.flatnonzero(q[ev_col].values == e) for e in E}
    d0 = ratio(q, col) - ratio(q, base)
    bs = []
    for _ in range(n):
        s = q.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])]
        bs.append(ratio(s, col) - ratio(s, base))
    return d0, np.quantile(bs, .05), np.quantile(bs, .95)


COLS = ("alone", "mix", "mix_now", "mix_day", "clean2_alone", "clean2_mix", "clean2_mix_now", "clean2_mix_day")


def main():
    lines = []
    say = lines.append
    say("# Round 28 task D: Friday B/G hidden-future, AFR vs AFR mixed with the clean model; change of the HF ratio (negative = better)")
    d = pd.read_pickle(TL.TABLE)
    d = d[(d.kind == "hidden-future") & (d.ref_score > 0)].copy()
    d["blk"] = d.layout + d.cycle.astype(str)
    d = add_variants(d, "afr", ["recording"])
    for lay, units, lab in (("Sat", ["cam_B", "cam_G"], "TL Sat 19 B/G (mirror of the board cell)"), ("Fri", ["cam_D"], "TL Fri 18 D (information)")):
        q = d[(d.layout == lay) & d.unit.isin(units)].reset_index(drop=True)
        say(f"\n## {lab}: n {len(q)}, AFR {ratio(q, 'afr'):.3f}, v2 {ratio(q, 'v2'):.3f}, clean {ratio(q, 'clean'):.3f}, clean2 {ratio(q, 'clean2'):.3f}")
        for c in COLS:
            x, lo, hi = boot(q, c, "afr", "blk")
            say(f"   {c:16s} {x:+.3f} [{lo:+.3f},{hi:+.3f}]" + ("   (not causal: display only)" if c.endswith("mix_day") else ""))
        say("   level of the clean models / AFR per unit: " + "  ".join(
            f"{u[-1]} clean {q[q.unit == u].clean.sum() / q[q.unit == u].afr.sum():.3f} clean2 {q[q.unit == u].clean2.sum() / q[q.unit == u].afr.sum():.3f}"
            for u in units))
    # J: earlier-week Fridays (round 20 tables: ours = AFR on the J Friday B/G HF rows) + round 27's clean on J
    O = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "r20_tabs.pkl"))["hidden-future"]
    C1 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r27", "clean_jit.pkl"))[["id", "pred"]].rename(columns={"pred": "clean"})
    C2 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r27", "c2_j.pkl"))[["id", "pred"]].rename(columns={"pred": "clean2"})
    T1 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r27", "clean_testweek.pkl"))[["id", "pred"]].rename(columns={"pred": "clean"})
    T2 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r27", "c2_tw.pkl"))[["id", "pred"]].rename(columns={"pred": "clean2"})
    C1, C2 = pd.concat([C1, T1]), pd.concat([C2, T2])
    j = O[O.unit.isin(["cam_B", "cam_G"])].merge(C1, on="id").merge(C2, on="id")
    j["recording"] = j.id.str.split("_cam").str[0]
    j = add_variants(j, "ours", ["recording"])
    j["cyc"] = j.recording + "|" + j.now_minute_of_day.astype(int).astype(str)
    for (bn, day), q in j.groupby(["bench", "day"]):
        q = q.reset_index(drop=True)
        say(f"\n## {bn} {day} B/G: n {len(q)}, AFR (ours) {ratio(q, 'ours'):.3f}, clean {ratio(q, 'clean'):.3f}, clean2 {ratio(q, 'clean2'):.3f}")
        for c in COLS:
            x, lo, hi = boot(q, c, "ours", "cyc")
            say(f"   {c:16s} {x:+.3f} [{lo:+.3f},{hi:+.3f}]" + ("   (not causal: display only)" if c.endswith("mix_day") else ""))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
