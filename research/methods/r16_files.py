"""
Round 16 files (reports/round_16_designs.md, sections 4 and 5.1).

real     the real-test parts of methods/r16_bench.py checked against the files' sources (v2 file, compose H6 / H6LVALL),
         then B3 on Saturday cam_D hidden rows (diagnostic only: B3r failed, amendment 5.2, so no Saturday file; block level = inverse-covariance combination of H6's level, the anchor
         level and the same-week anchor level; covariance from all four hidden benches pooled, amendment 5.1.3;
         re-centred to H6's day sum) and B1 on Friday cam_B / cam_G hidden rows (minute shape inside each block from
         Saturday 19's B/G through the big anchors, block sums kept) -> cache/r16_real_hidden.pkl
checks   the composed files: rows changed against the base, forecast / hidden-future rows identical to the base,
         Friday / Saturday identity where promised, byte-for-byte rebuild -> reports/figures/round16_files.txt
Hidden holes may use the whole released table: both changes read released rows of both test days and train.csv only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r16_eval as E  # noqa: E402

REAL = os.path.join(ev.CACHE_DIR, "r16_real_hidden.pkl")
OUT = os.path.join(ev.ROOT, "reports", "figures", "round16_files.txt")
FRI, SAT = ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]


def real(say):
    from methods import compose as CP
    R = E.load("real")["df"]
    h = R[R.kind == "hidden"].copy().reset_index(drop=True)
    v2f = CP.source("v2")
    say("## Real test: recomputed parts vs the files' sources")
    for kind in ("hidden", "forecast", "missing", "hidden-future"):
        q = R[R.kind == kind]
        d = (q.v2.round(3).values - v2f.reindex(q.id).values)
        say(f"  v2 {kind}: n {len(q)}, max |recomputed - submission_v2.csv| {np.abs(d).max():.4f}")
    h6, lv = CP.source("H6"), CP.source("H6LVALL")
    say(f"  H6 hidden: max |diff| {np.abs(h.H6.values - h6.reindex(h.id).values).max():.6f}")
    say(f"  LV-CL hidden (H6LVALL): max |diff| {np.abs(h.LV.values - lv.reindex(h.id).values).max():.6f}")
    assert np.abs(h.LV.values - lv.reindex(h.id).values).max() < 1e-3, "real LV != compose H6LVALL"
    # the files' H6 reads v2's file values (rounded to 3 decimals): build both ideas on the files' own H6 / LV-CL
    h["H6"] = h6.reindex(h.id).values
    h["LV"] = lv.reindex(h.id).values
    bk = h.recording + "|" + h.unit + "|" + h.blk.astype(int).astype(str)
    h["lh6"] = np.where(h.blk >= 0, np.log(h.groupby(bk).H6.transform("mean")), np.nan)
    # B3 weights from all four benches pooled (amendment 5.1.3)
    BT = pd.read_pickle(E.PKL)["BT"]
    o2 = BT.dropna(subset=["L"])
    w2 = E.blue(np.column_stack([o2.lh6 - o2.ly, o2.L - o2.ly]))
    o3 = BT.dropna(subset=["L", "Lsw"])
    w3 = E.blue(np.column_stack([o3.lh6 - o3.ly, o3.L - o3.ly, o3.Lsw - o3.ly]))
    say(f"\n## B3 weights for the real file (all four benches pooled): 2-estimator (H6, anchors) {np.round(w2, 4)}; "
        f"3-estimator (H6, anchors, same-week) {np.round(w3, 4)}; blocks used {len(o2)} / {len(o3)}")
    sat = h[(h.recording == SAT) & (h.unit == "cam_D")].copy()
    lh, L, Ls = sat.lh6.values, sat.L.values, sat.Lsw.values
    Lp = np.where(np.isfinite(L), w2[0] * lh + w2[1] * L, lh)
    m3 = np.isfinite(L) & np.isfinite(Ls)
    Lp = np.where(m3, w3[0] * lh + w3[1] * L + w3[2] * Ls, Lp)
    p = sat.H6.values * np.exp(Lp - lh)
    sat["B3"] = E.recentre(sat, p, sat.H6.values)
    say(f"  Saturday D: {len(sat)} rows, same-week level in {int(m3.sum())} rows; day sum B3 / H6 "
        f"{sat.B3.sum() / sat.H6.sum():.4f}, LV-CL / H6 {sat.LV.sum() / sat.H6.sum():.4f}")
    t = sat.groupby("blk").agg(start=("minute_of_day", "min"), end=("minute_of_day", "max"), n=("id", "size"),
                               H6=("H6", "mean"), LV=("LV", "mean"), B3=("B3", "mean"),
                               Lsw=("Lsw", "first"), L=("L", "first"), lh6=("lh6", "first"))
    t["B3/LV"] = t.B3 / t.LV
    t["anchor/H6"] = np.exp(t.L - t.lh6)
    t["sameweek/H6"] = np.exp(t.Lsw - t.lh6)
    say(t.round(3).to_string())
    # B1 on the real Friday B / G
    fri = h[(h.recording == FRI) & h.unit.isin(["cam_B", "cam_G"])].copy()
    fri["B1"] = E.b1_pred(fri)
    ch = (fri.B1 - fri.LV).abs() > 1e-6
    say(f"\n## B1 on the real Friday: rows changed {int(ch.sum())} of {len(fri)}; per-block sums kept "
        f"(max |block sum diff| {fri.groupby(['unit', 'blk']).apply(lambda g: abs(g.B1.sum() - g.LV.sum())).max():.2e}); "
        f"median |log change| {np.median(np.abs(np.log(fri.B1[ch] / fri.LV[ch]))):.3f}")
    say(fri[ch].groupby(["unit", "blk"]).agg(start=("minute_of_day", "min"), n=("id", "size"),
                                             max_up=("B1", lambda x: np.nan)).drop(columns="max_up").T.to_string())
    out = pd.concat([sat[["id", "B3"]].rename(columns={"B3": "value"}).assign(idea="B3"),
                     fri[["id", "B1"]].rename(columns={"B1": "value"}).assign(idea="B1")], ignore_index=True)
    pd.to_pickle(out, REAL)
    return out


def checks(say):
    from methods import compose as CP
    base = CP.compose(CP.SPECS["sub_r14_fri_jumua.csv"])
    h = CP.holes().set_index("id")
    say("\n## Composed files vs the base sub_r14_fri_jumua.csv (rows changed per recording / kind / unit)")
    for name in ("sub_r16_fri_b1.csv",):
        s = CP.compose(CP.SPECS[name])
        ch = CP.changed_rows(s, base)
        say(f"\n{name}:\n{ch.to_string() if len(ch) else '  (no row changed)'}")
        fw = h.kind.isin(ev.FORWARD_KINDS)
        say(f"  forecast / hidden-future rows identical to the base: "
            f"{bool(((s - base).abs()[fw.reindex(s.index).values] <= 5e-4).all())}")
        for lay, r in ev.LAYOUTS.items():
            m = (h.recording.reindex(s.index) == r).values
            say(f"  {lay} rows identical to the base: {bool(((s - base).abs()[m] <= 5e-4).all())}")
    hid = (h.kind == "hidden").reindex(s.index).values & (h.recording.reindex(s.index) == FRI).values
    for u in ("cam_B", "cam_G"):
        m = hid & (h.unit.reindex(s.index) == u).values
        say(f"  Friday {u} hidden: day sum file / base {s[m].sum() / base[m].sum():.6f} (B1 keeps block sums; the "
            f"Friday B and Jumu'ah factors act on whole windows)")


def main():
    lines = []
    say = C.say_to(lines)
    if "real" in sys.argv[1:]:
        real(say)
    if "checks" in sys.argv[1:]:
        checks(say)
    mode = "a" if os.path.exists(OUT) and "real" not in sys.argv[1:] else "w"
    with open(OUT, mode, encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
