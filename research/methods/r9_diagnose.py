"""
Round 9, diagnostics AFTER scoring (nothing here selects a method; used to rank the round 10 ideas):
  D0  NMF sanity: reconstruction of visible cameras, and D when D is observed (oracle) — is the flows
      failure a bug or a fact?
  D0b smoothing the NMF hidden estimate
  D1  smoothing H6 hidden (round 10 idea "smoothing of hidden")
  D2  smoothing v2 hidden-future along the horizon (round 10 idea)
  D3  hidden-future: v2 with the TRUE mean level of each `now` cycle (how much is level, how much shape)
  D4  hidden H6 with the true day level / true block level
  D5  cameras I-M against B, D, G on the released test rows (round 10 idea "cameras I-M as sensors")
Output: reports/figures/round9_diagnose.txt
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
from methods import r9_flows as F  # noqa: E402

_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def d0():
    say("== D0: NMF sanity on J target Sep 12 @Sat (jitter 0) ==")
    fold = [f for f in ev.build_folds("both_weeks_jit") if "20260912" in f.name][2]
    t = [x for x in fold.targets if x.layout == "Sat"][0]
    recs = list(fold.train.full.values()) + list(fold.train.released.values())

    def run(target_vals):
        blocks, idx = [], []
        for r in recs + [None]:
            C = F.channels(target_vals if r is None else r.values)
            keep = np.isfinite(C).any(1)
            blocks.append(C[keep])
            idx.append(np.flatnonzero(keep))
        X = np.vstack(blocks)
        med = np.maximum(np.nan_to_num(np.nanmedian(X, 0), nan=1), .5)
        W, H = F.masked_nmf(X / med, 3)
        n = len(idx[-1])
        P = np.full((1440, X.shape[1]), np.nan)
        P[idx[-1]] = (W[-n:] @ H) * med
        return P, H

    h = t.holes[t.holes.kind == "hidden"]
    tt = h.minute_of_day.values.astype(int)
    Ct = F.channels(t.truth.values)
    P, H = run(t.view.values)
    say(f"  D hidden: NMF MAE {np.abs(P[tt, F.CAMS.index('cam_D')] - h.y.values).mean():.2f}; reference MAE "
        f"{np.abs(h.ref_score - h.y).mean():.2f}")
    for c in ("cam_A", "cam_B", "cam_G", "cam_H"):
        j = F.CAMS.index(c)
        ok = np.isfinite(Ct[tt, j])
        say(f"  visible {c}: reconstruction MAE {np.abs(P[tt, j] - Ct[tt, j])[ok].mean():.2f} (mean level {Ct[tt, j][ok].mean():.1f})")
    V2 = t.view.values.copy()
    V2[:, ev.UI["cam_D"]] = t.truth.values[:, ev.UI["cam_D"]]
    P2, _ = run(V2)
    say(f"  oracle (D observed on the target day too): D MAE {np.abs(P2[tt, F.CAMS.index('cam_D')] - h.y.values).mean():.2f}")
    say("  flow shares H (rows = flows; columns A..H, A-4, E-4, F-4):")
    for row in np.round(H, 2):
        say("   ", row)


def smooth_runs(df, col, w, keys):
    df = df.sort_values(keys)
    return df.groupby(keys[:-1])[col].transform(lambda s: s.rolling(w, center=True, min_periods=1).mean()).reindex(df.index)


def main():
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    FJ, FT, J, T = P["FJ"], P["FT"], P["J"], P["T"]
    d0()
    say("\n== D0b: NMF hidden estimate smoothed (rolling median over released minutes), J ==")
    for w in (1, 7, 15, 31):
        FJ["s"] = smooth_runs(FJ, "NMF", w, ["recording", "unit", "minute_of_day"])
        say(f"  window {w:2d}: " + "  ".join(f"{lay} {St.ratio(FJ[FJ.layout == lay], 's'):.3f}" for lay in ("Sat", "Fri"))
            + f"   (H6: Sat {St.ratio(FJ[FJ.layout == 'Sat'], 'H6'):.3f}, Fri {St.ratio(FJ[FJ.layout == 'Fri'], 'H6'):.3f})")
    say("\n== D1: H6 hidden smoothed (rolling mean over released minutes) ==")
    for name, X in (("J", FJ), ("T", FT)):
        for w in (1, 5, 9, 15):
            X["s"] = smooth_runs(X, "H6", w, ["recording", "unit", "minute_of_day"])
            say(f"  {name} window {w:2d}: " + "  ".join(f"{lay} {St.ratio(X[X.layout == lay], 's'):.3f}" for lay in ("Sat", "Fri")))
    say("\n== D2: v2 hidden-future smoothed along the horizon (per now cycle) ==")
    for name, X in (("J", J), ("T", T)):
        h = X[X.kind == "hidden-future"].copy()
        for w in (1, 5, 9):
            h["s"] = smooth_runs(h, "v2", w, ["recording", "unit", "now_minute_of_day", "horizon"])
            say(f"  {name} window {w}: " + "  ".join(f"{lay} {St.ratio(h[h.layout == lay], 's'):.3f}" for lay in ("Sat", "Fri")))
    say("\n== D3: hidden-future, v2 rescaled to the TRUE mean of each now cycle (level known, v2's shape) ==")
    for name, X in (("J", J), ("T", T)):
        h = X[X.kind == "hidden-future"].copy()
        k = h.recording + "|" + h.unit + "|" + h.now_minute_of_day.astype(str)
        h["lev"] = h.v2 * h.groupby(k).y.transform("mean") / h.groupby(k).v2.transform("mean")
        for lay in ("Sat", "Fri"):
            g = h[h.layout == lay]
            say(f"  {name}-{lay}: v2 {St.ratio(g, 'v2'):.3f} -> true cycle level {St.ratio(g, 'lev'):.3f}")
    say("\n== D4: hidden H6 rescaled to the TRUE day level / TRUE block level (J) ==")
    X = FJ.copy()
    k = X.recording + "|" + X.unit
    X["day"] = X.H6 * X.groupby(k).y.transform("sum") / X.groupby(k).H6.transform("sum")
    kb = k + "|" + X.cycle.astype(str)
    X["blk"] = X.H6 * X.groupby(kb).y.transform("sum") / X.groupby(kb).H6.transform("sum")
    for lay in ("Sat", "Fri"):
        g = X[X.layout == lay]
        say(f"  {lay}: H6 {St.ratio(g, 'H6'):.3f} -> true day level {St.ratio(g, 'day'):.3f} -> true block level {St.ratio(g, 'blk'):.3f}")
    say("\n== D5: cameras I-M against B, D, G on the released test rows (5-minute means; level corr / 1-minute change corr) ==")
    _, rel, _ = ev.load_data()
    for lay, r in ev.LAYOUTS.items():
        V = rel[r].values
        S = pd.DataFrame(V).rolling(5, center=True, min_periods=3).mean().values
        say(f"  {lay}: released minutes " + str({u[-1]: int(np.isfinite(V[:, ev.UI[u]]).sum()) for u in ev.UNITS}))
        for t in ("cam_B", "cam_D", "cam_G"):
            if not np.isfinite(V[:, ev.UI[t]]).any():
                continue
            out = []
            for c in ("cam_A", "cam_E", "cam_F", "cam_C", "cam_H", "cam_I", "cam_J", "cam_K", "cam_L", "cam_M"):
                with np.errstate(all="ignore"):
                    a, b = np.log(S[:, ev.UI[t]]), np.log(S[:, ev.UI[c]])
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 30:
                    continue
                da, db = np.diff(a), np.diff(b)
                okd = np.isfinite(da) & np.isfinite(db)
                out.append(f"{c[-1]} {np.corrcoef(a[ok], b[ok])[0, 1]:.2f}/{np.corrcoef(da[okd], db[okd])[0, 1]:.2f} (n={ok.sum()})")
            say(f"    {t}: " + "  ".join(out))
    with open(os.path.join(ev.ROOT, "reports", "figures", "round9_diagnose.txt"), "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
