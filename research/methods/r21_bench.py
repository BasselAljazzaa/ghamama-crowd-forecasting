"""
Round 21 bench analyses (reports/round_21_designs.md). Output: reports/figures/round21_bench.txt

  A  cross-day room: how much a Friday forecast / hidden-future hole would gain from the NEXT day's released rows
     (Sep 11 target under the Friday layout, Sep 12 under the Saturday layout as "the other test day"), and the reverse
     (Saturday target from the earlier day). Diagnostic only: no upload file uses it (designs section 1).
  B  Friday mirrors of the round 20 Saturday mixes (fresh model): missing 0.8 CDH + 0.2 fresh, hidden 0.65 ours + 0.35 fresh.
  C  round 19's two mechanisms on Saturday D: H5b (9-minute smoothing inside blocks) and HF6 (0.2 reference at now).
  D  global level-factor curves (ratio vs multiplier) per kind, to rank board-tunable parameters and size probe steps.
  E  stretch-aware forecast blend (fresh / v2 per prayer stretch), weight fitted on J, checked on every day.

    python methods/r21_bench.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "fresh"))
import evaluation as ev  # noqa: E402
from methods import r9_models as M9  # noqa: E402
from methods import r20_compare as C20  # noqa: E402
from methods import compose as CP  # noqa: E402

OUT = os.path.join(ROOT, "reports", "figures", "round21_bench.txt")
SC = [f"cam_{c}" for c in "ABCDEFGH"]
LINES: list = []


def say(s=""):
    print(s)
    LINES.append(str(s))


def ratio(y, p, ref):
    return float(np.abs(np.asarray(p) - y).sum() / np.abs(ref - y).sum())


# --------------------------------------------------------------------------------------------------------------
# A. cross-day room
# --------------------------------------------------------------------------------------------------------------
def _sm(v, lo, hi):
    x = v[max(lo, 0): hi + 1]
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def cross_day():
    say("## A. Cross-day room (diagnostic; uses the OTHER day of the same week as 'the other test day')")
    say("Target Sep 11 under the Friday layout; source = Sep 12 under the Saturday layout (released cells only), and the")
    say("reverse. CX = reference (last value) x the source day's move from `now` to the target minute (3-minute means);")
    say("blend = exp(0.5 log ours + 0.5 log CX) where CX exists, ours elsewhere.")
    full, _, _ = ev.load_data()
    V = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_fh__both_weeks_jit.pkl")))
    V = V[V.unit.isin(SC) & np.isfinite(V.y)]
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]["J"].set_index("id")
    pairs = {"Fri": ("20260911_1100", "20260912_1100", "Sat"), "Sat": ("20260912_1100", "20260911_1100", "Fri")}
    rows = []
    for lay, (tgt, src, src_lay) in pairs.items():
        for j in range(-2, 3):
            name = f"{tgt}@{lay}" + (f"{j:+d}" if j else "")
            g = V[V.recording == name].copy()
            S = ev.transplant(full[src], src_lay, "prayer", j)[0].values
            cx = np.full(len(g), np.nan)
            for k, (u, n, m) in enumerate(zip(g.unit, g.now_minute_of_day.astype(int), g.minute_of_day.astype(int))):
                col = S[:, ev.UI[u]]
                sn, sm = _sm(col, n - 2, n), _sm(col, m - 1, m + 1)
                if np.isfinite(sn) and np.isfinite(sm) and sn > 0:
                    cx[k] = sm / sn
            g["q"] = cx
            rows.append(g)
    G = pd.concat(rows)
    for (lay, kind), g in G.groupby(["layout", "kind"]):
        ours = g.v2.values.astype(float)
        if kind == "hidden-future":
            base = HP.reindex(g.id)
            ours = np.where(g.unit.isin(["cam_B", "cam_G"]), base.AFR.values, g.v2.values)
            # level at now for a hidden camera: ours at horizon 1 of the same cycle and camera
            key = g.recording + "|" + g.unit + "|" + g.now_minute_of_day.astype(str)
            h1 = pd.Series(ours, index=g.index).where(g.horizon.values == 1).groupby(key.values).transform("max")
            q1 = pd.Series(g.q.values, index=g.index).where(g.horizon.values == 1).groupby(key.values).transform("max")
            lev = h1.values / np.where(np.isfinite(q1.values) & (q1.values > 0), q1.values, np.nan)
            cxp = lev * g.q.values
        else:
            cxp = g.ref_score.values * g.q.values
        ok = np.isfinite(cxp) & (cxp > 0)
        bl = np.where(ok, np.exp(0.5 * np.log(np.clip(ours, 0.1, None)) + 0.5 * np.log(np.clip(np.where(ok, cxp, 1), 0.1, None))), ours)
        full_cx = np.where(ok, cxp, ours)
        y, ref = g.y.values, g.ref_score.values
        say(f"  {lay} {kind:13s} rows {len(g):5d}  covered {ok.mean():.3f}  ours {ratio(y, ours, ref):.3f}  "
            f"blend {ratio(y, bl, ref):.3f}  CX where covered {ratio(y, full_cx, ref):.3f}")
        if ok.any():
            say(f"      covered rows only: ours {ratio(y[ok], ours[ok], ref[ok]):.3f}  CX {ratio(y[ok], cxp[ok], ref[ok]):.3f}"
                f"  blend {ratio(y[ok], bl[ok], ref[ok]):.3f}")
    say()


# --------------------------------------------------------------------------------------------------------------
# B. Friday mirrors of round 20's Saturday mixes; C. round 19's mechanisms on Saturday D
# --------------------------------------------------------------------------------------------------------------
def per_day(T, col_a, pred_b, label):
    out = []
    for (b, day), g in T.groupby(["bench", "day"]):
        idx = g.index
        a = ratio(g.y.values, g[col_a].values, g.ref_score.values)
        bb = ratio(g.y.values, pred_b.loc[idx].values, g.ref_score.values)
        out.append(f"{b}{day[5:]} {a:.3f}->{bb:.3f} ({bb - a:+.3f})")
    say(f"  {label}: " + ", ".join(out))


def mirrors(TABS):
    say("## B. Friday mirrors of the round 20 Saturday mixes (same weight, same rule), ratio per bench day")
    M = TABS["missing"].reset_index(drop=True)
    for lay in ("Fri", "Sat"):
        g = M[M.layout == lay]
        per_day(g, "ours", 0.8 * g.ours + 0.2 * g.fresh, f"missing {lay} layout 0.8 CDH + 0.2 fresh")
    H = TABS["hidden"].reset_index(drop=True)
    bg = H[H.unit.isin(["cam_B", "cam_G"])]
    dd = H[H.unit == "cam_D"]
    for w in (0.15, 0.25, 0.35):
        per_day(bg, "ours", (1 - w) * bg.ours + w * bg.fresh, f"hidden B/G (Friday type) {1 - w:.2f} ours + {w:.2f} fresh")
    per_day(dd, "ours", 0.65 * dd.ours + 0.35 * dd.fresh, "hidden D (Saturday type) 0.65 ours + 0.35 fresh [round 20]")
    HF = TABS["hidden-future"].reset_index(drop=True)
    bg = HF[HF.unit.isin(["cam_B", "cam_G"])]
    per_day(bg, "ours", 0.75 * bg.ours + 0.25 * bg.fresh, "hidden-future B/G 0.75 AFR + 0.25 fresh [board: +0.016]")
    say()


def saturday_mechanisms(TABS):
    say("## C. Round 19's mechanisms on Saturday D (and on B/G for comparison)")
    for b in "JT":
        T = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))
        T = T[np.isfinite(T.y)].copy()
        T["bench"] = b
        sm = pd.Series(np.nan, index=T.index)
        for (rec, u), g in T.groupby(["recording", "unit"]):
            g = g.sort_values("minute_of_day")
            sm.loc[g.index] = CP._r19_smooth(g.LV.values.astype(float), g.minute_of_day.values.astype(int),
                                             g.blk.values.astype(int))
        T["H5b"] = sm
        for grp, gg in (("D", T[T.unit == "cam_D"]), ("B/G", T[T.unit.isin(["cam_B", "cam_G"])])):
            per_day(gg, "LV", gg.H5b, f"[{b}] hidden {grp}: H5b 9-minute smoothing of LV-CL")
    HF = TABS["hidden-future"].reset_index(drop=True)
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    ref = pd.concat([HP["J"][["id", "reference"]], HP["T"][["id", "reference"]]]).drop_duplicates("id").set_index("id").reference
    HF["refnow"] = ref.reindex(HF.id).values
    d = HF[(HF.unit == "cam_D") & np.isfinite(HF.refnow)]
    for w in (0.1, 0.2, 0.3):
        per_day(d, "ours", (1 - w) * d.ours + w * d.refnow, f"hidden-future D: {1 - w:.1f} v2 + {w:.1f} reference at now")
    bg = HF[HF.unit.isin(["cam_B", "cam_G"]) & np.isfinite(HF.refnow)]
    per_day(bg, "ours", 0.8 * bg.ours + 0.2 * bg.refnow, "hidden-future B/G: 0.8 AFR + 0.2 reference (round 19 HF6)")
    say()


# --------------------------------------------------------------------------------------------------------------
# D. level-factor curves
# --------------------------------------------------------------------------------------------------------------
def curves(TABS):
    say("## D. Level-factor curves: ratio at ours x f, per bench day (the board can tune only a few such f)")
    F = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])
    say("  f: " + " ".join(f"{x:6.2f}" for x in F))
    sets = {
        "forecast Fri": TABS["forecast"][TABS["forecast"].layout == "Fri"],
        "forecast Sat": TABS["forecast"][TABS["forecast"].layout == "Sat"],
        "hidden B": TABS["hidden"][TABS["hidden"].unit == "cam_B"],
        "hidden G": TABS["hidden"][TABS["hidden"].unit == "cam_G"],
        "hidden D": TABS["hidden"][TABS["hidden"].unit == "cam_D"],
        "HF B/G": TABS["hidden-future"][TABS["hidden-future"].unit.isin(["cam_B", "cam_G"])],
        "HF D": TABS["hidden-future"][TABS["hidden-future"].unit == "cam_D"],
        "missing Fri": TABS["missing"][TABS["missing"].layout == "Fri"],
    }
    for name, T in sets.items():
        for (b, day), g in T.groupby(["bench", "day"]):
            r = [ratio(g.y.values, g.ours.values * f, g.ref_score.values) for f in F]
            best = F[int(np.argmin(r))]
            say(f"  {name:13s} {b}{day[5:]}: " + " ".join(f"{x:6.3f}" for x in r) + f"   best f {best:.2f}, gain {min(r) - r[3]:+.3f}")
    say()


# --------------------------------------------------------------------------------------------------------------
# E. stretch-aware forecast blend
# --------------------------------------------------------------------------------------------------------------
def stretch(day, now):
    p = ev.prayer_times(day)
    if now < p["asr"]:
        return "1 Dhuhr"
    if now < p["maghrib"]:
        return "2 Asr"
    if now < p["isha"]:
        return "3 Maghrib"
    return "4 Isha"


def stretch_blend(TABS):
    say("## E. Stretch-aware forecast blend: w on fresh per (day type, stretch), fitted on J (pooled), checked per day")
    T = TABS["forecast"].copy()
    T["st"] = [stretch(d, n) for d, n in zip(T.day, T.now_minute_of_day)]
    W = np.round(np.arange(0, 1.0001, 0.05), 2)
    acc = {}
    for (lay, st), g in T.groupby(["layout", "st"]):
        gj = g[g.bench == "J"]
        wj = W[int(np.argmin([np.abs((1 - w) * gj.ours + w * gj.fresh - gj.y).sum() for w in W]))]
        d = {}
        for (b, day), gd in g.groupby(["bench", "day"]):
            d[f"{b}{day[5:]}"] = (ratio(gd.y.values, (1 - wj) * gd.ours + wj * gd.fresh, gd.ref_score.values)
                                  - ratio(gd.y.values, gd.ours.values, gd.ref_score.values), len(gd))
        ok = wj > 0 and all(v[0] < 0 for v in d.values())
        acc[(lay, st)] = wj if ok else 0.0
        say(f"  {lay} {st:10s} w_J={wj:.2f}: " + ", ".join(f"{k} {v[0]:+.3f} (n {v[1]})" for k, v in d.items())
            + ("   ACCEPT" if ok else "   reject"))
    # whole-kind effect of the accepted stretch weights, per day
    T["w"] = [acc[(l, s)] for l, s in zip(T.layout, T.st)]
    say("  accepted weights: " + str({k: v for k, v in acc.items() if v > 0}))
    for (b, lay, day), g in T.groupby(["bench", "layout", "day"]):
        a = ratio(g.y.values, g.ours.values, g.ref_score.values)
        bb = ratio(g.y.values, (1 - g.w) * g.ours + g.w * g.fresh, g.ref_score.values)
        say(f"    {b} {lay} {day}: {a:.3f} -> {bb:.3f} ({bb - a:+.3f})")
    say()
    return acc


def forbidden_room():
    """F. Size of the FORBIDDEN route (diagnostic only, never used in a file): a forecast / hidden-future hole filled by
    interpolating between its `now` value and the same recording's first released value after the 30-minute blank."""
    say("## F. Forbidden route (diagnostic only): interpolate to the same recording's next released block after `now`")
    full, _, _ = ev.load_data()
    V = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_fh__both_weeks_jit.pkl")))
    V = V[V.unit.isin(SC) & np.isfinite(V.y) & (V.kind == "forecast")]
    out = []
    for name, g in V.groupby("recording"):
        base, rest = name.split("@")
        lay = rest[:3]
        j = int(rest[3:]) if len(rest) > 3 else 0
        S = ev.transplant(full[base], lay, "prayer", j)[0].values
        p = np.full(len(g), np.nan)
        for k, (u, n, m) in enumerate(zip(g.unit, g.now_minute_of_day.astype(int), g.minute_of_day.astype(int))):
            col = S[:, ev.UI[u]]
            nxt = np.flatnonzero(np.isfinite(col[n + 1:]))
            if len(nxt) and np.isfinite(col[n]):
                t1 = n + 1 + nxt[0]
                p[k] = col[n] + (col[t1] - col[n]) * (m - n) / (t1 - n)
        out.append(g.assign(fb=p))
    G = pd.concat(out)
    for lay, g in G.groupby("layout"):
        ok = np.isfinite(g.fb.values)
        pr = np.where(ok, 0.5 * g.fb.values + 0.5 * g.v2.values, g.v2.values)
        say(f"  {lay} forecast: v2 {ratio(g.y.values, g.v2.values, g.ref_score.values):.3f}  "
            f"v2 + forbidden interpolation 50/50 {ratio(g.y.values, pr, g.ref_score.values):.3f}  (covered {ok.mean():.2f})")
    say()


def main():
    TABS = C20.tables()
    forbidden_room()
    cross_day()
    mirrors(TABS)
    saturday_mechanisms(TABS)
    curves(TABS)
    stretch_blend(TABS)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("# Round 21 bench analyses (methods/r21_bench.py)\n\n" + "\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
