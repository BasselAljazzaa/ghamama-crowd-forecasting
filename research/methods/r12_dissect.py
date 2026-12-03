"""
Round 12, step 1: the forecast error dissection (descriptive; no candidate is scored here).

Bench predictions of the current forecast part (v2, identical in every upload file since round 2), from
cache/r9_parts.pkl (round 9 refit, equal to the cached v2 runs to 0.0):
  D  = FBR+  (Sep 4 @Fri, Sep 5 midday / evening @Sat; trained on full Sep 11/12 + released Sep 18/19;
              9 layout shifts of -24..+24 min), weighted to the real phase mix (column w)
  J  = both_weeks_jit (real layouts on Sep 4/5/11/12, five jitters); split "rich" (Sep 4/5 targets,
              trained on full days, = FBR) and "sparse" (Sep 11/12 targets, trained on the partial Sep 4/5)
  T  = testweek (holes cut inside the released blocks of Sep 18/19; calm mid-block windows only)

Cells: camera x prayer x phase x horizon x day type (layout). Phase = minutes from the EXPECTED END of
the current prayer (adhan + adhan->iqama + prayer, table midpoints of round 8: Dhuhr/Asr/Isha +23.5,
Maghrib +16, Fajr +28.5, Jumu'ah +25), computed at `now` (the cycle's position) and at the target minute.
A cell's contribution = its weighted sum |y - pred| / the kind's weighted sum |y - ref| (contributions add
up to the ratio); its own ratio = sum |y - pred| / sum |y - ref| inside the cell (below 1 = better than
the last value).

Output: reports/figures/round12_dissect.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_forecast as R8F  # noqa: E402
from methods import r9_errormap as EM  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round12_dissect.txt")
_buf = io.StringIO()
NOW_BINS = [-999, -30, -10, 0, 10, 20, 40, 999]
NOW_LAB = ["<-30", "-30..-10", "-10..0", "0..10", "10..20", "20..40", ">40"]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.kind == "forecast"].copy()
    key = df.day + "|" + df.weekday + "|" + df.now_minute_of_day.astype(int).astype(str)
    m = {k: R8F.x_end(k.split("|")[0], k.split("|")[1] == "Fri", float(k.split("|")[2])) for k in key.unique()}
    df["x_now"] = key.map(m).astype(float)
    df["now_ph"] = pd.cut(df.x_now, NOW_BINS, labels=NOW_LAB).astype(str)
    df["phase"] = EM.phase(df)
    df["prayer"] = EM.current_prayer(df.assign(minute_of_day=df.now_minute_of_day + 8))
    df["hb"] = pd.cut(df.horizon, [0, 5, 10, 15], labels=["h1-5", "h6-10", "h11-15"]).astype(str)
    df["cam"] = df.unit.str[-1]
    df["grp"] = np.where(df.cam.isin(list("AEF")), "AEF", np.where(df.cam.isin(list("BDG")), "BDG", "CH"))
    df["base_rec"] = df.recording.str.replace(r"[+-]\d+$", "", regex=True).str.replace(r"#[SF]\+\d+$", "", regex=True)
    df["cyc"] = df.base_rec + "@" + (df.now_minute_of_day - df.groupby("recording").now_minute_of_day.transform("min")).astype(int).astype(str)
    df["e"] = np.abs(df.y - df.v2)
    df["r"] = np.abs(df.y - df.ref_score)
    return df


def table(g: pd.DataFrame, by, w, total_ref, top=None, min_share=0.0):
    g = g.assign(we=g.e * w, wr=g.r * w, wn=w)
    t = g.groupby(by, observed=True).agg(n=("wn", "size"), we=("we", "sum"), wr=("wr", "sum"))
    t["contrib"] = t.we / total_ref
    t["ratio"] = t.we / t.wr
    t["ref_share"] = t.wr / total_ref
    t["excess"] = t.we / total_ref - t.ref_share * (t.we.sum() / t.wr.sum())   # vs the kind's average ratio
    t = t.sort_values("contrib", ascending=False)
    t = t[t.ref_share >= min_share]
    return t.head(top) if top else t


def fmt_table(t, cols=("n", "contrib", "ratio", "ref_share", "excess")):
    lines = []
    for idx, row in t.iterrows():
        name = idx if isinstance(idx, str) else " | ".join(str(x) for x in idx)
        lines.append(f"     {name:42s} " + " ".join(
            f"{c} {row[c]:6.0f}" if c == "n" else f"{c} {row[c]:6.3f}" for c in cols))
    return "\n".join(lines)


def section(name, g, w):
    w = np.asarray(w, float)
    tot_ref = float(np.sum(w * g.r))
    ratio = float(np.sum(w * g.e)) / tot_ref
    # concentration
    cell = g.assign(we=g.e * w).groupby(["cyc", "cam"]).we.sum().sort_values(ascending=False)
    cum = cell.cumsum() / cell.sum()
    hole = np.sort(w * g.e)[::-1]
    hc = np.cumsum(hole) / hole.sum()
    say(f"\n## {name}: n={len(g)}, ratio {ratio:.3f}; top 10% holes carry {hc[int(.1 * len(hc))]:.0%} of the error; "
        f"top 10% of (cycle x camera) cells {cum.iloc[max(int(.1 * len(cum)) - 1, 0)]:.0%} (of {len(cum)} cells); "
        f"top 2 cycles {g.assign(we=g.e * w).groupby('cyc').we.sum().nlargest(2).sum() / (w * g.e).sum():.0%} "
        f"of {g.cyc.nunique()} cycles")
    for by in ("cam", "grp", "prayer", "now_ph", "phase", "hb"):
        say(f"   by {by}:")
        say(fmt_table(table(g, by, w, tot_ref)))
    say("   by cycle (base recording @ minutes after its first now; jitter copies pooled):")
    say(fmt_table(table(g, ["cyc", "prayer", "now_ph"], w, tot_ref, top=8)))
    say("   largest cells camera x prayer x phase-of-now x horizon bin:")
    full = table(g, ["cam", "prayer", "now_ph", "hb"], w, tot_ref)
    say(fmt_table(full.head(15)))
    worse = full[full.ratio > 1]
    say(f"   cells WORSE than the last value: {len(worse)} of {len(full)}, carrying {worse.contrib.sum():.3f} of the "
        f"{ratio:.3f} (their reference share {worse.ref_share.sum():.3f}; loss vs the reference "
        f"{(worse.contrib - worse.ref_share).sum():+.3f})")
    say(fmt_table(worse.sort_values("contrib", ascending=False).head(10)))
    # per horizon 1..15 for A/E/F vs others
    say("   ratio per horizon (A/E/F | others):")
    for grp, gm in (("AEF", (g.grp == "AEF").values), ("rest", (g.grp != "AEF").values)):
        s = []
        for h in range(1, 16):
            m = gm & (g.horizon == h).values
            s.append(f"{np.sum(w[m] * g.e.values[m]) / np.sum(w[m] * g.r.values[m]):.2f}")
        say(f"     {grp:4s} " + " ".join(s))
    return ratio


def main():
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    D, J, T = annotate(P["D"]), annotate(P["J"]), annotate(P["T"])
    say("# Round 12 step 1: forecast error dissection of v2 (current forecast part of every upload file)")
    say("# contrib = cell's sum |y - v2| / kind's sum |y - ref| (adds up to the ratio); ratio = inside the cell;")
    say("# excess = contrib - ref_share x the kind's average ratio (> 0: the cell is worse than average)")
    say("# now_ph = minutes of `now` from the expected END of the current prayer (table midpoints)")
    out = {}
    for lay in ("Sat", "Fri"):
        d = D[D.layout == lay].reset_index(drop=True)
        out[f"D-{lay}"] = section(f"FBR+ {lay} (weighted to the real phase mix)", d, d.w.values)
        out[f"D-{lay}-unw"] = float(d.e.sum() / d.r.sum())
        j = J[(J.layout == lay) & (J.day.isin(EM.RICH_DAYS))].reset_index(drop=True)
        out[f"Jr-{lay}"] = section(f"J rich {lay} (= FBR, unweighted)", j, np.ones(len(j)))
        j = J[(J.layout == lay) & (~J.day.isin(EM.RICH_DAYS))].reset_index(drop=True)
        out[f"Js-{lay}"] = section(f"J sparse {lay} (Sep 11/12 targets, trained on partial days)", j, np.ones(len(j)))
        t = T[T.layout == lay].reset_index(drop=True)
        out[f"T-{lay}"] = section(f"T {lay} (test week, calm mid-block windows)", t, np.ones(len(t)))
    say("\n## summary ratios: " + "  ".join(f"{k} {v:.3f}" for k, v in out.items()))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
