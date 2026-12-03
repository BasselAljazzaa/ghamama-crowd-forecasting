"""
Round 9, idea 1: the error map of the current safe file (sub_r6_safe_m4.csv) on the bench.

Descriptive only (no candidate is scored here). Bench predictions of the safe file's parts:
  forecast       v2                         J = both_weeks_jit, T = testweek (cached v2 runs)
  missing        M4 = 0.5 v2 + 0.5 group    T and J (cached v2 + miss_group runs)
  hidden         H6 (r5_bench "r4:blend prayer + v2"), Friday B x the round 5 L1 recipe factor
                 (as methods/r6_bench_files.py builds the safe file on the bench)
  hidden-future  v2                         J

For every kind x layout the model error is split by camera, prayer phase (minutes from the EXPECTED
END of the current prayer: adhan + my adhan->iqama + prayer midpoints, as round 8), horizon and
(forecast J) training richness. A cell's "contribution" is its share of the kind's ratio:
sum |y - pred| over the cell / sum |y - ref| over the whole kind. The contributions add up to the
kind's ratio, so they show directly where the score is lost.

Output: reports/figures/round9_errormap.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r6_bench_files as R6  # noqa: E402
from methods import r8_forecast as R8F  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round9_errormap.txt")
_buf = io.StringIO()
PH_BINS = [-999, -30, 0, 15, 30, 60, 999]
PH_LAB = ["<-30 (before)", "-30..0 (prayer)", "0..15 (exit rises)", "15..30 (exit peak)", "30..60 (decay)", ">60 (between)"]
RICH_DAYS = ("2026-09-04", "2026-09-05")    # J targets that learn from the full Sep 11/12 days


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def cache(name):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, name))


def phase(df: pd.DataFrame) -> pd.Series:
    """Minutes from the expected end of the current prayer, at the hole's minute."""
    key = df.day + "|" + df.weekday + "|" + df.minute_of_day.astype(int).astype(str)
    m = {k: R8F.x_end(k.split("|")[0], k.split("|")[1] == "Fri", float(k.split("|")[2])) for k in key.unique()}
    x = key.map(m).astype(float)
    return pd.cut(x, PH_BINS, labels=PH_LAB).astype(str)


def current_prayer(df: pd.DataFrame) -> pd.Series:
    out = []
    for d, wd, t in zip(df.day, df.weekday, df.minute_of_day):
        P = ev.prayer_times(d)
        best = None
        for k in R8F.PRAYERS:
            if P[k] <= t + 45 and (best is None or P[k] > P[best]):
                best = k
        out.append("jumuah" if (best == "dhuhr" and wd == "Fri") else (best or "none"))
    return pd.Series(out, index=df.index)


def safe_bench():
    """dict code -> holes DataFrame with columns y, ref_score, pred (the safe file's part)."""
    Rb, logs, v2tw = R6.load()
    safe_bw, _ = R6.build(Rb, logs, "recipe")          # hidden H6 + Fri B recipe, HF v2, rest v2
    v2J = cache("v2__both_weeks_jit__fold_full__s0.pkl").holes
    grJ = cache("miss_group__both_weeks_jit__fold_full__s0.pkl").holes.set_index("id").pred
    grT = cache("miss_group__testweek__fold_full__s0.pkl").holes.set_index("id").pred
    v2T = v2tw.holes
    out = {}
    out["forecast J"] = v2J[v2J.kind == "forecast"].copy()
    out["forecast T"] = v2T[v2T.kind == "forecast"].copy()
    for code, v2, gr in (("missing T", v2T, grT), ("missing J", v2J, grJ)):
        m = v2[v2.kind == "missing"].copy()
        m["pred"] = 0.5 * m.pred + 0.5 * gr.reindex(m.id).values
        out[code] = m
    h = safe_bw.holes
    out["hidden J"] = h[h.kind == "hidden"].copy()
    out["hidden-future J"] = h[h.kind == "hidden-future"].copy()
    out["hidden T"] = v2T[v2T.kind == "hidden"].copy()            # v2 on T (H6 on T: r4 cache)
    out["hidden-future T"] = v2T[v2T.kind == "hidden-future"].copy()
    for k, d in out.items():
        d["err"] = np.abs(d.y - d.pred)
        d["rerr"] = np.abs(d.y - d.ref_score)
        d["phase"] = phase(d)
        d["prayer"] = current_prayer(d)
        if "horizon" in d:
            d["hbin"] = pd.cut(d.horizon, [0, 5, 10, 15], labels=["h1-5", "h6-10", "h11-15"]).astype(str)
        d["train"] = np.where(d.day.isin(RICH_DAYS), "rich", "sparse")
    return out


def split(d: pd.DataFrame, col: str, top: int = 12):
    tot_r = d.rerr.sum()
    g = d.groupby(col).agg(n=("err", "size"), err=("err", "sum"), rerr=("rerr", "sum"))
    g["contrib"] = g.err / tot_r
    g["ratio"] = g.err / g.rerr
    g["share_err"] = g.err / g.err.sum()
    return g.sort_values("contrib", ascending=False).head(top)


def concentration(d: pd.DataFrame) -> dict:
    e = np.sort(d.err.values)[::-1]
    n10 = max(1, int(round(0.10 * len(e))))
    key = d.recording.str.replace(r"[+-]\d+$", "", regex=True).str.replace(r"#[SF]\+\d+$", "", regex=True) + "|" + \
        d.cycle.astype(str) + "|" + d.unit
    ce = d.groupby(key).err.sum().sort_values(ascending=False)
    c10 = max(1, int(round(0.10 * len(ce))))
    return dict(top10_holes=e[:n10].sum() / e.sum(), top10_cells=ce.iloc[:c10].sum() / ce.sum(), n_cells=len(ce))


def show(code, d, cols):
    for lay in ("Sat", "Fri"):
        q = d[d.layout == lay]
        if not len(q):
            continue
        c = concentration(q)
        say(f"\n## {code} {lay}: n={len(q)}, ratio {q.err.sum() / q.rerr.sum():.3f}; top 10% holes carry "
            f"{c['top10_holes']:.0%} of the error, top 10% (cycle x camera) cells {c['top10_cells']:.0%} (of {c['n_cells']})")
        for col in cols:
            if col not in q:
                continue
            g = split(q, col)
            say(f"   by {col}: " + "; ".join(f"{i} n={r.n} contrib {r.contrib:.3f} (ratio {r.ratio:.2f})" for i, r in g.iterrows()))


def top_cells(d, lay, k=10):
    q = d[d.layout == lay].copy()
    tot = q.rerr.sum()
    q = q[~q.recording.str.contains(r"[+-]\d+$", regex=True)]      # jitter 0 copy only (others repeat it)
    tot = tot * len(q) / len(d[d.layout == lay])                      # contribution within that copy (approx.)
    q["base"] = q.recording
    g = q.groupby(["base", "now_minute_of_day", "unit"] if "now_minute_of_day" in q and q.now_minute_of_day.notna().all()
                  else ["base", "cycle", "unit"]).agg(err=("err", "sum"), rerr=("rerr", "sum"), ph=("phase", "first"), pr=("prayer", "first"))
    g["contrib"] = g.err / tot
    g = g.sort_values("contrib", ascending=False).head(k)
    for i, r in g.iterrows():
        say(f"     {i}: contrib {r.contrib:.3f} ratio {r.err / r.rerr:.2f}  {r.pr} {r.ph}")


def main():
    B = safe_bench()
    say("# Round 9 error map of the safe file (sub_r6_safe_m4) on the bench")
    say("# contrib = cell's sum |y - pred| / kind's total sum |y - ref| (contributions add up to the kind ratio)")
    say("\n=== Overall per kind (safe file parts) ===")
    for code, d in B.items():
        say("  " + code.ljust(18) + "  ".join(f"{lay} {d[d.layout == lay].err.sum() / d[d.layout == lay].rerr.sum():.3f}"
                                             for lay in ("Fri", "Sat") if (d.layout == lay).any()))
    for code in ("forecast J", "forecast T"):
        show(code, B[code], ["unit", "phase", "prayer", "hbin", "train"])
    d = B["forecast J"]
    say("\n## forecast J, rich-training targets only (trained like the real test)")
    show("forecast J rich", d[d.train == "rich"], ["unit", "phase", "prayer", "hbin"])
    say("\n   forecast J Sat: largest (target day, now, camera) cells")
    top_cells(d, "Sat")
    for code in ("hidden J", "hidden T", "hidden-future J", "hidden-future T", "missing T", "missing J"):
        show(code, B[code], ["unit", "phase", "prayer", "hbin"])
    say("\n   hidden-future J Sat: largest cells")
    top_cells(B["hidden-future J"], "Sat")
    say("\n   hidden J Sat: largest (day, cycle, camera) cells")
    top_cells(B["hidden J"], "Sat")
    say("\n   forecast J rich Sat: largest cells")
    top_cells(d[d.train == "rich"], "Sat")
    say("\n=== Room per kind (Saturday): gain if every phase bin / camera worse than the kind's own ratio were brought to it ===")
    for code in ("forecast J", "forecast T", "hidden J", "hidden-future J", "missing T", "missing J"):
        q = B[code]
        q = q[q.layout == "Sat"]
        if code == "forecast J":
            q = q[q.train == "rich"]
        r0 = q.err.sum() / q.rerr.sum()
        for col in ("phase", "unit"):
            g = split(q, col, 99)
            gain = np.clip(g.err - r0 * g.rerr, 0, None).sum() / q.rerr.sum()
            say(f"  {code:18s} by {col:5s}: kind ratio {r0:.3f} -> {r0 - gain:.3f} (score -{gain / 4:.4f})")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
    return B


if __name__ == "__main__":
    main()
