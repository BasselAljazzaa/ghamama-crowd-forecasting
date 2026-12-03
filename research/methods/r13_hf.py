"""
Round 13, step 3: hidden-future (HF). Shared tables, the dissection and the model-free oracles (diagnostics).

Tables: v2's HF bench predictions (cache/r9_parts.pkl J / T / D; equal to the cached v2 runs) with the round 11
board references (ev.rescore for J and T; FBR+ = D rebuilt with r11_fm.dense_fold's references), and the real-test
v2 HF values (submission_v2.csv; Saturday D = the file's v2 before the hedge). Truth grids for the oracles.

Oracles (per HF path = target x `now` x camera, horizons present):
  O-now    v2's path rescaled so that its mean over h1-3 equals the TRUE level at `now` (mean of the 5 minutes up
           to `now`): what is left is v2's movement error
  O-move   v2's level at `now` (its h1-3 mean) x the TRUE relative movement (smoothed truth / true level at now)
  O-lev15  v2's path rescaled to the TRUE mean of the 15 minutes after `now` (round 10's oracle)
  O-dir    v2's path, but flat at its h1-3 level when v2's 15-minute direction is wrong
  P-shape  v2's 15-minute mean x the smoothed true shape
  P-smooth the smoothed truth (mean of t-2, t-1, t+1, t+2): counter noise only (noise floor)
Output: reports/figures/round13_hf_dissect.txt; cache/r13_hf_tables.pkl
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
from methods import r8_stats as S  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_hf_dissect.txt")
TABLES = os.path.join(ev.CACHE_DIR, "r13_hf_tables.pkl")
_buf = io.StringIO()
NOW_BINS = [-999, -30, -10, 0, 10, 20, 40, 999]
NOW_LAB = ["<-30", "-30..-10", "-10..0", "0..10", "10..20", "20..40", ">40"]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def truth_of(rec):
    full, released, _ = ev.load_data()
    base = rec.split("@")[0].split("#")[0]
    return full[base].values if base in full else released[base].values


def annotate(df):
    df = df.copy()
    key = df.day + "|" + df.weekday + "|" + df.now_minute_of_day.astype(int).astype(str)
    m = {k: R8F.x_end(k.split("|")[0], k.split("|")[1] == "Fri", float(k.split("|")[2])) for k in key.unique()}
    df["x_now"] = key.map(m).astype(float)
    df["now_ph"] = pd.cut(df.x_now, NOW_BINS, labels=NOW_LAB).astype(str)
    pr = []
    for d, wd, t in zip(df.day, df.weekday, df.now_minute_of_day + 8):
        P = ev.prayer_times(d)
        best = None
        for k in R8F.PRAYERS:
            if P[k] <= t + 45 and (best is None or P[k] > P[best]):
                best = k
        pr.append("jumuah" if (best == "dhuhr" and wd == "Fri") else (best or "none"))
    df["prayer"] = pr
    df["hb"] = pd.cut(df.horizon, [0, 5, 10, 15], labels=["h1-5", "h6-10", "h11-15"]).astype(str)
    df["path"] = df.recording + "|" + df.now_minute_of_day.astype(int).astype(str) + "|" + df.unit
    return df


def dense_refs():
    from methods import r11_fm as R11
    f = R11.dense_fold()
    return pd.concat([t.holes[t.holes.kind == "hidden-future"][["id", "ref_score"]] for t in f.targets]).set_index("id").ref_score


def build_tables():
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    T = {}
    for b in ("J", "T", "D"):
        x = P[b][P[b].kind == "hidden-future"].copy()
        x = x[["id", "recording", "day", "weekday", "unit", "minute_of_day", "kind", "now_minute_of_day", "horizon",
               "reference", "y", "cycle", "layout", "ref_score", "b", "v2_raw", "v2", "fold"]].reset_index(drop=True)
        if b == "D":
            r = dense_refs()
            x["ref_score"] = r.reindex(x.id).values
            assert np.isfinite(x.ref_score).all()
        else:
            x = ev.rescore(x)
        T[b] = annotate(x)
    return T


def oracles(df):
    df = df.copy()
    Ltrue, sm = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for r, g in df.groupby("recording"):
        Y = truth_of(r)
        ix = df.index.get_indexer(g.index)
        j = g.unit.map(ev.UI).values
        n = g.now_minute_of_day.values.astype(int)
        t = g.minute_of_day.values.astype(int)
        with np.errstate(all="ignore"):
            Ltrue[ix] = np.nanmean(np.stack([Y[np.clip(n - k, 0, 1439), j] for k in range(5)]), 0)
            sm[ix] = np.nanmean(np.stack([Y[np.clip(t + k, 0, 1439), j] for k in (-2, -1, 1, 2)]), 0)
    df["L_true_now"] = Ltrue
    df["y_sm"] = np.where(np.isfinite(sm), sm, df.y)
    g = df.groupby("path")
    h13 = df.v2.where(df.horizon <= 3).groupby(df.path).transform("mean").fillna(g.v2.transform("mean"))
    mv2, my, msm = g.v2.transform("mean"), g.y.transform("mean"), g.y_sm.transform("mean")
    ok = np.isfinite(df.L_true_now) & (df.L_true_now > 0)
    df["O-now"] = np.where(ok, df.v2 * df.L_true_now / h13, df.v2)
    df["O-move"] = np.where(ok, h13 * df.y_sm / df.L_true_now, df.v2)
    df["O-lev15"] = df.v2 * my / mv2
    wrong = np.sign(np.log(mv2 / h13)) != np.sign(np.log(my / df.L_true_now.where(ok, h13)))
    df["O-dir"] = np.where(wrong, h13, df.v2)
    df["P-shape"] = mv2 * df.y_sm / msm
    df["P-smooth"] = df.y_sm
    df["h13"] = h13
    return df


def views(T):
    from methods import r9_fbench as FB  # noqa: F401
    out = {}
    for lay in ("Sat", "Fri"):
        out[f"J-{lay}"] = T["J"][T["J"].layout == lay]
        out[f"FBR+-{lay}"] = T["D"][T["D"].layout == lay]
        out[f"T-{lay}"] = T["T"][T["T"].layout == lay]
    return out


def contrib_table(q, by, col="v2"):
    tot = np.abs(q.y - q.ref_score).sum()
    t = q.assign(e=np.abs(q.y - q[col]), r=np.abs(q.y - q.ref_score)).groupby(by).agg(n=("e", "size"), e=("e", "sum"), r=("r", "sum"))
    t["contrib"], t["ratio"], t["ref_share"] = t.e / tot, t.e / t.r, t.r / tot
    return t.sort_values("contrib", ascending=False)


def main():
    T = build_tables()
    T = {b: oracles(x) for b, x in T.items()}
    pd.to_pickle(T, TABLES)
    V = views(T)
    say("# Round 13 step 3: hidden-future dissection and model-free oracles (v2 = the current HF part)")
    say("# J = both_weeks_jit, FBR+ = rich-training targets x 9 shifts (unweighted, as rounds 9-11), T = test week")
    say("# hidden cameras: J/FBR+ Sat = D, Fri = B,G; T-Fri (Sep 18) = D, T-Sat (Sep 19) = B,G; real Fri = B,G, Sat = D")
    cols = ["v2", "O-now", "O-move", "O-lev15", "O-dir", "P-shape", "P-smooth"]
    say("\n## ratio per bench (lower = better)")
    say(f"{'':10s}" + "".join(f"{c:>10s}" for c in cols) + f"{'n':>7s}")
    for b, q in V.items():
        say(f"{b:10s}" + "".join(f"{S.ratio(q, c):10.3f}" for c in cols) + f"{len(q):7d}")
    for b in ("J-Sat", "FBR+-Sat", "T-Fri", "J-Fri", "T-Sat"):
        q = V[b]
        say(f"\n## {b}: v2 {S.ratio(q, 'v2'):.3f}; top 2 cycles carry "
            f"{q.assign(e=np.abs(q.y - q.v2)).groupby(q.recording.str.split('@').str[0].str.split('#').str[0] + '|' + q.cycle.astype(int).astype(str)).e.sum().nlargest(2).sum() / np.abs(q.y - q.v2).sum():.0%} of the error")
        for by in ("unit", "prayer", "now_ph", "hb"):
            t = contrib_table(q, by)
            say(f"   by {by}: " + "  ".join(f"{k} {r.contrib:.3f} (ratio {r.ratio:.2f})" for k, r in t.iterrows()))
        say("   oracles by phase of now: " + "  ".join(
            f"{k}: v2 {S.ratio(g, 'v2'):.2f} now {S.ratio(g, 'O-now'):.2f} move {S.ratio(g, 'O-move'):.2f}"
            for k, g in q.groupby("now_ph") if len(g) > 40))
        say("   oracles by horizon: " + "  ".join(
            f"{k}: v2 {S.ratio(g, 'v2'):.2f} now {S.ratio(g, 'O-now'):.2f} move {S.ratio(g, 'O-move'):.2f}" for k, g in q.groupby("hb")))
        lev_now = np.log(q.groupby("path").h13.first() / q.groupby("path").L_true_now.first())
        say(f"   v2's level error at `now` (log, per path): mean {np.nanmean(lev_now):+.3f}, rms {np.sqrt(np.nanmean(lev_now ** 2)):.3f}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
