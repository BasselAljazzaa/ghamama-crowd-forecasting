"""
Round 13, step 3: score the hidden-future candidates (reports/round_13_designs.md, section 3) and the SSD timing
oracles; build the real-test candidate columns.
Inputs: cache/r13_hf_tables.pkl (methods/r13_hf.py), cache/r13_hf_ideas__{J,T,D,R}.pkl (methods/r13_hf_ideas.py),
cache/r9_fh__real.pkl (v2's raw model and baseline on the real test).
Output: reports/figures/round13_hf_numbers.txt, cache/r13_hf_parts.pkl
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r9_models as M9  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_hf_numbers.txt")
PARTS = os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl")
CANDS = ["LVB", "SSD", "LLR", "HB"]
COND = ["T-Fri", "T-Sat", "J-Sat", "FBR+-Sat"]
STRONG = ["T-Fri", "J-Sat"]
VETO = ["J-Fri", "FBR+-Fri"]
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def geo(a, b, wa=0.5):
    a, b = np.clip(np.asarray(a, float), 0.5, None), np.clip(np.asarray(b, float), 0.5, None)
    return np.exp(wa * np.log(a) + (1 - wa) * np.log(b))


def add_cols(df, I):
    I = I.set_index("id")
    for c in ("lvb_L", "lvb_n", "h13", "SSD_x", "SSD-Ot_x", "SSD-Otl_x", "LLR_x", "ssd_dlt", "ssd_otrue"):
        df[c] = I[c].reindex(df.id).values
    ok = np.isfinite(df.lvb_L) & (df.h13 > 0)
    for lam, name in ((0.5, "LVB"), (0.3, "LVB.3"), (0.7, "LVB.7")):
        df[name] = np.where(ok, df.v2 * np.exp(lam * (df.lvb_L - np.log(df.h13.clip(1e-6)))), df.v2)
    for c, name in (("SSD_x", "SSD"), ("SSD-Ot_x", "SSD-Ot"), ("SSD-Otl_x", "SSD-Otl"), ("LLR_x", "LLR")):
        df[name] = np.where(np.isfinite(df[c]), geo(df.v2, df[c]), df.v2)
    df["SSD-Otl alone"] = np.where(np.isfinite(df["SSD-Otl_x"]), df["SSD-Otl_x"], df.v2)
    raw_ok = np.isfinite(df.v2_raw) & np.isfinite(df.b)
    df["HB"] = np.where(raw_ok & (df.horizon <= 5), np.clip(0.5 * df.v2_raw + 0.5 * df.b, 0, None), df.v2)
    for c in CANDS:
        df[f"chg_{c}"] = (np.abs(df[c] - df.v2) > 1e-9).astype(int)
    return df


def views(B):
    out = {}
    for lay in ("Sat", "Fri"):
        out[f"J-{lay}"] = B["J"][B["J"].layout == lay]
        out[f"FBR+-{lay}"] = B["D"][B["D"].layout == lay]
        out[f"T-{lay}"] = B["T"][B["T"].layout == lay]
    return out


def verdict(V, c, base="v2"):
    res = {b: S.paired(V[b], c, base) for b in COND + VETO}
    ok = all(res[b][1] < 0 for b in COND) and all(res[b][3] >= 0.80 for b in STRONG)
    harm = [b for b in VETO if S.harm(res[b])]
    return ok and not harm, harm, res


def real_table():
    _, _, holes = ev.load_data()
    h = holes[(holes.kind == "hidden-future") & holes.unit.isin(ev.SCORED_UNITS)].copy().reset_index(drop=True)
    h["layout"] = h.recording.map({v: k for k, v in ev.LAYOUTS.items()})
    v2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    h["v2"] = v2.reindex(h.id).values
    f = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_fh__real.pkl"))).set_index("id")
    h["v2_raw"], h["b"] = f.v2_raw.reindex(h.id).values, f.b.reindex(h.id).values
    assert np.nanmax(np.abs(f.v2.reindex(h.id).round(3).values - h.v2.values)) < 5e-4, "r9 real v2 != v2 file"
    return h


def main():
    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_tables.pkl"))
    B = {b: add_cols(T[b].copy(), pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r13_hf_ideas__{b}.pkl"))) for b in ("J", "T", "D")}
    R = add_cols(real_table(), pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_ideas__R.pkl")))
    V = views(B)
    say("# Round 13 step 3: hidden-future candidates vs v2 (ratio; paired diff +- std, P(better)); rule: designs section 3")
    say("share of holes changed: " + "  ".join(f"{c} " + "/".join(f"{V[b][f'chg_{c}'].mean():.2f}" for b in COND) for c in CANDS)
        + "   (T-Fri / T-Sat / J-Sat / FBR+-Sat)")
    say(f"{'v2':10s}" + "".join(f"{b:>10s} {S.ratio(V[b], 'v2'):.3f}" for b in COND + VETO))
    acc = {}
    for c in CANDS:
        ok, harm, res = verdict(V, c)
        acc[c] = ok
        say(f"\n{c}: " + ("ACCEPTED" if ok else "rejected") + (f" (harm: {', '.join(harm)})" if harm else ""))
        for b in COND + VETO:
            say(f"   {b:9s} {S.fmt(res[b])}" + ("  <- condition" if b in COND else "  <- veto") + ("  (P >= .80 needed)" if b in STRONG else ""))
    say("\n## sensitivities (not selectable): diff vs v2")
    for c in ("LVB.3", "LVB.7"):
        say(f"   {c:8s} " + "  ".join(f"{b} {S.ratio(V[b], c) - S.ratio(V[b], 'v2'):+.3f}" for b in COND + VETO))
    say("\n## SSD timing oracles (hidden camera's TRUE onset; + true level at `now`), diff vs v2")
    for c in ("SSD", "SSD-Ot", "SSD-Otl", "SSD-Otl alone"):
        say(f"   {c:14s} " + "  ".join(f"{b} {S.ratio(V[b], c) - S.ratio(V[b], 'v2'):+.3f}" for b in COND + VETO))
    for b in ("J-Sat", "FBR+-Sat", "T-Fri"):
        q = V[b]
        m = np.isfinite(q["SSD-Ot_x"])
        if m.any():
            say(f"   {b}: onset estimate vs truth (min, relative to E): est {np.nanmedian(q.ssd_dlt[m]):+.1f} (deviation from prior); "
                f"|error| median {np.nanmedian(np.abs(q.ssd_dlt[m] - (q.ssd_otrue[m] - q.ssd_otrue[m].median()))):.1f}")
    # LVB: does the block level fix the level at now?
    say("\n## LVB: level error at `now` (log, per path; truth = mean of the 5 minutes up to `now`)")
    for b in COND + VETO:
        q = V[b].groupby("path").first()
        e_v2 = np.log(q.h13 / q.L_true_now)
        e_lv = q.lvb_L - np.log(q.L_true_now)
        ok = np.isfinite(e_v2) & np.isfinite(e_lv)
        say(f"   {b:9s} paths {ok.sum():4d}: v2 mean {e_v2[ok].mean():+.3f} rms {np.sqrt((e_v2[ok] ** 2).mean()):.3f} | block anchors "
            f"mean {e_lv[ok].mean():+.3f} rms {np.sqrt((e_lv[ok] ** 2).mean()):.3f} | corr {np.corrcoef(e_v2[ok], e_lv[ok])[0, 1]:.2f}"
            f" | 50/50 rms {np.sqrt(((0.5 * e_v2[ok] + 0.5 * e_lv[ok]) ** 2).mean()):.3f}")
    say("\n## real test: rows changed per candidate (Fri B,G / Sat D)")
    for c in CANDS:
        say(f"   {c:4s} " + "  ".join(f"{lay} {int(R[R.layout == lay][f'chg_{c}'].sum())}/{(R.layout == lay).sum()}" for lay in ("Fri", "Sat"))
            + "  mean log change " + "  ".join(f"{lay} {np.mean(np.log(np.clip(R[R.layout == lay][c], .5, None) / np.clip(R[R.layout == lay].v2, .5, None))):+.3f}" for lay in ("Fri", "Sat")))
    pd.to_pickle(dict(B=B, R=R, acc=acc), PARTS)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
