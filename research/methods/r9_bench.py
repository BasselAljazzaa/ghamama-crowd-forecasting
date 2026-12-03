"""
Round 9: every bench number and verdict, by the rules in reports/round_09_designs.md (section 2).

Inputs (cached):
  cache/r9_fh__{dense,both_weeks_jit,testweek}.pkl   methods/r9_models.py (forecast + hidden-future)
  cache/r9_flows__{both_weeks_jit,testweek}.pkl      methods/r9_flows_run.py (hidden)
  r5_bench / r4_hidden__testweek / v2 / miss_group caches (current parts)
Output: reports/figures/round9_numbers.txt and cache/r9_parts.pkl (per-hole bench columns of the
current and the candidate parts, used for the combined-file estimate).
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
from methods import r8_stats as St  # noqa: E402
from methods import r9_fbench as FB  # noqa: E402
from methods import r9_errormap as EM  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round9_numbers.txt")
RICH_DAYS = ("2026-09-04", "2026-09-05")
_buf = io.StringIO()
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
HBINS = [0, 5, 10, 15]


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def cache(name):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, name))


def verdict(name, cond: dict, veto: dict, predicted: str):
    ok = all(p[1] < 0 for p in cond.values())
    harms = [k for k, p in veto.items() if St.harm(p)]
    acc = ok and not harms
    say(f"  VERDICT {name}: predicted {predicted}; condition {'met' if ok else 'NOT met'} "
        f"({', '.join(f'{k} {p[1]:+.3f}' for k, p in cond.items())}); harm: {', '.join(harms) or 'none'} -> "
        f"{'ACCEPTED' if acc else 'rejected'}")
    return acc


def line(label, checks: dict):
    say(f"  {label:10s} " + "  ".join(f"{k} {St.fmt(p)}" for k, p in checks.items()))


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------
def load_fh():
    from methods import r9_models as M9
    J = M9.finish(cache("r9_fh__both_weeks_jit.pkl"))
    D = M9.finish(cache("r9_fh__dense.pkl"))
    T = M9.finish(cache("r9_fh__testweek.pkl"))
    for X in (J, D, T):
        X["train"] = np.where(X.day.isin(RICH_DAYS) | X.day.isin(("2026-09-18", "2026-09-19")), "rich", "sparse")
        X["hbin"] = pd.cut(X.horizon, HBINS, labels=["h1-5", "h6-10", "h11-15"]).astype(str)
        X["phase"] = EM.phase(X)
        X["pgrp"] = np.where(X.phase.isin(["-30..0 (prayer)", "0..15 (exit rises)", "15..30 (exit peak)", "30..60 (decay)"]),
                             "exit", "calm")
    # FBR weights (J rich) and FBR+ weights (dense), post-stratified to the real phase mix per layout
    Jf = J[J.kind == "forecast"]
    w, _ = FB.fbr_weights(Jf)
    J["w_fbr"] = 0.0
    J.loc[Jf.index, "w_fbr"] = w
    Df = D[D.kind == "forecast"].copy()
    Df["train"] = "rich"
    wd, unc = FB.fbr_weights(Df)
    D["w"] = 0.0
    D.loc[Df.index, "w"] = wd
    return J, D, T, unc


def sanity(J, T):
    v2J = cache("v2__both_weeks_jit__fold_full__s0.pkl").holes.set_index("id").pred
    v2T = cache("v2__testweek__fold_full__s0.pkl").holes.set_index("id").pred
    for name, X, ref in (("J", J, v2J), ("T", T, v2T)):
        d = np.abs(X.v2.values - ref.reindex(X.id).values)
        say(f"sanity {name}: refitted v2 vs cached v2 bench run, max |diff| = {np.max(d):.2e} on {len(X)} forward holes "
            f"({int(X.fallback.sum())} use v2's reference fallback)")


# ---------------------------------------------------------------------------------------
def forecast(J, D, T, unc):
    say("\n=== Forecast (ideas 3, 6): ratio (paired diff vs v2 ± std, P(better)) ===")
    say(f"FBR+ (dense): real phase share not covered: Fri {unc['Fri']:.0%}, Sat {unc['Sat']:.0%}")
    for lay in ("Sat", "Fri"):
        d = D[(D.kind == "forecast") & (D.layout == lay)]
        say(f"  FBR+ {lay}: {len(d)} holes, {d.recording.nunique()} shifted copies, v2 {St.ratio(d, 'v2', d.w):.3f} (raw {St.ratio(d, 'v2'):.3f})")
    out = {}
    for c in ("F-LL", "F-SAT"):
        chk = {}
        for lay in ("Sat", "Fri"):
            j = J[(J.kind == "forecast") & (J.layout == lay)]
            jr, js = j[j.train == "rich"], j[j.train == "sparse"]
            d = D[(D.kind == "forecast") & (D.layout == lay)]
            t = T[(T.kind == "forecast") & (T.layout == lay)]
            chk[f"FBR-{lay}"] = St.paired(jr, c, "v2", jr.w_fbr)
            chk[f"FBR+-{lay}"] = St.paired(d, c, "v2", d.w)
            chk[f"T-{lay}"] = St.paired(t, c, "v2")
            chk[f"Jsp-{lay}"] = St.paired(js, c, "v2")
        out[c] = chk
        say(f"\n{c}:")
        line("Sat", {k: v for k, v in chk.items() if k.endswith("Sat")})
        line("Fri", {k: v for k, v in chk.items() if k.endswith("Fri")})
        pred = {"F-LL": "FBR-Sat -0.003..-0.010", "F-SAT": "FBR-Sat -0.003..-0.010"}[c]
        out[c]["accepted"] = verdict(c, {k: chk[k] for k in ("FBR-Sat", "FBR+-Sat")},
                                     {k: chk[k] for k in ("FBR-Fri", "FBR+-Fri", "T-Sat", "T-Fri", "Jsp-Sat") if c != "F-SAT" or "Sat" in k},
                                     pred)
        # where does it act? per camera on FBR+-Sat
        d = D[(D.kind == "forecast") & (D.layout == "Sat")]
        say("    FBR+-Sat per camera (v2 -> " + c + "): " + "  ".join(
            f"{u[-1]} {St.ratio(q, 'v2', q.w):.3f}->{St.ratio(q, c, q.w):.3f}" for u, q in d.groupby("unit")))
        say("    FBR+-Sat per phase: " + "  ".join(
            f"{p} {St.ratio(q, 'v2', q.w):.3f}->{St.ratio(q, c, q.w):.3f}" for p, q in d.groupby("phase") if q.w.sum() > 0))
    return out


# ---------------------------------------------------------------------------------------
def fit_blend(df, raw, keys):
    """w per group (keys) minimising sum |y - (w raw + (1 - w) b)| on df; returns dict (tuple keys).
    Holes where the model has no value (v2's reference fallback) are left out of the fit."""
    W = {}
    df = df[np.isfinite(df[raw])]
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        y, m, b = g.y.values, g[raw].values, g.b.values
        loss = [np.abs(y - np.clip(w * m + (1 - w) * b, 0, None)).sum() for w in W_GRID]
        W[k] = float(W_GRID[int(np.argmin(loss))])
    return W


def apply_blend(df, raw, keys, W, default=0.8):
    keys = [keys] if isinstance(keys, str) else list(keys)
    k = df[keys].apply(tuple, axis=1)
    assert set(k) <= set(W), f"blend groups without a weight: {set(k) - set(W)}"
    w = k.map(W).astype(float).values
    p = np.clip(w * df[raw].values + (1 - w) * df.b.values, 0, None)
    return np.where(np.isfinite(p), p, df.reference.values)      # v2's fallback where the model has no value


def blends(J, D, T, base_fc="v2", base_hf="v2"):
    """Idea 5: fit on J-sparse, confirm on FBR+ and T. base_* = the accepted model (column prefix)."""
    say(f"\n=== Idea 5: blend weights fitted on J-sparse (forecast base {base_fc}, hidden-future base {base_hf}) ===")
    res = {}
    specs = (("F-BL", "forecast", base_fc, ["hbin"]), ("F-BLP", "forecast", base_fc, ["hbin", "pgrp"]),
             ("HF-BL", "hidden-future", base_hf, ["hbin"]))
    for name, kind, base, keys in specs:
        raw = f"{base}_raw" if base != "v2" else "v2_raw"
        src = J[(J.kind == kind) & (J.train == "sparse")]
        W = fit_blend(src, raw, keys)
        say(f"{name}: weights {W}")
        ref_col = base
        for X in (J, D, T):
            sel = (X.kind == kind).values
            X[name] = X[ref_col]
            X.loc[sel, name] = apply_blend(X[sel], raw, keys if len(keys) > 1 else keys[0], W)
        chk = {}
        for lay in ("Sat", "Fri"):
            d = D[(D.kind == kind) & (D.layout == lay)]
            t = T[(T.kind == kind) & (T.layout == lay)]
            j = J[(J.kind == kind) & (J.layout == lay)]
            chk[f"FBR+-{lay}"] = St.paired(d, name, ref_col, d.w if kind == "forecast" else None)
            chk[f"T-{lay}"] = St.paired(t, name, ref_col)
            chk[f"J-{lay}"] = St.paired(j, name, ref_col)
        line("Sat", {k: v for k, v in chk.items() if k.endswith("Sat")})
        line("Fri", {k: v for k, v in chk.items() if k.endswith("Fri")})
        acc = verdict(name, {k: chk[k] for k in ("FBR+-Sat", "T-Sat")}, {k: chk[k] for k in ("FBR+-Fri", "T-Fri")},
                      {"F-BL": "w lower at h1-5, -0.002..-0.008", "F-BLP": "slightly better than F-BL",
                       "HF-BL": "about equal"}[name])
        res[name] = dict(W=W, chk=chk, accepted=acc, keys=keys, raw=raw, base=ref_col)
    return res


# ---------------------------------------------------------------------------------------
def hidden_future(J, D, T):
    say("\n=== Hidden-future (idea 3): ratio (paired diff vs v2 ± std, P(better)) ===")
    chk = {}
    for lay in ("Sat", "Fri"):
        j = J[(J.kind == "hidden-future") & (J.layout == lay)]
        d = D[(D.kind == "hidden-future") & (D.layout == lay)]
        t = T[(T.kind == "hidden-future") & (T.layout == lay)]
        chk[f"J-{lay}"] = St.paired(j, "HF-LL", "v2")
        chk[f"FBR+-{lay}"] = St.paired(d, "HF-LL", "v2")
        chk[f"T-{lay}"] = St.paired(t, "HF-LL", "v2")
        say(f"  {lay}: v2 J {St.ratio(j, 'v2'):.3f}  FBR+ {St.ratio(d, 'v2'):.3f}  T {St.ratio(t, 'v2'):.3f}")
        say("    by horizon (J): " + "  ".join(f"{b} {St.ratio(q, 'v2'):.3f}->{St.ratio(q, 'HF-LL'):.3f}" for b, q in j.groupby("hbin")))
        say("    by phase (J):   " + "  ".join(f"{b} {St.ratio(q, 'v2'):.3f}->{St.ratio(q, 'HF-LL'):.3f}" for b, q in j.groupby("phase")))
        say(f"    level (sum pred / sum truth) J: v2 {j.v2.sum() / j.y.sum():.3f}, HF-LL {j['HF-LL'].sum() / j.y.sum():.3f}")
    line("Sat", {k: v for k, v in chk.items() if k.endswith("Sat")})
    line("Fri", {k: v for k, v in chk.items() if k.endswith("Fri")})
    acc = verdict("HF-LL", {k: chk[k] for k in ("J-Sat", "FBR+-Sat")},
                  {k: chk[k] for k in ("J-Fri", "FBR+-Fri", "T-Sat", "T-Fri")}, "h1-5 better, J-Sat -0.01..-0.03")
    return dict(chk=chk, accepted=acc)


# ---------------------------------------------------------------------------------------
def hidden():
    say("\n=== Hidden (idea 4, flows): ratio (paired diff vs H6 ± std, P(better)) ===")
    Rb, logs, v2tw = R6.load()
    safe_bw, _ = R6.build(Rb, logs, "recipe")                       # H6 (+ Fri B recipe), as the safe file
    h6 = safe_bw.holes[safe_bw.holes.kind == "hidden"].set_index("id").pred
    L = R6.l1_factors(logs)
    FJ = cache("r9_flows__both_weeks_jit.pkl")
    FJ["H6"] = h6.reindex(FJ.id).values
    # Friday B: the file applies the Friday B factor to whatever the hidden part is; replay the same recipe
    fb = (FJ.layout == "Fri") & (FJ.unit == "cam_B")
    fac = np.array([L[(r, "cam_B")][0] for r in FJ.recording[fb]])
    for v in ("NMF", "NMF-k2", "NMF-k4", "NMF-nolag"):
        FJ.loc[fb, v] = FJ.loc[fb, v].values * fac
        FJ[v + "+H6"] = 0.5 * FJ[v] + 0.5 * FJ.H6
    tw, store = cache("r4_hidden__testweek.pkl")[:2]
    FT = cache("r9_flows__testweek.pkl")
    v2T = v2tw.holes.set_index("id").pred
    FT["H6"] = 0.5 * np.array([store[i]["prayer"] for i in FT.id]) + 0.5 * v2T.reindex(FT.id).values
    for v in ("NMF", "NMF-k2", "NMF-k4", "NMF-nolag"):
        FT[v + "+H6"] = 0.5 * FT[v] + 0.5 * FT.H6
    res = {}
    for lay in ("Sat", "Fri"):
        j, t = FJ[FJ.layout == lay], FT[FT.layout == lay]
        say(f"  {lay}: H6 J {St.ratio(j, 'H6'):.3f}  T {St.ratio(t, 'H6'):.3f}")
        for v in ("NMF", "NMF+H6", "NMF-k2", "NMF-k4", "NMF-nolag", "NMF-k2+H6", "NMF-k4+H6", "NMF-nolag+H6"):
            res[(lay, v)] = (St.paired(j, v, "H6"), St.paired(t, v, "H6"))
            say(f"    {v:13s} J {St.fmt(res[(lay, v)][0])}   T {St.fmt(res[(lay, v)][1])}   level J {j[v].sum() / j.y.sum():.3f} (H6 {j.H6.sum() / j.y.sum():.3f})")
    acc = {}
    for v, pred in (("NMF", "worse (0.70-0.85)"), ("NMF+H6", "about equal to slightly better")):
        acc[v] = verdict(f"HD-{v}", {"J-Sat": res[("Sat", v)][0]},
                         {"J-Fri": res[("Fri", v)][0], "T-Sat": res[("Sat", v)][1], "T-Fri": res[("Fri", v)][1]}, pred)
    return FJ, FT, acc


# ---------------------------------------------------------------------------------------
def missing():
    say("\n=== Missing M-CDH (round 8 carry-over): ratio (paired diff vs M4 ± std, P(better)) ===")
    from methods import r8_missing as M
    out = {}
    for code, design in (("T", "testweek"), ("J", "both_weeks_jit")):
        h = M.bench(design)
        cdh = h.unit.isin(["cam_C", "cam_D", "cam_H"]) & h.no_partner
        h["M-CDH"] = np.where(cdh, h.v2, h.M4)
        out[code] = h
        for lay in ("Sat", "Fri"):
            g = h[h.layout == lay]
            out[(code, lay)] = St.paired(g, "M-CDH", "M4")
            say(f"  {code}-{lay}: M4 {St.ratio(g, 'M4'):.3f}  M-CDH {St.fmt(out[(code, lay)])}  (gated {int(cdh[h.layout == lay].sum())} holes)")
    for s in (1, 2):
        v2 = cache(f"v2__both_weeks_jit__fold_full__s{s}.pkl").holes
        gr = cache(f"miss_group__both_weeks_jit__fold_full__s{s}.pkl").holes.set_index("id").pred
        h = v2[v2.kind == "missing"].copy().rename(columns={"pred": "v2"})
        h["group"] = gr.reindex(h.id).values
        h["M4"] = 0.5 * h.v2 + 0.5 * h.group
        np_ = np.abs(h.group - h.reference) < 1e-6
        h["M-CDH"] = np.where(h.unit.isin(["cam_C", "cam_D", "cam_H"]) & np_, h.v2, h.M4)
        for lay in ("Sat", "Fri"):
            g = h[h.layout == lay]
            out[(f"Js{s}", lay)] = St.paired(g, "M-CDH", "M4")
            say(f"  J seed {s} {lay}: M-CDH {St.fmt(out[(f'Js{s}', lay)])}")
    vetoes = {f"{a}-{b}": out[(a, b)] for a, b in (("T", "Fri"), ("J", "Sat"), ("J", "Fri"), ("Js1", "Sat"),
                                                   ("Js1", "Fri"), ("Js2", "Sat"), ("Js2", "Fri"))}
    acc = verdict("M-CDH", {"T-Sat": out[("T", "Sat")]}, vetoes, "T-Sat -0.003..-0.005")
    return out, acc


def main():
    J, D, T, unc = load_fh()
    sanity(J, T)
    fc = forecast(J, D, T, unc)
    hf = hidden_future(J, D, T)
    base_fc = "F-SAT" if fc["F-SAT"]["accepted"] and not fc["F-LL"]["accepted"] else \
        ("F-LL" if fc["F-LL"]["accepted"] and not fc["F-SAT"]["accepted"] else "v2")
    bl = blends(J, D, T, "v2", "v2")
    FJ, FT, hd = hidden()
    ms, m_acc = missing()
    pd.to_pickle(dict(J=J, D=D, T=T, FJ=FJ, FT=FT, MS=ms, fc=fc, hf=hf, bl=bl, hd=hd, m_acc=m_acc, base_fc=base_fc),
                 os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
