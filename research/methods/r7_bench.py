"""
Round 7: every bench number of Tasks A and B, judged by the rule in reports/round_07_designs.md.

Inputs (cached runs):
  cache/r7_ts__<design>.pkl       methods/r7_run_ts.py         (time-series methods)
  cache/r7_v2var__<design>.pkl    methods/r7_run_v2variants.py (learner swaps, per-group models)
  cache/v2__<design>__fold_full__s0.pkl, cache/r6_missing.pkl    (v2, M4 from earlier rounds)
Output: reports/figures/round7_numbers.txt

Conventions
* Ratio = MAE(method) / MAE(organizers' reference) on the bench holes, per layout (Fri, Sat).
* "diff" = ratio(method) - ratio(base); std and P(better) from 2,000 paired bootstrap draws over
  `now` cycles (ev._boot_draws: jitter copies and test-week replicates move together).
* Where a time-series method cannot run (too little history, VAR without complete last minutes),
  its prediction falls back to the hole's reference; the share is reported.
* Hidden-future: compared at matched level (round 6): per (recording, now, camera) cycle, every
  shape is rescaled so that its mean over the cycle's horizons equals v2's.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round7_numbers.txt")
DESIGNS = {"J": "both_weeks_jit", "T": "testweek"}
TS_METHODS = ("LL", "LLT", "ARIMA", "VAR", "CB_S", "CB_B", "C2", "C2G", "C2P", "TFM")
NBOOT = 2000
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def cached(name):
    p = os.path.join(ev.CACHE_DIR, name)
    return pd.read_pickle(p) if os.path.exists(p) else None


def v2_preds(design) -> pd.Series:
    return cached(f"v2__{design}__fold_full__s0.pkl").holes.set_index("id").pred


def ratio(df, col, kind, lay):
    g = df[(df.kind == kind) & (df.layout == lay)]
    return float(np.abs(g.y - g[col]).mean() / np.abs(g.y - g.ref_score).mean())


def paired(df, a, b, kind, n=NBOOT, seed=0) -> dict:
    """lay -> (ratio a, diff a-b, std, P(a better))."""
    g = df[df.kind == kind]
    D = ev._boot_draws(g, [a, b], n, seed)
    out = {}
    for lay in ("Fri", "Sat"):
        if (lay, kind) not in D[a]:
            continue
        d = D[a][(lay, kind)] - D[b][(lay, kind)]
        ra, rb = ratio(g, a, kind, lay), ratio(g, b, kind, lay)
        out[lay] = (ra, ra - rb, float(d.std()), float((d < 0).mean()))
    return out


def fmt(p):
    r, d, s, pb = p
    return f"{r:6.3f} ({d:+.3f} ± {s:.3f}, P={pb:.2f})"


def harm(p) -> bool:
    """Clear harm (designs file, section 2): P(better) < 0.20 or worse by more than 2 std."""
    _, d, s, pb = p
    return pb < 0.20 or d > 2 * s


# ---------------------------------------------------------------------------------------
# Window phase (where `now` sits relative to the last adhan of the bench day)
# ---------------------------------------------------------------------------------------
def phase(day, now):
    p = ev.prayer_times(day)
    after = [now - p[k] for k in ev.DAY_PRAYERS if now - p[k] >= 0]
    m = min(after) if after else -1
    if 0 <= m <= 15:
        return "adhan+0..15"
    if 15 < m <= 60:
        return "adhan+16..60"
    return "other"


def add_phase(df):
    fwd = np.isfinite(df.now_minute_of_day)
    key = df.day[fwd] + "|" + df.now_minute_of_day[fwd].astype(int).astype(str)
    ph = {k: phase(k.split("|")[0], int(k.split("|")[1])) for k in key.unique()}
    df["phase"] = "static"
    df.loc[fwd, "phase"] = key.map(ph)
    return df


# ---------------------------------------------------------------------------------------
# Task A: time-series methods
# ---------------------------------------------------------------------------------------
def load_ts(code):
    design = DESIGNS[code]
    df = cached(f"r7_ts__{design}.pkl")
    if df is None:
        return None
    df = df.copy()
    tfm = cached(f"r7_tfm__{design}.pkl")           # TimesFM, run separately (methods/r7_run_ts.py --tfm)
    df["TFM"] = tfm.set_index("id").TFM.reindex(df.id).values if tfm is not None else df.reference
    df["v2"] = v2_preds(design).reindex(df.id).values
    assert np.isfinite(df.v2).all()
    fb = {}
    for m in TS_METHODS:
        bad = ~np.isfinite(df[m].astype(float)) & df.kind.isin(ev.FORWARD_KINDS)
        fb[m] = float(bad[df.kind == "forecast"].mean())
        df.loc[bad & (df.kind == "forecast"), m] = df.reference[bad & (df.kind == "forecast")]
    for m in ("C2", "C2P", "LL"):
        df[f"v2+{m}"] = 0.5 * df.v2 + 0.5 * df[m]
    df["ref"] = df.reference
    return add_phase(df), fb


def task_a_forecast(TS):
    say("\n=== Task A: forecast, time-series methods (ratio; diff vs v2 ± std, P(better)) ===")
    cols = ["ref", "v2"] + list(TS_METHODS) + ["v2+C2", "v2+C2P", "v2+LL"]
    verdicts = {}
    for code, (df, fb) in TS.items():
        f = df[df.kind == "forecast"]
        say(f"\n-- bench {code} ({DESIGNS[code]}), {len(f)} forecast holes; fallback to reference: "
            + ", ".join(f"{m} {100 * v:.1f}%" for m, v in fb.items() if v > 0))
        for c in cols:
            if c == "v2":
                say(f"{c:8s} Fri {ratio(f, c, 'forecast', 'Fri'):6.3f}   Sat {ratio(f, c, 'forecast', 'Sat'):6.3f}")
                continue
            p = paired(f, c, "v2", "forecast")
            say(f"{c:8s} Fri {fmt(p['Fri'])}   Sat {fmt(p['Sat'])}")
            verdicts.setdefault(c, {})[code] = p
    say("\nAcceptance (forecast rule: better than v2 on J-Sat AND T-Sat; no clear harm on J-Fri, T-Fri):")
    for c, v in verdicts.items():
        if c == "ref" or len(v) < 2:
            continue
        better = v["J"]["Sat"][1] < 0 and v["T"]["Sat"][1] < 0
        harms = [f"{k}-Fri" for k in ("J", "T") if harm(v[k]["Fri"])]
        say(f"  {c:8s} J-Sat {v['J']['Sat'][1]:+.3f}  T-Sat {v['T']['Sat'][1]:+.3f}  "
            f"{'BETTER on both' if better else 'not better on both'}; harm: {harms or 'none'}"
            f"  -> {'PASSES 1-3' if better and not harms else 'rejected'}")
    return verdicts


def task_a_phase(TS):
    say("\n=== Forecast ratio by window phase (where `now` sits after the last adhan) ===")
    cols = ["v2", "LL", "ARIMA", "VAR", "C2", "C2P", "v2+C2P"]
    for code, (df, _) in TS.items():
        f = df[df.kind == "forecast"]
        for lay in ("Fri", "Sat"):
            g = f[f.layout == lay]
            rows = []
            for ph, w in g.groupby("phase"):
                share = np.abs(w.y - w.ref_score).sum() / np.abs(g.y - g.ref_score).sum()
                rows.append([ph, len(w), f"{share:.2f}"] + [f"{ratio(w.assign(layout=lay), c, 'forecast', lay):.3f}" for c in cols])
            say(f"\n-- {code}-{lay}: phase, holes, share of reference error, then ratios of " + ", ".join(cols))
            for r in rows:
                say("   " + "  ".join(str(x) for x in r))


def task_a_cameras(TS):
    say("\n=== Forecast ratio per camera (J and T, Sat) ===")
    cols = ["v2", "LL", "C2", "C2P", "v2+C2P"]
    for code, (df, _) in TS.items():
        f = df[(df.kind == "forecast") & (df.layout == "Sat")]
        say(f"-- {code}-Sat: camera, share of reference error, ratios of " + ", ".join(cols))
        for u, w in f.groupby("unit"):
            share = np.abs(w.y - w.ref_score).sum() / np.abs(f.y - f.ref_score).sum()
            say(f"   {u}  {share:.2f}  " + "  ".join(f"{ratio(w, c, 'forecast', 'Sat'):.3f}" for c in cols))


def task_a_hf(TS):
    say("\n=== Hidden-future at matched level (bench J; shape only, level = v2's per cycle) ===")
    if "J" not in TS:
        return {}
    df = TS["J"][0]
    h = df[df.kind == "hidden-future"].copy()
    key = h.recording + "|" + h.now_minute_of_day.astype(int).astype(str) + "|" + h.unit
    L = h.groupby(key).v2.transform("mean")
    h["FLAT"] = L
    for m in TS_METHODS:
        s = h[m]
        ok = np.isfinite(s).groupby(key).transform("all")
        h[f"HF-{m}"] = np.where(ok, L * s / s.groupby(key).transform("mean"), L)
    h["HF-MIX"] = 0.5 * h.v2 + 0.5 * h["HF-C2P"]
    out = {}
    for c in ["FLAT"] + [f"HF-{m}" for m in TS_METHODS] + ["HF-MIX"]:
        p = paired(h, c, "v2", "hidden-future")
        out[c] = p
        flag = "PASSES 1-3" if p["Sat"][1] < 0 and not harm(p["Fri"]) else "rejected"
        say(f"{c:9s} Fri {fmt(p['Fri'])}   Sat {fmt(p['Sat'])}   -> {flag}")
    say(f"v2 itself: Fri {ratio(h, 'v2', 'hidden-future', 'Fri'):.3f}  Sat {ratio(h, 'v2', 'hidden-future', 'Sat'):.3f}")
    by_h = h.assign(hb=pd.cut(h.horizon, [0, 5, 10, 15]))
    for lay in ("Fri", "Sat"):
        say(f"  {lay} by horizon (v2 / FLAT / HF-C2P):")
        for hb, w in by_h[by_h.layout == lay].groupby("hb", observed=True):
            say(f"    {hb}: " + " / ".join(f"{ratio(w, c, 'hidden-future', lay):.3f}" for c in ("v2", "FLAT", "HF-C2P")))
    return out


def task_a_missing(TS):
    say("\n=== Missing: Kalman smoothers (K1 local level, K2 local linear trend) ===")
    R6 = cached("r6_missing.pkl")
    for code, (df, _) in TS.items():
        m = df[df.kind == "missing"].copy()
        r6 = R6[DESIGNS[code]]
        for name, col in (("interp", "interp"), ("M0 v2", "v2m"), ("M4 v2+group", "M4")):
            m[col] = r6[name].holes.set_index("id").pred.reindex(m.id).values
        for c in ("K1", "K2"):
            bad = ~np.isfinite(m[c])
            m.loc[bad, c] = m.reference[bad]
        m["K1+M4"] = 0.5 * m.K1 + 0.5 * m.M4
        say(f"-- bench {code}: ratio, then diff vs interpolation and vs M4")
        for c in ("interp", "v2m", "M4", "K1", "K2", "K1+M4"):
            pi, pm = paired(m, c, "interp", "missing"), paired(m, c, "M4", "missing")
            say(f"   {c:6s} Fri {pi['Fri'][0]:.3f} (vs interp {pi['Fri'][1]:+.3f}, vs M4 {pm['Fri'][1]:+.3f} P={pm['Fri'][3]:.2f})"
                f"   Sat {pi['Sat'][0]:.3f} (vs interp {pi['Sat'][1]:+.3f}, vs M4 {pm['Sat'][1]:+.3f} P={pm['Sat'][3]:.2f})")


# ---------------------------------------------------------------------------------------
# Task A5 and Task B: v2 variants
# ---------------------------------------------------------------------------------------
def load_v2var(code):
    df = cached(f"r7_v2var__{DESIGNS[code]}.pkl")
    if df is None:
        return None
    df = df.copy()
    cache = v2_preds(DESIGNS[code]).reindex(df.id).values
    say(f"[{code}] v2 column vs cached v2: max |diff| = {np.nanmax(np.abs(df.v2.values - cache)):.6f}")
    return add_phase(df)


def task_a5_b(V):
    from methods.r7_v2variants import FC_VARIANTS, MS_VARIANTS
    say("\n=== Task A5 (same features, other learners) and Task B (per-group), forecast ===")
    verdicts = {}
    for code, df in V.items():
        f = df[df.kind == "forecast"]
        say(f"-- bench {code}: v2 Fri {ratio(f, 'v2', 'forecast', 'Fri'):.3f}  Sat {ratio(f, 'v2', 'forecast', 'Sat'):.3f}")
        for c in FC_VARIANTS:
            p = paired(f, c, "v2", "forecast")
            verdicts.setdefault(c, {})[code] = p
            say(f"   {c:9s} Fri {fmt(p['Fri'])}   Sat {fmt(p['Sat'])}")
    if len(V) == 2:
        say("Acceptance (forecast rule):")
        for c, v in verdicts.items():
            better = v["J"]["Sat"][1] < 0 and v["T"]["Sat"][1] < 0
            harms = [f"{k}-Fri" for k in ("J", "T") if harm(v[k]["Fri"])]
            say(f"  {c:9s} {'BETTER on both Sat' if better else 'not better on both Sat'}; harm: {harms or 'none'}"
                f" -> {'PASSES 1-3' if better and not harms else 'rejected'}")
    say("\nPer camera (Sat), B-AEF vs v2:")
    for code, df in V.items():
        f = df[(df.kind == "forecast") & (df.layout == "Sat")]
        say(f"  {code}: " + "  ".join(f"{u[-1]} {ratio(w, 'v2', 'forecast', 'Sat'):.3f}->{ratio(w, 'B-AEF', 'forecast', 'Sat'):.3f}"
                                     for u, w in f.groupby("unit")))
    say("\n=== Task B, missing: per-group v2 missing model, alone and inside M4 ===")
    R6 = cached("r6_missing.pkl")
    for code, df in V.items():
        m = df[df.kind == "missing"].copy()
        r6 = R6[DESIGNS[code]]
        grp = r6["M1 group"].holes.set_index("id").pred.reindex(m.id).values
        m["M4"] = 0.5 * m.v2 + 0.5 * grp
        for c in MS_VARIANTS:
            m[f"M4[{c}]"] = 0.5 * m[c] + 0.5 * grp
        say(f"-- bench {code}: v2 missing Fri {ratio(m, 'v2', 'missing', 'Fri'):.3f} Sat {ratio(m, 'v2', 'missing', 'Sat'):.3f};"
            f" M4 Fri {ratio(m, 'M4', 'missing', 'Fri'):.3f} Sat {ratio(m, 'M4', 'missing', 'Sat'):.3f}")
        for c, base in [(c, "v2") for c in MS_VARIANTS] + [(f"M4[{c}]", "M4") for c in MS_VARIANTS]:
            p = paired(m, c, base, "missing")
            say(f"   {c:12s} vs {base:3s} Fri {fmt(p['Fri'])}   Sat {fmt(p['Sat'])}")


def main():
    TS = {}
    for code in DESIGNS:
        x = load_ts(code)
        if x is not None:
            TS[code] = x
    V = {}
    for code in DESIGNS:
        x = load_v2var(code)
        if x is not None:
            V[code] = x
    if TS:
        task_a_forecast(TS)
        task_a_phase(TS)
        task_a_cameras(TS)
        task_a_hf(TS)
        task_a_missing(TS)
    if V:
        task_a5_b(V)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
