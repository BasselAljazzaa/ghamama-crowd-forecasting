"""
Round 29, F1: Jumu'ah exit timing (Friday forward kinds).

Bench: J Friday folds (real Friday layout transplanted on Fri 4 / Fri 11, five jitters each) and TL Fri 18 folds (real
`now` geometry inside the Fri 18 released blocks; the Jumu'ah block 767-787 holds the exit peak / early decline).
For each fold v2 is fitted once; the Friday target's forecast and hidden-future rows of the Jumu'ah cycles
(now - Jumu'ah adhan in [-10, 70]) are predicted with the target day's Jumu'ah clock moved by s minutes
(r16_common.clock {day: {"dhuhr": s}}; on Friday "dhuhr" is the Jumu'ah adhan), s in -6, -3, 0, +3, +6, and:
  fit   s = onset fitted (r15 A3 template, leaders A/E/F) on the target's released rows <= now, minus the prior
        (mean Jumu'ah onset of the fold's full training Fridays); used only if the onset is <= now - 3 (else s = 0)
  orac  s = the target day's TRUE onset minus the prior (bench diagnostic only)
Hidden-future: v2 and AFR (r13_afr.afr_target from the visible cameras' v2 forecasts at the same `now`, computed
under the same clock, so the source windows are prayer-warped with the moved adhan); AFR = geo(v2, AFR_x).
Output: cache/r29/jum/<bench>_<i>.pkl;  `python methods/r29_jumua.py run [workers]`, `... table`.
"""
from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import r15_delays as D15  # noqa: E402
from methods import r12_surge as SS  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r29", "jum")
assert os.path.abspath(OUT).startswith(ev.ROOT)
SHIFTS = (-6, -3, 0, 3, 6)
JWIN = (-10, 70)


def jum_prior(full):
    return R.prior_of(R.exit_priors(full), "jumuah", "Fri")


def jum_fit(values, day, full, upto):
    """Leaders' Jumu'ah onset (minutes after OUR adhan) fitted on rows <= upto; NaN if not observed by upto - 3."""
    P = R._ORIG_PT(day)
    E = P["dhuhr"] + SS.R8F.EXP_END["jumuah"]
    f = D15.fit_exit(values, E, "jumuah", R.templates(full), "Fri", upto=upto)
    if f is None or f[0] > upto - R.MIN_LEAD:
        return np.nan
    return float(f[0] - P["dhuhr"])


def jum_true(truth):
    X = D15.true_exits({truth.name: truth})
    if not len(X):
        return np.nan
    G = D15.group_table(X)
    G = G[(G.grp == "AEF") & (G.c == "jumuah")]
    return float(G.d_on.iloc[0]) if len(G) else np.nan


def bench_folds(bench):
    if bench == "TL":
        from methods import r28_tl as TL
        return [(i, f) for i, f in enumerate(TL.folds()) if f.targets[0].layout == "Fri"]
    return [(i, f) for i, f in enumerate(ev.build_folds("both_weeks_jit"))]


def afr_rows(t, f, h, col):
    from methods import r13_afr as A
    fc = h[(h.kind == "forecast")].rename(columns={col: "v2x"})[["recording", "now_minute_of_day", "unit", "horizon", "v2x"]]
    fc = fc.rename(columns={"v2x": "v2"})
    srcs = list(f.train.full.values()) + [r for n, r in f.train.released.items() if n != t.view.name]
    return A.afr_target(ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings), srcs, fc)


def job(args):
    bench, i = args
    path = os.path.join(OUT, f"{bench}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = dict(bench_folds(bench))[i]
    targets = [t for t in f.targets if t.layout == "Fri"]
    a = V2Algorithm(0).fit(f.train)
    prior = jum_prior(f.train.full)
    out = []
    for t in targets:
        day = t.view.day
        P = R._ORIG_PT(day)
        h = t.holes[t.holes.kind.isin(ev.FORWARD_KINDS) & t.holes.unit.isin(ev.SCORED_UNITS)].copy()
        rel = h.now_minute_of_day - P["dhuhr"]
        h = h[(rel >= JWIN[0]) & (rel <= JWIN[1])].copy()
        if not len(h):
            continue
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        h = h.reset_index(drop=True)
        tt = ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings)
        onset_fit = {int(n): jum_fit(t.view.values, day, f.train.full, int(n)) for n in h.now_minute_of_day.unique()}
        true_on = jum_true(t.truth) if t.truth is not None else np.nan
        h["prior"], h["true_on"] = prior, true_on
        h["fit_on"] = h.now_minute_of_day.astype(int).map(onset_fit)
        h["s_fit"] = np.where(np.isfinite(h.fit_on), h.fit_on - prior, 0.0)
        s_orac = true_on - prior if np.isfinite(true_on) else 0.0
        need = {f"s{s:+d}": float(s) for s in SHIFTS}
        for v in np.unique(np.round(h.s_fit.values, 3)):
            need[f"fit{v:+.3f}"] = float(v)
        need["orac"] = float(s_orac)
        for name, s in need.items():
            with R.clock_fixref({day: {"dhuhr": s}}):
                h[name] = ev.predict_target(a, tt)
                hf = h.kind == "hidden-future"
                if hf.any():
                    x = afr_rows(t, f, h, name).reindex(h.id[hf]).values
                    v = h.loc[hf, name].values
                    h.loc[hf, "afr_" + name] = np.where(np.isfinite(x), np.exp(0.5 * np.log(np.clip(v, .5, None)) + 0.5 * np.log(np.clip(x, .5, None))), v)
        fitcols = {v: f"fit{v:+.3f}" for v in np.unique(np.round(h.s_fit.values, 3))}
        sel = np.round(h.s_fit.values, 3)
        h["fit"] = [h.at[k, fitcols[s]] for k, s in zip(h.index, sel)]
        if "afr_s+0" in h:
            h["afr_fit"] = [h.at[k, "afr_" + fitcols[s]] if h.at[k, "kind"] == "hidden-future" else np.nan for k, s in zip(h.index, sel)]
        h = h.drop(columns=[c for c in h.columns if c.startswith("fit+") or c.startswith("fit-") or c.startswith("afr_fit+") or c.startswith("afr_fit-")])
        h["s_orac"] = s_orac
        h["rel_now"] = h.now_minute_of_day - P["dhuhr"]
        h["cyc"] = np.where(h.rel_now > 25, "post", "pre")
        h["bench"], h["fold"], h["target"] = bench, f.name, t.view.name
        out.append(h)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    df.to_pickle(path)
    return path, time.time() - t0


def run(workers=10):
    os.makedirs(OUT, exist_ok=True)
    jobs = [("J", i) for i, f in bench_folds("J") if any(t.layout == "Fri" for t in f.targets)]
    jobs += [("TL", i) for i, _ in bench_folds("TL")]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def table():
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "*.pkl")))], ignore_index=True)
    M = M[M.ref_score.notna()]
    lines = []
    say = lines.append
    say("# Round 29 F1: Jumu'ah clock sensitivity and the fitted-onset fix. Ratio of the cell; columns = change vs s+0 (v2)")
    on = M.groupby(["bench", "target", "rel_now"]).agg(prior=("prior", "first"), true_on=("true_on", "first"),
                                                       fit_on=("fit_on", "first")).reset_index()
    say("\n## onsets (minutes after our Jumu'ah adhan): prior, truth, fitted on rows <= now")
    say(on.round(1).to_string(index=False))
    cols = [f"s{s:+d}" for s in SHIFTS] + ["fit", "orac"]
    for kind in ("forecast", "hidden-future"):
        for (bn, cyc), q in M[M.kind == kind].groupby(["bench", "cyc"]):
            say(f"\n## {bn} {kind} cycle {cyc} (n {len(q)}, folds {q.fold.nunique()}): ratio v2 {ratio(q, 's+0'):.3f}")
            pre = "" if kind == "forecast" else "afr_"
            if kind == "hidden-future":
                say(f"   AFR at s+0: {ratio(q, 'afr_s+0'):.3f}")
            rows = []
            for tg, g in [("ALL", q)] + list(q.groupby("target")):
                base = ratio(g, pre + "s+0")
                rows.append([tg] + [round(ratio(g, pre + c) - base, 3) if (pre + c) in g and g[pre + c].notna().all() else np.nan for c in cols]
                            + [round(g.s_fit.mean(), 1), round(g.s_orac.mean(), 1)])
            say(pd.DataFrame(rows, columns=["target"] + cols + ["s_fit", "s_orac"]).to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(ev.ROOT, "reports", "figures", "round29_jumua.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif sys.argv[1] == "table":
        table()
    elif sys.argv[1] == "one":
        print(job((sys.argv[2], int(sys.argv[3]))))
