"""
Round 14, task B steps 2-4: score the missing ideas (designs section 4) on TX, TC, T and J against CDH, the
dissection (where the missing error lives), the oracle / noise floor. Writes reports/figures/round14_ideas.txt and
cache/r14_ideas.pkl.

Benches: TX / TC (methods/r14_missbench.py: v2, v1, group cached; KS and LAG fitted here on the same folds), T (round 3
static test-week folds) and J (both_weeks_jit) with v2 / group from the round 3 caches.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to  # noqa: E402
from methods import r14_missbench as MB  # noqa: E402
from methods import r14_truth as TR  # noqa: E402
from methods.r14_missing import KSMissing, LagGroup  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round14_ideas.txt")
CACHE = os.path.join(ev.CACHE_DIR, "r14_ideas.pkl")
IDEAS = ["KS", "LAG", "KS½", "CDHx"]


def smooth_truth(target, h, w=5):
    """5-minute centred mean of the target's truth at each row (the gap's own truth included)."""
    T = pd.DataFrame(target.truth.values, columns=ev.UNITS).rolling(w, center=True, min_periods=1).mean().values
    return T[h.minute_of_day.values.astype(int), h.unit.map(ev.UI).values]


def fit_new(folds, base: pd.DataFrame | None):
    parts = []
    for f in folds:
        t = f.targets[0] if len(f.targets) == 1 else None
        for tg in f.targets:
            h = tg.holes[(tg.holes.kind == "missing") & tg.holes.unit.isin(ev.SCORED_UNITS)]
            if not len(h):
                continue
            tt = ev.Target(tg.view, tg.truth, h.reset_index(drop=True), tg.layout)
            ks = KSMissing(0).fit(f.train)
            lg = LagGroup(0).fit(f.train)
            x = tt.holes[["id"]].copy()
            x["KS"] = ev.predict_target(ks, tt)
            x["LAG"] = ev.predict_target(lg, tt)
            x["floor"] = smooth_truth(tt, tt.holes)
            parts.append(x)
    X = pd.concat(parts, ignore_index=True)
    return X


def bench_tables(names=("TX", "TC", "T", "J")):
    out = {}
    for name in [n for n in ("TX", "TC") if n in names]:
        p = os.path.join(ev.CACHE_DIR, f"r14_mb_{name}.pkl")
        if not os.path.exists(p):
            continue
        D = TR.new_bench(name)
        folds = MB.build_tx() if name == "TX" else MB.build_tc()
        X = fit_new(folds, D)
        out[name] = D.merge(X, on="id", how="inner")
    for name, design in [x for x in (("T", "testweek"), ("J", "both_weeks_jit")) if x[0] in names]:
        D = TR.old_bench(design)
        folds = ev.build_testweek_folds() if design == "testweek" else ev.build_folds(design)
        if design == "testweek":
            folds = [f for f in folds if "#S+" in f.targets[0].view.name]
        X = fit_new(folds, D)
        out[name] = D.merge(X, on="id", how="inner")
    for n, D in out.items():
        D["KS½"] = 0.5 * D.v2 + 0.5 * D.KS
        nopart = (D.group - D.reference).abs() < 1e-6
        D["CDHx"] = np.where(nopart, D.v2, D.M4)
        out[n] = TR.add_gap_ids(D)
    return out


def paired(D, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = D.groupby("cluster")
    den = g.apply(lambda x: np.abs(x.y - x.ref_score).sum(), include_groups=False).values
    ea = g.apply(lambda x: np.abs(x.y - x[a]).sum(), include_groups=False).values
    eb = g.apply(lambda x: np.abs(x.y - x[b]).sum(), include_groups=False).values
    k = len(den)
    d = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        d.append((ea[i].sum() - eb[i].sum()) / den[i].sum())
    d = np.array(d)
    return ea.sum() / den.sum(), (ea.sum() - eb.sum()) / den.sum(), d.std(), (d < 0).mean()


def main(names=("TX", "TC", "T", "J")):
    lines = []
    say = say_to(lines)
    B = bench_tables(names)
    pd.to_pickle(B, CACHE)
    say("# Round 14 task B: missing ideas vs CDH (the current missing part). ratio (diff vs CDH ± sd, P(better));"
        " bootstrap over gap clusters")
    for n, D in B.items():
        for lay in ("Fri", "Sat", "All"):
            d = D if lay == "All" else D[D.layout == lay]
            if not len(d):
                continue
            r = TR.ratios(d)
            cells = [f"CDH {r['CDH']:.3f}", f"v2 {r['v2']:.3f}", f"group {r['group']:.3f}", f"M4 {r['M4']:.3f}"]
            for m in IDEAS:
                p = paired(d, m, "CDH")
                cells.append(f"{m} {p[0]:.3f} ({p[1]:+.3f} ± {p[2]:.3f}, P {p[3]:.2f})")
            fl = float(np.abs(d.y - d.floor).sum() / np.abs(d.y - d.ref_score).sum())
            say(f"{n}-{lay} ({len(d)} rows, {d.cluster.nunique()} clusters): " + "; ".join(cells) + f"; FLOOR {fl:.3f}")
    # pre-registered choice (section 4.2)
    if "TX" in B:
        D = B["TX"]
        cand = []
        for m in IDEAS:
            pf = paired(D[D.layout == "Fri"], m, "CDH")
            pa = paired(D, m, "CDH")
            ok = pf[1] < 0 and pa[1] < 0
            cand.append((pa[0], m, ok, pf[1], pa[1]))
            say(f"choice: {m}: TX-Fri diff {pf[1]:+.4f}, TX pooled diff {pa[1]:+.4f}, pooled ratio {pa[0]:.4f} -> "
                f"{'eligible' if ok else 'not eligible'}")
        el = sorted([c for c in cand if c[2]])
        say(f"UPLOAD CANDIDATE: {el[0][1] if el else 'none (no missing file)'}")
    # dissection on TX and T (CDH): camera, length, position in the prayer cycle
    say("\n# Dissection of CDH's missing error (share of the reference error; CDH ratio; floor ratio)")
    for n in ("TX", "T", "TC"):
        if n not in B:
            continue
        D = B[n].copy()
        den = np.abs(D.y - D.ref_score)
        tot = den.sum()
        D["phase"] = [phase(d, m) for d, m in zip(D.day, D.minute_of_day)]
        D["Lb"] = pd.cut(D.gap.map(D.groupby("gap").size()), [0, 5, 10, 99], labels=["L1-5", "L6-10", "L11+"])
        for col in ("unit", "Lb", "phase"):
            cells = []
            for k, idx in D.groupby(col, observed=True).groups.items():
                d0 = den.loc[idx].sum()
                cells.append(f"{k}: {d0 / tot:.2f} / CDH {np.abs(D.y - D.CDH).loc[idx].sum() / d0:.2f} / floor "
                             f"{np.abs(D.y - D.floor).loc[idx].sum() / d0:.2f}")
            say(f"{n} by {col}: " + " | ".join(cells))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def phase(day, m):
    p = ev.prayer_times(day)
    best = min(("dhuhr", "asr", "maghrib", "isha"), key=lambda k: abs(m - p[k]))
    dm = m - p[best]
    tag = "pre" if dm < -15 else ("0-30" if dm < 30 else ("30-60" if dm < 60 else "60+"))
    return f"{best[:3]}{tag}"


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("TX", "TC", "T", "J"))
