"""
Round 28, task B: Sat 12's storm evening and Saturday hidden D (static kind: benches T and J are valid).

Sat 12 had a gust front at 17:00 and thunderstorms nearby at 20:00 (METAR OEMA, tmp/r27/weather/oema_metar_notes.md),
the hours of round 26's unexplained Sat 12 jumps (B 17:41, D 20:22, G 21:07). Saturday D's hidden estimate reads Sat 12
as a SOURCE: LV-CL's D/anchor ratios (evening blocks pool every weekday; midday blocks Saturdays only), and H6's two
learned halves (v2 and the `prayer` family) are trained on it. Variants (Sat 12 only as a source, never as a target):
  S     LV-CL with every recording of 2026-09-12 blanked from CUT (16:45) on   (D ratios)
  Sh    half weight: the log-mean of LV and S                                  (down-weighted ratios)
  P     H6 refitted (v2 and `prayer`) with Sat 12 blanked from CUT in training, LV-CL with the normal sources (patterns)
  PS    P and S together
  lvl   pick 2's level lever: LV x (sum v2' / sum v2) over the cell, v2' = v2 refitted as in P (level estimate)
Cells: T Fri 18 D (testweek S folds, 3 replicas: D masked all day on Fri 18) and J (both_weeks_jit) Sat 5 D and Sat 12 D.
On J Sat 12 the target is Sat 12 itself, so S/Sh are no-ops there by construction (a no-harm check for P).
Output: cache/r28/satd_<design>_<fold>.pkl; summary by `python methods/r28_satd.py table`.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r10_level as LV  # noqa: E402

CUT = int(os.environ.get("WX_CUT", "1005"))       # 16:45
STORM_DAY = "2026-09-12"
OUT = os.path.join(ev.CACHE_DIR, "r28")
assert os.path.abspath(OUT).startswith(ev.ROOT)


def blank(rec):
    if rec.day != STORM_DAY:
        return rec
    v = np.array(rec.values, float)
    v[CUT:] = np.nan
    return ev.Recording(rec.name, rec.day, rec.weekday, v)


def masked_train(tr, keep=()):
    """Sat 12 blanked from CUT in the training days and released views, except the fold's own target views (keep)."""
    return ev.TrainSet({k: blank(r) for k, r in tr.full.items()},
                       {k: (r if k in keep else blank(r)) for k, r in tr.released.items()},
                       tr.holes, name=tr.name + "#noS12eve", target_week=tr.target_week)


def fold_list():
    out = []
    for i, f in enumerate(ev.build_testweek_folds()):
        if "#S+" in f.name and f.targets[0].layout == "Fri":
            out.append(("testweek", i))
    for i, f in enumerate(ev.build_folds("both_weeks_jit")):
        if any(((t.holes.kind == "hidden") & (t.holes.unit == "cam_D")).any() for t in f.targets):
            out.append(("both_weeks_jit", i))
    return out


def _fold(design, i):
    return ev.build_testweek_folds()[i] if design == "testweek" else ev.build_folds(design)[i]


def job(args):
    design, i = args
    path = os.path.join(OUT, f"satd_{design}_{i}.pkl")
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    from baselines import V2Algorithm
    f = _fold(design, i)
    trm = masked_train(f.train, keep={t.view.name for t in f.targets})
    fits = {"": (V2Algorithm(0).fit(f.train), H.HiddenAlgorithm(0, hidden="prayer", partner_fc=False).fit(f.train)),
            "m": (V2Algorithm(0).fit(trm), H.HiddenAlgorithm(0, hidden="prayer", partner_fc=False).fit(trm))}
    out = []
    for t in f.targets:
        h = t.holes
        h = h[(h.kind == "hidden") & (h.unit == "cam_D")].copy()
        if not len(h):
            continue
        if "ref_score" not in h:
            h["ref_score"] = h["reference"]
        hc = h[ev.HOLE_COLUMNS]
        for k, (v2, pr) in fits.items():
            h["v2" + k] = np.asarray(v2.predict(t.view, hc), float)
            h["pr" + k] = np.asarray(pr.predict(t.view, hc), float)
            h["H6" + k] = 0.5 * h["v2" + k] + 0.5 * h["pr" + k]
        src = LV.hidden_sources(f, t)
        srcm = [blank(s) for s in src]
        h["LV"] = LV.hidden_variants(t.view, h, "cam_D", h.H6.values, src)["LV-CL"].values
        h["S"] = LV.hidden_variants(t.view, h, "cam_D", h.H6.values, srcm)["LV-CL"].values
        h["Sh"] = np.exp(0.5 * np.log(h.LV) + 0.5 * np.log(h.S))
        h["P"] = LV.hidden_variants(t.view, h, "cam_D", h.H6m.values, src)["LV-CL"].values
        h["PS"] = LV.hidden_variants(t.view, h, "cam_D", h.H6m.values, srcm)["LV-CL"].values
        h["lvl"] = h.LV * h.v2m.sum() / h.v2.sum()
        h["fold"] = f.name
        h["design"] = design
        out.append(h)
    df = pd.concat(out, ignore_index=True)
    df.to_pickle(path)
    return path, time.time() - t0


def run(workers=6):
    os.makedirs(OUT, exist_ok=True)
    jobs = fold_list()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for p, s in ex.map(job, jobs):
            print(os.path.basename(p), f"{s:.0f}s", flush=True)


def real_effect():
    """Size of S on the real Saturday D hidden rows of pick 1's hidden part (H6 + LV-CL), per evening/midday."""
    from methods import compose as CO
    h6 = CO.source("H6")
    full, rel, holes = ev.load_data()
    h = holes[(holes.kind == "hidden") & (holes.recording == CO.SAT) & (holes.unit == "cam_D")].copy()
    h["H6"] = h6.reindex(h.id).values
    src = list(full.values()) + [rel[CO.FRI]]
    a = LV.hidden_variants(rel[CO.SAT], h, "cam_D", h.H6.values, src)["LV-CL"].values
    b = LV.hidden_variants(rel[CO.SAT], h, "cam_D", h.H6.values, [blank(s) for s in src])["LV-CL"].values
    return h.assign(LV=a, S=b)


def table():
    import glob
    d = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT, "satd_*.pkl")))], ignore_index=True)
    rng = np.random.default_rng(28)
    lines = []

    def ratio(g, c):
        return (g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum()
    lines.append("# Round 28 task B: Sat 12 evening (from %02d:%02d) removed as a SOURCE for Saturday-type hidden D" % (CUT // 60, CUT % 60))
    lines.append("# change of the hidden D ratio vs LV (= H6 + LV-CL, pick 1's method); 90% interval over released blocks")
    cells = {"T Fri 18 D": d[(d.design == "testweek")], "J Sat 5 D": d[(d.design == "both_weeks_jit") & (d.day == "2026-09-05")],
             "J Sat 12 D": d[(d.design == "both_weeks_jit") & (d.day == "2026-09-12")]}
    for name, g in cells.items():
        g = g.copy()
        g["blk"] = g.fold + "|" + g.recording + "|" + g.cycle.astype(str)     # one released block of one replica
        B = g.blk.unique()
        idx = {b: np.flatnonzero(g.blk.values == b) for b in B}
        s = f"{name:11s} n {len(g):5d} LV {ratio(g, 'LV'):.3f} H6 {ratio(g, 'H6'):.3f}"
        for c in ("S", "Sh", "P", "PS", "lvl"):
            dd = []
            for _ in range(1000):
                q = g.iloc[np.concatenate([idx[b] for b in rng.choice(B, len(B))])]
                dd.append(ratio(q, c) - ratio(q, "LV"))
            ev_ = g[g.minute_of_day >= CUT]
            s += f" | {c} {ratio(g, c) - ratio(g, 'LV'):+.3f} [{np.quantile(dd, .05):+.3f},{np.quantile(dd, .95):+.3f}] (eve {ratio(ev_, c) - ratio(ev_, 'LV'):+.3f})"
        lines.append(s)
        lines.append("   level of each column / truth: " + "  ".join(f"{c} {g[c].sum() / g.y.sum():.3f}" for c in ("LV", "S", "P", "PS", "lvl")))
    return d, lines


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif sys.argv[1] == "list":
        print(fold_list())
    elif sys.argv[1] == "table":
        _, L = table()
        print("\n".join(L))
