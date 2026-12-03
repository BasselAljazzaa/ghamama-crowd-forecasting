"""
Round 22: the missing mix with camera-specific weights on the three missing benches
(reports/round_22_designs.md, section 4.2).

  TX  the real gap clusters of one test day cut into the OTHER test day (the bench that reproduced the board's four
      missing verdicts); TC  the clusters cut into other blocks of the SAME day; T  random gaps inside the test days.
The fresh model (fresh/, frozen in round 20) is run on the TX and TC folds through fresh/ev_adapter.py; its T rows
come from round 20's table. Candidate = (1 - w) x CDH + w x fresh with w(cam_A, cam_E) and w(other cameras).
Output: reports/figures/round22_missing.txt; caches cache/r22/tx_fresh.pkl, cache/r22/tc_fresh.pkl.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from methods import r14_common as C  # noqa: E402
from methods import r14_missbench as MB  # noqa: E402

ev = C.ev
OUT = os.path.join(ev.ROOT, "reports", "figures", "round22_missing.txt")
CDIR = os.path.join(ev.CACHE_DIR, "r22")
TWINS = ["cam_A", "cam_E"]
CHOSEN = (0.5, 0.2)
rng = np.random.default_rng(22)


def fresh_on(folds, name):
    path = os.path.join(CDIR, name)
    if os.path.exists(path):
        return pd.read_pickle(path)
    sys.path.insert(0, os.path.join(ROOT, "fresh"))
    from fresh.ev_adapter import FreshAlgo
    parts = []
    for f in folds:
        t = f.targets[0]
        h = t.holes.copy()
        a = FreshAlgo(0)
        a.fit(f.train)
        h["fresh"] = ev.predict_target(a, t)
        parts.append(h)
    d = pd.concat(parts, ignore_index=True)
    os.makedirs(CDIR, exist_ok=True)
    d.to_pickle(path)
    return d


def tables():
    M = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    T20 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r20_tabs.pkl"))["missing"]
    out = {"TX": M["TX"].merge(fresh_on(MB.build_tx(), "tx_fresh.pkl")[["id", "fresh"]], on="id"),
           "TC": M["TC"].merge(fresh_on(MB.build_tc(), "tc_fresh.pkl")[["id", "fresh"]], on="id"),
           "T": M["T"].merge(T20[T20.bench == "T"][["id", "fresh"]], on="id")}
    return out


def mix(q, wae, wrest):
    w = np.where(q.unit.isin(TWINS), wae, wrest)
    return w * q.fresh + (1 - w) * q.CDH


def real_cluster(q):
    """One event per REAL gap cluster: the shifted / moved copies of a cluster are pooled."""
    c = q.cycle.astype(str) if q.cycle.astype(str).str.contains("c").all() else q.cluster.astype(str)
    return c.values


def main():
    lines = []
    say = C.say_to(lines)
    tabs = tables()
    say("# Round 22: missing mix = (1 - w) x CDH + w x fresh; change of the missing ratio vs CDH (negative = better)")
    for bn, d in tabs.items():
        for lay in ("Fri", "Sat"):
            q = d[d.layout == lay]
            den = np.abs(q.y - q.ref_score).sum()
            say(f"  {bn}-{lay}: rows {len(q)}, on {q.day.iloc[0]}; ratios v2 {np.abs(q.y - q.v2).sum() / den:.3f} group "
                f"{np.abs(q.y - q.group).sum() / den:.3f} CDH {np.abs(q.y - q.CDH).sum() / den:.3f} fresh "
                f"{np.abs(q.y - q.fresh).sum() / den:.3f}")
    rows = {}
    for wae, wrest in ((0.2, 0.2), (0.35, 0.35), (0.5, 0.0), (0.5, 0.2), (0.5, 0.35), (0.75, 0.0), (0.75, 0.2), (1.0, 0.2)):
        r = {}
        for bn, d in tabs.items():
            for lay in ("Fri", "Sat"):
                q = d[d.layout == lay]
                den = np.abs(q.y - q.ref_score).sum()
                r[f"{bn}-{lay}"] = (np.abs(q.y - mix(q, wae, wrest)).sum() - np.abs(q.y - q.CDH).sum()) / den
        r["worst"] = max(r.values())
        rows[f"w(A,E) {wae:.2f}  w(others) {wrest:.2f}"] = r
    say("\n## Weights (chosen before upload: A/E 0.50, others 0.20)")
    say(pd.DataFrame(rows).T.round(3).to_string())

    say("\n## The chosen mix: interval from resampling REAL gap clusters (copies of one cluster pooled)")
    for bn in ("TX", "TC"):
        d = tabs[bn]
        for lay in ("Fri", "Sat"):
            q = d[d.layout == lay].copy()
            den = np.abs(q.y - q.ref_score).sum()
            q["g"] = (np.abs(q.y - mix(q, *CHOSEN)) - np.abs(q.y - q.CDH)) / den
            g = q.groupby(real_cluster(q)).g.sum()
            bs = [g.values[rng.integers(0, len(g), len(g))].sum() for _ in range(4000)]
            ch = g[g.abs() > 1e-9]
            say(f"  {bn}-{lay}: {g.sum():+.3f} [{np.percentile(bs, 5):+.3f}, {np.percentile(bs, 95):+.3f}]; real clusters "
                f"{len(g)}, changed {len(ch)}, better {int((ch < 0).sum())}; largest gain {ch.min():+.3f}, largest loss {ch.max():+.3f}")
    say("\n## Per camera, the chosen mix (ratio of the camera's rows: CDH -> mix; share of the bench's reference error)")
    for bn, d in tabs.items():
        for lay in ("Fri", "Sat"):
            q = d[d.layout == lay]
            den = np.abs(q.y - q.ref_score).sum()
            cells = []
            for u, z in q.groupby("unit"):
                dz = np.abs(z.y - z.ref_score).sum()
                cells.append(f"{u[-1]} {np.abs(z.y - z.CDH).sum() / dz:.2f}->{np.abs(z.y - mix(z, *CHOSEN)).sum() / dz:.2f} ({dz / den:.0%})")
            say(f"  {bn}-{lay}: " + "  ".join(cells))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
