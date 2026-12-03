"""
Round 14, task B step 1: a missing bench that tells the truth (reports/round_14_designs.md, section 1).

Pieces
  V1Miss / V2Miss   v1's / v2's MISSING model only (the other kinds' example builders and models are skipped).
                    The simulation RNG is consumed only by random_mask and miss_examples, so the missing
                    training set and model are the same as in the full fit. `verify()` checks this on the real
                    test against the uploaded files (data/submission.csv = v1, submissions/submission_v2.csv).
  build_tx()        bench TX: each real gap cluster of one test day cut into the OTHER test day's released view at
                    the same block index and offset from the block start (+ shifts -3..+3).
  build_tc()        bench TC: each real cluster cut into the other blocks of the SAME day at the same offset.
  run()             fits every method on every fold, caches cache/r14_mb_<bench>.pkl (one DataFrame of missing
                    rows with y, ref, and one column per method).

Run:  python methods/r14_missbench.py verify | tx | tc
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, gaps_of, FRI, SAT  # noqa: E402  (installs the data cache)
import baselines as BL  # noqa: E402
from methods import missing as M  # noqa: E402

HID = {FRI: ("cam_B", "cam_G"), SAT: ("cam_D",)}       # hidden cameras of each real test day
OTHER = {FRI: SAT, SAT: FRI}
LAY = {FRI: "Fri", SAT: "Sat"}


# ---------------------------------------------------------------------------------------------
# missing-only v1 / v2
# ---------------------------------------------------------------------------------------------
class _MissOnly:
    def fit(self, train):
        build, models = self.v1["build"], self.v1["models"]
        saved = {n: getattr(build, n) for n in ("fc_examples", "hf_examples", "hid_examples")}
        for n in saved:
            setattr(build, n, lambda *a, **k: None)
        fit0 = models.Stack.fit

        def fit_ms(s):
            Mx = s.b["MS"]
            s.fM = models.feats(Mx)
            s.mM = models.fit(Mx[s.fM], np.log(Mx.y / Mx.base), Mx.base.clip(2), s.r["MS"])
        models.Stack.fit = fit_ms
        try:
            super().fit(train)
        finally:
            for n, f in saved.items():
                setattr(build, n, f)
            models.Stack.fit = fit0
        return self

    def predict(self, rec, holes):
        out = holes["reference"].values.astype(float).copy()
        m = (holes.kind == "missing").values
        if m.any():
            out[m] = super().predict(rec, holes[m].reset_index(drop=True))
        return out


class V1Miss(_MissOnly, BL.V1Algorithm):
    pass


class V2Miss(_MissOnly, BL.V2Algorithm):
    pass


def verify():
    """V1Miss / V2Miss on the real test vs the uploaded files' missing rows."""
    fold = ev.real_fold()
    full, rel, holes = ev.load_data()
    out = {}
    for name, cls, path in (("v2", V2Miss, "submissions/submission_v2.csv"), ("v1", V1Miss, "data/submission.csv")):
        t0 = time.time()
        a = cls(0).fit(fold.train)
        f = pd.read_csv(os.path.join(ev.ROOT, path)).set_index("id").people
        d = []
        for t in fold.targets:
            h = t.holes
            p = np.round(a.predict(t.view, h[ev.HOLE_COLUMNS]), 3)
            m = (h.kind == "missing").values
            d.append(np.abs(p[m] - f.reindex(h.id[m]).values))
        d = np.concatenate(d)
        out[name] = dict(max_abs_diff=float(d.max()), n=len(d), seconds=round(time.time() - t0))
        print(name, out[name], flush=True)
    return out


# ---------------------------------------------------------------------------------------------
# clusters of the real layout
# ---------------------------------------------------------------------------------------------
def clusters(rec_name: str) -> list:
    """Real missing gaps of one test day (all cameras), grouped into clusters: gaps whose [a-1, e+1] windows
    overlap, inside the same released block. Each cluster: dict(block, off, gaps=[(unit, rel_start, L)])."""
    full, rel, holes = ev.load_data()
    G = gaps_of(holes[holes.recording == rec_name])
    blocks = ev.released_blocks(rel[rec_name])
    starts = np.array([b[0] for b in blocks])
    G["block"] = np.searchsorted(starts, G.a.values, "right") - 1
    G = G.sort_values(["block", "a"]).reset_index(drop=True)
    out = []
    for bi, g in G.groupby("block"):
        cur = None
        for x in g.itertuples(index=False):
            if cur is not None and x.a - 1 <= cur["end"]:
                cur["rows"].append(x)
                cur["end"] = max(cur["end"], x.e + 1)
            else:
                if cur is not None:
                    out.append(cur)
                cur = dict(block=int(bi), rows=[x], end=x.e + 1)
        out.append(cur)
    res = []
    for c in out:
        a0 = min(x.a for x in c["rows"])
        res.append(dict(block=c["block"], off=int(a0 - blocks[c["block"]][0]),
                        gaps=[(x.unit, int(x.a - a0), int(x.n)) for x in c["rows"]],
                        scored=any(x.unit in ev.SCORED_UNITS for x in c["rows"])))
    return res


def _cut(day_name: str, placements: list, tag: str, src_layout: str):
    """Cut clusters into a test day's released view. placements: list of (cluster_id, cluster, start_minute).
    Returns (view, holes) with scorable missing rows only (A-H, not hidden that day, truth released, both ends
    released after cutting everything)."""
    full, rel, holes = ev.load_data()
    R = rel[day_name]
    T = R.values
    V = T.copy()
    cells = []
    for cid, c, s in placements:
        for u, r0, L in c["gaps"]:
            ts = np.arange(s + r0, s + r0 + L)
            if ts[0] < 1 or ts[-1] > 1438:
                continue
            V[ts, ev.UI[u]] = np.nan
            cells.append((cid, u, ts))
    rows = []
    for cid, u, ts in cells:
        j = ev.UI[u]
        if u not in ev.SCORED_UNITS or u in HID[day_name]:
            continue
        if not (np.isfinite(T[ts, j]).all() and np.isfinite(V[ts[0] - 1, j]) and np.isfinite(V[ts[-1] + 1, j])):
            continue
        rows += [(u, int(t), cid) for t in ts]
    name = f"{day_name}#{tag}"
    view = ev.Recording(name, R.day, R.weekday, V)
    h = pd.DataFrame(rows, columns=["unit", "minute_of_day", "cycle"]).drop_duplicates(["unit", "minute_of_day"])
    h["kind"], h["now_minute_of_day"], h["horizon"] = "missing", np.nan, np.nan
    h["recording"], h["day"], h["weekday"], h["layout"] = name, R.day, R.weekday, src_layout
    hhmm = (h.minute_of_day // 60).map("{:02d}".format) + (h.minute_of_day % 60).map("{:02d}".format)
    h["id"] = name + "_" + h.unit + "_" + hhmm
    h["y"] = T[h.minute_of_day.values, h.unit.map(ev.UI).values]
    h["reference"] = ev.released_references(h, view, {})
    h["ref_score"] = h["reference"]
    h = h[np.isfinite(h.reference)].reset_index(drop=True)
    return ev.Target(view, R, h, src_layout)


def _fold(target, day_name):
    full, rel, holes = ev.load_data()
    other = OTHER[day_name]
    tr_rel = {other: rel[other], target.view.name: target.view}
    tr_holes = pd.concat([holes[holes.recording == other], target.holes[ev.HOLE_COLUMNS]], ignore_index=True)
    tr = ev.TrainSet(dict(full), tr_rel, tr_holes[ev.HOLE_COLUMNS], name=f"r14:{target.view.name}", target_week=2)
    return ev.Fold(tr.name, tr, [target])


def build_tx(shifts=range(-3, 4)) -> list:
    """TX: the real clusters of layout day L cut into the other test day at the same block index / offset."""
    full, rel, holes = ev.load_data()
    folds = []
    for src in (FRI, SAT):
        day = OTHER[src]
        blocks = ev.released_blocks(rel[day])
        cl = clusters(src)
        for s in shifts:
            pl = []
            for cid, c in enumerate(cl):
                if c["block"] >= len(blocks):
                    continue
                b = blocks[c["block"]]
                pl.append((f"{LAY[src]}c{cid}", c, int(b[0] + c["off"] + s)))
            folds.append(_fold(_cut(day, pl, f"TX{LAY[src]}{s:+d}", LAY[src]), day))
    return folds


def build_tc(steps=range(1, 12)) -> list:
    """TC: the real clusters of a test day cut into the other blocks of the same day (block + k), same offset."""
    full, rel, holes = ev.load_data()
    folds = []
    for day in (FRI, SAT):
        blocks = ev.released_blocks(rel[day])
        cl = clusters(day)
        for k in steps:
            pl = []
            for cid, c in enumerate(cl):
                bi = (c["block"] + k) % len(blocks)
                pl.append((f"{LAY[day]}c{cid}", c, int(blocks[bi][0] + c["off"])))
            folds.append(_fold(_cut(day, pl, f"TC{k:+d}", LAY[day]), day))
    return folds


# ---------------------------------------------------------------------------------------------
# running the methods
# ---------------------------------------------------------------------------------------------
METHODS = {"v2": lambda: V2Miss(0), "v1": lambda: V1Miss(0), "group": lambda: M.MissingAlgorithm("group", seed=0)}


def run(bench: str, folds: list, methods=METHODS) -> pd.DataFrame:
    path = os.path.join(ev.CACHE_DIR, f"r14_mb_{bench}.pkl")
    done = pd.read_pickle(path) if os.path.exists(path) else None
    parts = []
    for i, f in enumerate(folds):
        t = f.targets[0]
        h = t.holes.copy()
        if done is not None and set(h.id) <= set(done.id) and all(c in done for c in methods):
            parts.append(done[done.id.isin(h.id)])
            continue
        for name, mk in methods.items():
            t0 = time.time()
            a = mk().fit(f.train)
            h[name] = ev.predict_target(a, t)
            print(f"  {bench} fold {i + 1}/{len(folds)} {t.view.name} {name}: {len(h)} rows, {time.time() - t0:.0f} s",
                  flush=True)
        parts.append(h)
        pd.to_pickle(pd.concat(parts, ignore_index=True), path)
    D = pd.concat(parts, ignore_index=True)
    pd.to_pickle(D, path)
    return D


def add_derived(D: pd.DataFrame) -> pd.DataFrame:
    D = D.copy()
    D["M4"] = 0.5 * D.v2 + 0.5 * D.group
    cdh = D.unit.isin(["cam_C", "cam_D", "cam_H"]) & ((D.group - D.reference).abs() < 1e-6)
    D["CDH"] = np.where(cdh, D.v2, D.M4)
    return D


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if what == "verify":
        verify()
    elif what == "tx":
        run("TX", build_tx())
    elif what == "tc":
        run("TC", build_tc())
