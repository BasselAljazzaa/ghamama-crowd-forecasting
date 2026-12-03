"""
Round 10: checks that have no bench truth for D (reports/round_10_designs.md, section 2).

  IM1  proxy test: C and H play the hidden camera on the real test days (visible on both days with
       I-M). Block level from the big-camera climatology (LV-CL's L) with and without I-M anchors (whose
       ratios come from the other test day). RMS of the log block error against the released truth.
  IM2  within-Friday leave-one-block-out for D: I-M anchors' ratios from Friday's OTHER blocks.
  R1   the real test: LV-CL / LV-CLu against H6, v2 and the hedge, per block (Saturday D, Friday B, G).
Output: reports/figures/round10_checks.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r10_level as LV  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round10_checks.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def block_levels(view, u, msets, sources, im_sources=None, im_loo=False):
    """(L big anchors, L big + I-M) per minute set."""
    Vt = view.values
    hidden = [c for c in LV.SCORED if not np.isfinite(Vt[:, ev.UI[c]]).any()]
    anchors = [c for c in LV.SCORED if c not in hidden]
    rows = LV.anchor_table(Vt, view.day, view.weekday, u, msets, sources, anchors, 5)
    var = LV.pooled_var(rows)
    L, _, _ = LV.combine(rows, len(msets), var=var)
    if im_sources is None:
        return L, L
    ims = [c for c in LV.IM if np.isfinite(Vt[:, ev.UI[c]]).any()]
    wmed = float(np.median([1.0 / (v + LV.V0) for v in var.values()])) if var else 1.0
    rows_im = []
    for i, M in enumerate(msets):
        src = im_sources(i) if im_loo else im_sources
        rows_im += [(i, Y, ly, r) for (_, Y, ly, r) in LV.anchor_table(Vt, view.day, view.weekday, u, [M], src, ims, 5,
                                                                       weekday_rule=not im_loo)]
    Lim, _, _ = LV.combine(rows + rows_im, len(msets), var=var, extra_w={c: wmed for c in LV.IM})
    return L, Lim


def im1():
    say("== IM1: proxy test, C and H as the hidden camera (blocks with I-M released) ==")
    full, rel, _ = ev.load_data()
    res = []
    for lay, r in ev.LAYOUTS.items():
        o = [rel[x] for x in ev.LAYOUTS.values() if x != r][0]
        for X in ("cam_C", "cam_H"):
            V = rel[r].values.copy()
            truth = V[:, ev.UI[X]].copy()
            V[:, ev.UI[X]] = np.nan
            view = ev.Recording(rel[r].name + "#no" + X, rel[r].day, rel[r].weekday, V)
            blocks = [b[np.isfinite(truth[b])] for b in ev.released_blocks(rel[r])]
            ims = [i for i, b in enumerate(blocks) if len(b) >= 5 and
                   np.isfinite(V[b][:, [ev.UI[c] for c in LV.IM]]).sum(0).max() >= 5]
            msets = [blocks[i] for i in ims]
            L, Lim = block_levels(view, X, msets, list(full.values()) + [o], im_sources=[o])
            for j, i in enumerate(ims):
                ly = np.log(np.mean(truth[msets[j]]))
                res.append(dict(day=lay, cam=X, blk=i, e_big=L[j] - ly, e_im=Lim[j] - ly, w=np.mean(truth[msets[j]])))
    R = pd.DataFrame(res)
    for (d, c), g in R.groupby(["day", "cam"]):
        rb, ri = np.sqrt(np.mean(g.e_big ** 2)), np.sqrt(np.mean(g.e_im ** 2))
        say(f"  {d} {c}: RMS big-camera climatology {rb:.3f}  + I-M {ri:.3f}  change {100 * (ri / rb - 1):+.0f}%  blocks {len(g)}")
    say(R.round(3).to_string(index=False))
    return R


def im2():
    say("\n== IM2: within-Friday leave-one-block-out for D (I-M ratios from Friday's other blocks) ==")
    full, rel, _ = ev.load_data()
    r = ev.LAYOUTS["Fri"]
    V = rel[r].values.copy()
    truth = V[:, ev.UI["cam_D"]].copy()
    V[:, ev.UI["cam_D"]] = np.nan
    view = ev.Recording(r + "#noD", rel[r].day, rel[r].weekday, V)
    blocks = [b[np.isfinite(truth[b])] for b in ev.released_blocks(rel[r])]
    ims = [i for i, b in enumerate(blocks) if len(b) >= 5 and np.isfinite(V[b][:, [ev.UI[c] for c in LV.IM]]).sum(0).max() >= 5]
    msets = [blocks[i] for i in ims]

    # A block-specific ratio cannot be left out of its own block, so the I-M ratio for block j is the
    # DAY-LEVEL ratio log(mean D / mean Y) over Friday's other I-M blocks (the best a one-day relation
    # can do); it is combined with the big-camera climatology exactly as in LV-IM.
    Vt = view.values
    anchors = [c for c in LV.SCORED if np.isfinite(Vt[:, ev.UI[c]]).any()]
    rows = LV.anchor_table(Vt, view.day, view.weekday, "cam_D", msets, list(full.values()), anchors, 5)
    var = LV.pooled_var(rows)
    L, _, _ = LV.combine(rows, len(msets), var=var)
    wmed = float(np.median([1.0 / (v + LV.V0) for v in var.values()]))
    e = []
    for j, i in enumerate(ims):
        others = np.concatenate([msets[k] for k in range(len(msets)) if k != j])
        extra = []
        for Y in LV.IM:
            y = Vt[msets[j], ev.UI[Y]]
            ok = np.isfinite(truth[others]) & np.isfinite(Vt[others, ev.UI[Y]])
            if np.isfinite(y).sum() < 5 or ok.sum() < 10:
                continue
            c = np.log(truth[others][ok].mean() / Vt[others, ev.UI[Y]][ok].mean())
            extra.append((j, Y, float(np.log(np.nanmean(y))), [c]))
        Lj, _, _ = LV.combine([x for x in rows if x[0] == j] + extra, len(msets), var=var,
                              extra_w={c: wmed for c in LV.IM})
        ly = np.log(np.mean(truth[msets[j]]))
        e.append((i, L[j] - ly, Lj[j] - ly))
        say(f"  block {i}: error big {L[j] - ly:+.3f}  big + I-M {Lj[j] - ly:+.3f}  (I-M anchors {len(extra)})")
    Lim = None  # noqa: F841
    E = np.array([[a, b] for _, a, b in e])
    say(f"  RMS: big {np.sqrt(np.mean(E[:, 0] ** 2)):.3f}  big + I-M {np.sqrt(np.mean(E[:, 1] ** 2)):.3f}")


def r1():
    say("\n== R1: the real test, per block (means over the hidden holes of the block) ==")
    sys.path.insert(0, os.path.join(ev.ROOT, "methods"))
    from methods import compose as C
    h6 = C.source("H6")
    v2 = C.source("v2")
    R = LV.run_hidden_real(h6)
    R["v2"] = v2.reindex(R.id).values
    pd.to_pickle(R, os.path.join(ev.CACHE_DIR, "r10_real_hidden.pkl"))
    for (r, u), g in R.groupby(["recording", "unit"]):
        say(f"  {r} {u}: day sums vs v2: H6 x{g.H6.sum() / g.v2.sum():.3f}  LV-CL x{g['LV-CL'].sum() / g.v2.sum():.3f}"
            f"  LV-CLu x{g['LV-CLu'].sum() / g.v2.sum():.3f}  LV-IM x{g['LV-IM'].sum() / g.v2.sum():.3f}"
            f"  (anchor level exp(L) sum / v2: x{np.nansum(np.exp(g.L)) / g.v2[np.isfinite(g.L)].sum():.3f})")
        b = g.groupby("blk").agg(n=("id", "size"), v2=("v2", "mean"), H6=("H6", "mean"), anchor=("L", lambda s: float(np.exp(s.iloc[0]))),
                                 LVCL=("LV-CL", "mean"), LVIM=("LV-IM", "mean"), nA=("nA", "first"))
        say(b.round(2).to_string())
    return R


if __name__ == "__main__":
    im1()
    im2()
    r1()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
